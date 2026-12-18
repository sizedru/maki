use std::cmp::Reverse;
use std::collections::{HashMap, VecDeque};
use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agent_client_protocol_schema::v1::{
    AgentCapabilities, CancelNotification, ClientCapabilities, ContentBlock, Diff,
    Error as AcpError, ErrorCode, ImageContent, Implementation, InitializeRequest,
    InitializeResponse, ListSessionsRequest, ListSessionsResponse, LoadSessionRequest,
    LoadSessionResponse, NewSessionRequest, NewSessionResponse, PermissionOption,
    PermissionOptionId, PermissionOptionKind, Plan, PlanEntryStatus, PromptRequest, PromptResponse,
    RequestId, RequestPermissionOutcome, RequestPermissionRequest, RequestPermissionResponse,
    Response, ResumeSessionRequest, ResumeSessionResponse, SelectedPermissionOutcome,
    SessionConfigId, SessionConfigKind, SessionConfigOption, SessionConfigOptionCategory,
    SessionConfigOptionValue, SessionConfigSelectOptions, SessionId, SessionModeId,
    SessionModeState, SessionNotification, SessionUpdate, SetSessionConfigOptionRequest,
    SetSessionConfigOptionResponse, SetSessionModeRequest, StopReason, TextContent, ToolCall,
    ToolCallContent, ToolCallStatus, ToolCallUpdate, ToolKind, UsageUpdate,
};
use agent_client_protocol_schema::{MaybeUndefined, ProtocolVersion};
use arc_swap::ArcSwapOption;
use color_eyre::Result;
use color_eyre::eyre::{Context, bail};
use jiff::Timestamp;
use maki_agent::permissions::{PermissionAnswer, PermissionManager, TaggedAnswer};
use maki_agent::{
    AgentEvent, AgentInput, AgentMode, CancelToken, DoneReason, Envelope, EventSender, RunTotals,
    TextOutput, ToolDoneEvent, ToolOutput, ToolStartEvent, TurnCompleteEvent,
};
use maki_config::ToolKey;
use maki_providers::models_cache::ModelList;
use maki_providers::provider::ProviderStatus;
use maki_providers::{
    ContentBlock as MsgContentBlock, Message, ProviderUsage, Role, TokenUsage, UsageLimit,
    lookup_catalog_pricing,
};
use maki_storage::paths::canonicalize_clean;
use serde::Serialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, Command};
use tokio::sync::mpsc::{Receiver, UnboundedReceiver, UnboundedSender};
use tokio::sync::{Notify, oneshot};
use tokio::time::sleep;
use tokio_util::task::AbortOnDropHandle;
use tracing::{debug, info, warn};

use super::agent_loop::LoopEnds;
use super::run_cancels::RunCancels;
use super::shared_queue::{self, QueueReceiver, QueueRun};

const JSONRPC_VERSION: &str = "2.0";
const CLIENT_NAME: &str = "maki";
const METHOD_INITIALIZE: &str = "initialize";
const METHOD_SESSION_NEW: &str = "session/new";
const METHOD_SESSION_LOAD: &str = "session/load";
const METHOD_SESSION_RESUME: &str = "session/resume";
const METHOD_SESSION_LIST: &str = "session/list";
const METHOD_SESSION_PROMPT: &str = "session/prompt";
const METHOD_SESSION_CANCEL: &str = "session/cancel";
const METHOD_SESSION_UPDATE: &str = "session/update";
const METHOD_SESSION_SET_MODE: &str = "session/set_mode";
const METHOD_SESSION_SET_CONFIG: &str = "session/set_config_option";
const METHOD_REQUEST_PERMISSION: &str = "session/request_permission";
const METHOD_QUOTA_STATUS: &str = "quota/status";
const METHOD_QUOTA_STATUS_UPDATE: &str = "quota/status_update";
const METHOD_AUTH_STATUS_UPDATE: &str = "auth/status_update";
const METHOD_LEGACY_AUTH_STATUS_UPDATE: &str = "_auth/status_update";
const METHOD_XAI_SESSION_NOTIFICATION: &str = "_x.ai/session_notification";
const MODEL_CONFIG_ID: &str = "model";
const GENERIC_MODEL_ALIASES: &[&str] = &["default", "auto"];
const MUSE_AGENT_NAME: &str = "muse";
const MUSE_SESSION_FILE: &str = "session.jsonl";
const MUSE_EVENT_MODEL_COMPLETED: &str = "model_completed";
const MUSE_SEARCH_MAX_DEPTH: usize = 4;
pub(crate) const ACP_PROVIDER_SLUG: &str = "acp";
const ACP_LABEL_PREFIX: &str = "acp:";
const REPLAY_RUN_ID: u64 = 0;
const WRAPPER_RUNNERS: &[&str] = &["npx", "bunx", "uvx", "pnpx", "node", "python", "python3"];
const ACP_AGENT_PRESETS: &[(&str, &str)] = &[
    ("agy", "agy acp"),
    ("antigravity", "agy acp"),
    ("claude", "npx -y @agentclientprotocol/claude-agent-acp"),
    (
        "claude-code",
        "npx -y @agentclientprotocol/claude-agent-acp",
    ),
    ("codex", "npx -y @agentclientprotocol/codex-acp"),
    ("mistral", "vibe-acp"),
    ("vibe", "vibe-acp"),
    ("grok", "grok agent stdio"),
    ("opencode", "opencode acp"),
    ("opencode2", "opencode2 acp"),
    ("muse", "muse acp"),
];
const STDERR_TAIL_LIMIT: usize = 16;
const CANCEL_GRACE: Duration = Duration::from_secs(5);
const COMPACT_UNSUPPORTED_NOTICE: &str = "External ACP agent manages its own context compaction.";
const REFUSAL_ERROR: &str = "ACP agent refused to continue this turn.";
const CANCEL_TIMEOUT_NOTICE: &str = "ACP agent did not acknowledge cancellation in time.";
const ACP_RESUME_NO_REPLAY_NOTICE: &str = "Resumed ACP session (agent does not replay history).";
const ACP_RESUME_UNSUPPORTED_NOTICE: &str =
    "ACP agent does not support resuming sessions; started a new session.";
const ACP_NO_SESSIONS_TO_CONTINUE_NOTICE: &str =
    "No previous ACP session found for this directory; started a new session.";
const DEFAULT_TOOL_NAME: &str = "tool";
const READ_TOOL_NAME: &str = "read";
const LIST_TOOL_NAME: &str = "list";
const FALLBACK_SCOPE_LABEL: &str = "action";
const READ_TOOL_ALIASES: &[&str] = &["read", "read_file", "view_file", "read_text_file"];
const LIST_TOOL_ALIASES: &[&str] = &["list", "list_dir", "list_directory", "ls"];
const READ_TITLE_PREFIXES: &[&str] = &["File ", "Read "];
const RAW_INPUT_PATH_KEYS: &[&str] = &["path", "file_path", "TargetFile", "AbsolutePath"];
const SHOWING_LINES_PREFIX: &str = "Showing lines ";
const PLAN_MODES: &[&str] = &["plan"];
const YOLO_MODES: &[&str] = &[
    "bypasspermissions",
    "bypass-permissions",
    "bypass_permissions",
    "yolo",
    "dontask",
    "dont-ask",
    "auto",
];
const BUILD_MODES: &[&str] = &["build", "code", "default"];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcpAgentConfig {
    pub program: String,
    pub args: Vec<String>,
    pub model: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum AcpSessionStart {
    #[default]
    New,
    Load(String),
    ContinueLatest,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AcpSessionInfo {
    pub id: String,
    pub title: Option<String>,
    pub updated_at: u64,
    pub cwd: Option<String>,
}

#[derive(Clone, Default)]
pub(crate) struct AcpSessionMeta {
    id: Arc<ArcSwapOption<String>>,
    title: Arc<ArcSwapOption<String>>,
    quota: Arc<ArcSwapOption<ProviderUsage>>,
}

impl AcpSessionMeta {
    pub(crate) fn id(&self) -> Option<String> {
        self.id.load_full().map(|s| (*s).clone())
    }

    pub(crate) fn title(&self) -> Option<String> {
        self.title.load_full().map(|s| (*s).clone())
    }

    pub(crate) fn quota(&self) -> Option<ProviderUsage> {
        self.quota.load_full().map(|u| (*u).clone())
    }

    pub(crate) fn set_id(&self, id: String) {
        self.id.store(Some(Arc::new(id)));
    }

    pub(crate) fn set_title(&self, title: String) {
        self.title.store(Some(Arc::new(title)));
    }

    fn merge_plan(&self, plan: String) {
        let mut usage = self.quota().unwrap_or_else(|| ProviderUsage {
            plan: None,
            limits: Vec::new(),
            by_model_today: Vec::new(),
        });
        usage.plan = Some(plan);
        self.quota.store(Some(Arc::new(usage)));
    }

    fn merge_limits(&self, limits: Vec<UsageLimit>) {
        if limits.is_empty() {
            return;
        }
        let mut usage = self.quota().unwrap_or_else(|| ProviderUsage {
            plan: None,
            limits: Vec::new(),
            by_model_today: Vec::new(),
        });
        usage.limits = limits;
        self.quota.store(Some(Arc::new(usage)));
    }
}

#[derive(Debug)]
pub(crate) enum AcpCommand {
    SetModel(String),
    ListSessions {
        cwd: Option<PathBuf>,
        reply: oneshot::Sender<Result<Vec<AcpSessionInfo>, String>>,
    },
    RefreshQuota {
        reply: oneshot::Sender<Option<ProviderUsage>>,
    },
}

#[derive(Clone)]
pub(crate) struct AcpModelBridge {
    pub(crate) available: Arc<ArcSwapOption<ModelList>>,
    pub(crate) current: Arc<ArcSwapOption<String>>,
    pub(crate) context_window: Arc<AtomicU32>,
    pub(crate) changed: Arc<Notify>,
}

impl AcpModelBridge {
    pub(crate) fn new(available: Arc<ArcSwapOption<ModelList>>, changed: Arc<Notify>) -> Self {
        available.store(Some(Arc::new(ModelList {
            specs: Vec::new(),
            providers: HashMap::new(),
            loading: true,
        })));
        Self {
            available,
            current: Arc::new(ArcSwapOption::empty()),
            context_window: Arc::new(AtomicU32::new(0)),
            changed,
        }
    }

    fn set_context_window(&self, window: u32) {
        if window > 0 && self.context_window.swap(window, Ordering::Relaxed) != window {
            self.changed.notify_one();
        }
    }

    fn publish(&self, current: Option<String>, values: Vec<String>) {
        let specs = values
            .into_iter()
            .map(|id| format!("{ACP_PROVIDER_SLUG}/{id}"))
            .collect();
        let mut providers = HashMap::new();
        providers.insert(ACP_PROVIDER_SLUG.to_owned(), ProviderStatus::Live);
        self.available.store(Some(Arc::new(ModelList {
            specs,
            providers,
            loading: false,
        })));
        if let Some(current) = current {
            self.current.store(Some(Arc::new(current)));
        }
        self.changed.notify_one();
    }
}

impl AcpAgentConfig {
    pub fn parse(command: &str, model: Option<String>) -> Result<Self> {
        let trimmed = command.trim();
        let resolved = ACP_AGENT_PRESETS
            .iter()
            .find_map(|(alias, cmd)| trimmed.eq_ignore_ascii_case(alias).then_some(*cmd))
            .unwrap_or(trimmed);
        let mut parts = shell_words::split(resolved).context("parse --acp-agent command")?;
        if parts.is_empty() {
            bail!("--acp-agent command cannot be empty");
        }
        let program = parts.remove(0);
        Ok(Self {
            program,
            args: parts,
            model,
        })
    }

    pub fn display_id(&self) -> String {
        let base = Path::new(&self.program)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&self.program);
        let agent_name = if WRAPPER_RUNNERS.contains(&base) {
            self.args
                .iter()
                .find(|arg| !arg.starts_with('-'))
                .map(|arg| arg.rsplit('/').next().unwrap_or(arg.as_str()))
                .unwrap_or(base)
        } else {
            base
        };
        match &self.model {
            Some(model) => format!("{ACP_LABEL_PREFIX}{agent_name}/{model}"),
            None => format!("{ACP_LABEL_PREFIX}{agent_name}"),
        }
    }
}

pub(super) struct AcpIo {
    pub stdin: Box<dyn AsyncWrite + Send + Unpin>,
    pub stdout: Box<dyn AsyncRead + Send + Unpin>,
    pub stderr: Box<dyn AsyncRead + Send + Unpin>,
    pub process: Option<Child>,
}

type Spawner = Box<dyn Fn(&AcpAgentConfig) -> io::Result<AcpIo> + Send + Sync>;

fn spawn_process(config: &AcpAgentConfig) -> io::Result<AcpIo> {
    let mut child = Command::new(&config.program)
        .args(&config.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()?;
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| io::Error::other("ACP child stdin was not piped"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| io::Error::other("ACP child stdout was not piped"))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| io::Error::other("ACP child stderr was not piped"))?;
    Ok(AcpIo {
        stdin: Box::new(stdin),
        stdout: Box::new(stdout),
        stderr: Box::new(stderr),
        process: Some(child),
    })
}

struct AcpToolState {
    name: Arc<str>,
    kind: ToolKind,
    title: String,
    location_path: Option<PathBuf>,
    raw_input: Option<Value>,
    started: bool,
    finished: bool,
    output_text: String,
    diff: Option<Diff>,
}

impl AcpToolState {
    fn is_read_file(&self) -> bool {
        self.name.as_ref() == READ_TOOL_NAME
    }

    fn read_path(&self) -> String {
        if let Some(ref path) = self.location_path {
            return path.to_string_lossy().into_owned();
        }
        if let Some(obj) = self.raw_input.as_ref().and_then(Value::as_object) {
            for key in RAW_INPUT_PATH_KEYS {
                if let Some(path) = obj.get(*key).and_then(Value::as_str)
                    && !path.is_empty()
                {
                    return path.to_owned();
                }
            }
        }
        self.title.clone()
    }
}

struct PendingPermission {
    rpc_id: RequestId,
    options: Vec<PermissionOption>,
}

struct AcpSession {
    stdin: Box<dyn AsyncWrite + Send + Unpin>,
    stdout: Lines<BufReader<Box<dyn AsyncRead + Send + Unpin>>>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    _stderr_task: AbortOnDropHandle<()>,
    _process: Option<Child>,
    capabilities: AgentCapabilities,
    agent_name: Option<String>,
    has_quota_capability: bool,
    model_context_windows: HashMap<String, u32>,
    muse_log_path: Option<PathBuf>,
    muse_last_seq: u64,
    session_id: SessionId,
    meta: AcpSessionMeta,
    available_modes: Vec<String>,
    current_mode: Option<String>,
    model_config_id: Option<SessionConfigId>,
    active_model: Option<String>,
    fallback_model_id: String,
    models: Option<AcpModelBridge>,
    next_id: i64,
    tools: HashMap<String, AcpToolState>,
    last_plan: Option<String>,
    context_size: u32,
    context_window: u32,
    cost: Option<f64>,
    billed_cumulative_cost: f64,
    pending_turn_usage: Option<RawTurnUsage>,
    turns: u32,
}

impl AcpSession {
    async fn connect(
        io: AcpIo,
        config: &AcpAgentConfig,
        cwd: PathBuf,
        models: Option<AcpModelBridge>,
        meta: AcpSessionMeta,
        start: &AcpSessionStart,
        replay_tx: &EventSender,
    ) -> Result<Self> {
        let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL_LIMIT)));
        let tail_ref = Arc::clone(&stderr_tail);
        let mut stderr_lines = BufReader::new(io.stderr).lines();
        let stderr_task = AbortOnDropHandle::new(tokio::spawn(async move {
            while let Ok(Some(line)) = stderr_lines.next_line().await {
                debug!(target: "maki_acp_client", line = %line, "acp agent stderr");
                let mut guard = tail_ref.lock().unwrap_or_else(|e| e.into_inner());
                if guard.len() == STDERR_TAIL_LIMIT {
                    guard.pop_front();
                }
                guard.push_back(line);
            }
        }));

        let mut session = Self {
            stdin: io.stdin,
            stdout: BufReader::new(io.stdout).lines(),
            stderr_tail,
            _stderr_task: stderr_task,
            _process: io.process,
            capabilities: AgentCapabilities::default(),
            agent_name: None,
            has_quota_capability: false,
            model_context_windows: HashMap::new(),
            muse_log_path: None,
            muse_last_seq: 0,
            session_id: SessionId::from(String::new()),
            meta,
            available_modes: Vec::new(),
            current_mode: None,
            model_config_id: None,
            active_model: config.model.clone(),
            fallback_model_id: config.display_id(),
            models,
            next_id: 1,
            tools: HashMap::new(),
            last_plan: None,
            context_size: 0,
            context_window: 0,
            cost: None,
            billed_cumulative_cost: 0.0,
            pending_turn_usage: None,
            turns: 0,
        };

        let init_req = InitializeRequest::new(ProtocolVersion::V1)
            .client_capabilities(ClientCapabilities::default())
            .client_info(Implementation::new(CLIENT_NAME, env!("CARGO_PKG_VERSION")));
        let init_result = session
            .call_simple(METHOD_INITIALIZE, &init_req)
            .await
            .context("ACP initialize failed")?;
        info!(
            agent = ?init_result.get("agentInfo"),
            "ACP client initialized"
        );
        session.ingest_initialize_meta(&init_result);
        if let Ok(init_resp) = serde_json::from_value::<InitializeResponse>(init_result) {
            session.capabilities = init_resp.agent_capabilities;
        }

        let target = match start {
            AcpSessionStart::New => None,
            AcpSessionStart::Load(id) => Some((id.clone(), None)),
            AcpSessionStart::ContinueLatest => {
                if session.capabilities.session_capabilities.list.is_some() {
                    match session.list_sessions(Some(&cwd)).await {
                        Ok(mut sessions) if !sessions.is_empty() => {
                            let latest = sessions.remove(0);
                            Some((latest.id, latest.title))
                        }
                        Ok(_) => {
                            let _ = replay_tx.send(AgentEvent::Notice {
                                text: ACP_NO_SESSIONS_TO_CONTINUE_NOTICE.into(),
                            });
                            None
                        }
                        Err(err) => {
                            warn!(error = %err, "ACP session/list failed during --continue");
                            let _ = replay_tx.send(AgentEvent::Notice {
                                text: ACP_NO_SESSIONS_TO_CONTINUE_NOTICE.into(),
                            });
                            None
                        }
                    }
                } else {
                    let _ = replay_tx.send(AgentEvent::Notice {
                        text: ACP_RESUME_UNSUPPORTED_NOTICE.into(),
                    });
                    None
                }
            }
        };

        if let Some((target_id, known_title)) = target {
            if let Some(title) = known_title {
                session.meta.set_title(title);
            }
            if session.capabilities.load_session {
                session
                    .load_existing_session(&target_id, cwd, replay_tx)
                    .await?;
            } else if session.capabilities.session_capabilities.resume.is_some() {
                session.resume_existing_session(&target_id, cwd).await?;
                let _ = replay_tx.send(AgentEvent::Notice {
                    text: ACP_RESUME_NO_REPLAY_NOTICE.into(),
                });
            } else {
                let _ = replay_tx.send(AgentEvent::Notice {
                    text: ACP_RESUME_UNSUPPORTED_NOTICE.into(),
                });
                session.create_new_session(cwd).await?;
            }
        } else {
            session.create_new_session(cwd).await?;
        }

        if let Some(ref wanted_model) = config.model
            && let Err(err) = session.set_model(wanted_model).await
        {
            warn!(error = %err, model = %wanted_model, "ACP agent rejected model selection");
        }

        Ok(session)
    }

    async fn create_new_session(&mut self, cwd: PathBuf) -> Result<()> {
        let new_req = NewSessionRequest::new(cwd);
        let new_value = self
            .call_simple(METHOD_SESSION_NEW, &new_req)
            .await
            .context("ACP session/new failed")?;
        self.ingest_session_meta(&new_value);
        let new_resp: NewSessionResponse =
            serde_json::from_value(new_value).context("decode ACP session/new response")?;
        let sid = new_resp.session_id.0.to_string();
        self.session_id = new_resp.session_id;
        self.meta.set_id(sid);
        self.apply_session_setup(new_resp.modes, new_resp.config_options);
        Ok(())
    }

    async fn load_existing_session(
        &mut self,
        target_id: &str,
        cwd: PathBuf,
        replay_tx: &EventSender,
    ) -> Result<()> {
        let req = LoadSessionRequest::new(SessionId::from(target_id.to_owned()), cwd);
        let id = self.alloc_id();
        self.send_request(id, METHOD_SESSION_LOAD, &req).await?;

        let mut pending_user = String::new();
        let mut replayed_any = false;
        let load_value = loop {
            let line = self.read_line().await?;
            let Some(msg) = parse_json_line(&line) else {
                continue;
            };
            if let Some(req_id) = incoming_request_id(&msg)
                && let Some(req_method) = msg.get("method").and_then(Value::as_str)
            {
                let _ = self.send_method_not_found(req_id, req_method).await;
                continue;
            }
            if matches_response_id(&msg, id) {
                break extract_rpc_result(msg, METHOD_SESSION_LOAD)?;
            }
            if let Some(method) = msg.get("method").and_then(Value::as_str) {
                let params = msg.get("params").cloned().unwrap_or(Value::Null);
                if method == METHOD_SESSION_UPDATE {
                    if let Ok(notif) = serde_json::from_value::<SessionNotification>(params) {
                        match notif.update {
                            SessionUpdate::UserMessageChunk(chunk) => {
                                if let Some(text) = content_block_text(&chunk.content) {
                                    pending_user.push_str(&text);
                                }
                            }
                            other => {
                                if !pending_user.is_empty() {
                                    let _ = replay_tx.send(AgentEvent::QueueItemConsumed {
                                        text: std::mem::take(&mut pending_user),
                                        images: Vec::new(),
                                    });
                                    replayed_any = true;
                                }
                                if matches!(
                                    other,
                                    SessionUpdate::AgentMessageChunk(_)
                                        | SessionUpdate::AgentThoughtChunk(_)
                                        | SessionUpdate::ToolCall(_)
                                        | SessionUpdate::ToolCallUpdate(_)
                                        | SessionUpdate::Plan(_)
                                ) {
                                    replayed_any = true;
                                }
                                self.handle_session_update(other, replay_tx);
                            }
                        }
                    }
                } else {
                    self.handle_notification(method, &params, None);
                }
            }
        };

        if !pending_user.is_empty() {
            let _ = replay_tx.send(AgentEvent::QueueItemConsumed {
                text: pending_user,
                images: Vec::new(),
            });
            replayed_any = true;
        }

        self.ingest_session_meta(&load_value);
        let load_resp: LoadSessionResponse =
            serde_json::from_value(load_value).context("decode ACP session/load response")?;
        self.session_id = SessionId::from(target_id.to_owned());
        self.meta.set_id(target_id.to_owned());
        self.apply_session_setup(load_resp.modes, load_resp.config_options);
        if let Some(cost) = self.cost {
            self.billed_cumulative_cost = cost;
        }
        self.seed_muse_cursor();

        if replayed_any {
            let _ = replay_tx.send(AgentEvent::Done {
                usage: TokenUsage::default(),
                cost: self.cost,
                list_cost: None,
                context_size: self.context_size,
                context_window: self.context_window,
                num_turns: self.turns,
                reason: DoneReason::EndTurn,
            });
        }
        Ok(())
    }

    async fn resume_existing_session(&mut self, target_id: &str, cwd: PathBuf) -> Result<()> {
        let req = ResumeSessionRequest::new(SessionId::from(target_id.to_owned()), cwd);
        let value = self
            .call_simple(METHOD_SESSION_RESUME, &req)
            .await
            .context("ACP session/resume failed")?;
        self.ingest_session_meta(&value);
        let resp: ResumeSessionResponse =
            serde_json::from_value(value).context("decode ACP session/resume response")?;
        self.session_id = SessionId::from(target_id.to_owned());
        self.meta.set_id(target_id.to_owned());
        self.apply_session_setup(resp.modes, resp.config_options);
        if let Some(cost) = self.cost {
            self.billed_cumulative_cost = cost;
        }
        self.seed_muse_cursor();
        Ok(())
    }

    fn apply_session_setup(
        &mut self,
        modes: Option<SessionModeState>,
        config_options: Option<Vec<SessionConfigOption>>,
    ) {
        if let Some(modes) = modes {
            self.current_mode = Some(modes.current_mode_id.0.to_string());
            self.available_modes = modes
                .available_modes
                .into_iter()
                .map(|m| m.id.0.to_string())
                .collect();
        }
        if let Some(ref config_options) = config_options {
            self.apply_config_options(config_options);
        } else if let Some(ref bridge) = self.models {
            bridge.publish(None, Vec::new());
        }
    }

    async fn list_sessions(&mut self, filter_cwd: Option<&Path>) -> Result<Vec<AcpSessionInfo>> {
        if self.capabilities.session_capabilities.list.is_none() {
            return Ok(Vec::new());
        }
        let mut req = ListSessionsRequest::new();
        if let Some(cwd) = filter_cwd {
            req = req.cwd(cwd.to_path_buf());
        }
        let value = self
            .call_simple(METHOD_SESSION_LIST, &req)
            .await
            .context("ACP session/list failed")?;
        let resp: ListSessionsResponse =
            serde_json::from_value(value).context("decode ACP session/list response")?;

        let target_cwd = filter_cwd.map(canonicalize_clean);
        let mut out: Vec<AcpSessionInfo> = resp
            .sessions
            .into_iter()
            .filter(|s| {
                target_cwd
                    .as_ref()
                    .is_none_or(|wanted| canonicalize_clean(&s.cwd) == *wanted)
            })
            .map(|s| AcpSessionInfo {
                id: s.session_id.0.to_string(),
                title: s.title.filter(|t| !t.trim().is_empty()),
                updated_at: s
                    .updated_at
                    .as_deref()
                    .and_then(parse_acp_timestamp)
                    .unwrap_or(0),
                cwd: Some(s.cwd.to_string_lossy().into_owned()),
            })
            .collect();
        out.sort_by_key(|s| Reverse(s.updated_at));
        Ok(out)
    }

    fn apply_config_options(&mut self, options: &[SessionConfigOption]) {
        let Some((config_id, current, values)) = extract_model_options(options) else {
            return;
        };
        self.model_config_id = Some(config_id);
        if !is_generic_model_alias(&current) {
            self.active_model = Some(current.clone());
        }
        self.sync_model_window(&current);
        if let Some(ref bridge) = self.models {
            bridge.publish(Some(current), values);
        }
    }

    async fn set_model(&mut self, wanted_model: &str) -> Result<()> {
        let config_id = self
            .model_config_id
            .clone()
            .unwrap_or_else(|| SessionConfigId::from(MODEL_CONFIG_ID));
        let set_req = SetSessionConfigOptionRequest::new(
            self.session_id.clone(),
            config_id,
            SessionConfigOptionValue::from(wanted_model),
        );
        let value = self
            .call_simple(METHOD_SESSION_SET_CONFIG, &set_req)
            .await?;
        if let Ok(resp) = serde_json::from_value::<SetSessionConfigOptionResponse>(value)
            && !resp.config_options.is_empty()
        {
            self.apply_config_options(&resp.config_options);
        } else {
            if !is_generic_model_alias(wanted_model) {
                self.active_model = Some(wanted_model.to_owned());
            }
            self.sync_model_window(wanted_model);
            if let Some(ref bridge) = self.models {
                bridge
                    .current
                    .store(Some(Arc::new(wanted_model.to_owned())));
                bridge.changed.notify_one();
            }
        }
        Ok(())
    }

    async fn refresh_quota(&mut self) -> Option<ProviderUsage> {
        if self.has_quota_capability {
            match self.call_simple(METHOD_QUOTA_STATUS, &json!({})).await {
                Ok(val) => {
                    let limits = parse_quota_pools(&val);
                    self.meta.merge_limits(limits);
                }
                Err(err) => debug!(error = %err, "ACP quota/status failed"),
            }
        }
        self.meta.quota()
    }

    fn ingest_initialize_meta(&mut self, init_result: &Value) {
        self.agent_name = init_result
            .pointer("/agentInfo/name")
            .and_then(Value::as_str)
            .map(str::to_owned);
        self.has_quota_capability = init_result
            .pointer("/agentCapabilities/quota")
            .is_some_and(Value::is_object);
        if let Some(models) = init_result
            .pointer("/_meta/modelState/availableModels")
            .and_then(Value::as_array)
        {
            for item in models {
                let Some(id) = item.get("modelId").and_then(Value::as_str) else {
                    continue;
                };
                if let Some(window) = item
                    .pointer("/_meta/totalContextTokens")
                    .and_then(Value::as_u64)
                    .map(|n| n.min(u32::MAX as u64) as u32)
                    .filter(|&w| w > 0)
                {
                    self.model_context_windows.insert(id.to_owned(), window);
                }
            }
        }
        if let Some(current) = init_result
            .pointer("/_meta/modelState/currentModelId")
            .and_then(Value::as_str)
        {
            if !is_generic_model_alias(current) {
                self.active_model = Some(current.to_owned());
            }
            self.sync_model_window(current);
        }
    }

    fn ingest_session_meta(&mut self, value: &Value) {
        if let Some(tier_name) = value
            .pointer("/_meta/antigravity/tier/name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            self.meta.merge_plan(tier_name.to_owned());
        }
    }

    fn sync_model_window(&mut self, model_id: &str) {
        let window = self
            .model_context_windows
            .get(model_id)
            .copied()
            .or_else(|| lookup_catalog_pricing(model_id).and_then(|p| p.context_window));
        if let Some(window) = window.filter(|&w| w > 0) {
            if self.context_window == 0 {
                self.context_window = window;
            }
            if let Some(ref bridge) = self.models {
                bridge.set_context_window(window);
            }
        }
    }

    fn handle_notification(
        &mut self,
        method: &str,
        params: &Value,
        event_tx: Option<&EventSender>,
    ) {
        match method {
            METHOD_SESSION_UPDATE => {
                match serde_json::from_value::<SessionNotification>(params.clone()) {
                    Ok(notif) => match event_tx {
                        Some(tx) => self.handle_session_update(notif.update, tx),
                        None => self.handle_idle_session_update(notif.update),
                    },
                    Err(err) => {
                        debug!(error = %err, "ignored unparseable ACP session/update");
                    }
                }
            }
            METHOD_QUOTA_STATUS_UPDATE => {
                let limits = parse_quota_pools(params);
                self.meta.merge_limits(limits);
            }
            METHOD_AUTH_STATUS_UPDATE | METHOD_LEGACY_AUTH_STATUS_UPDATE => {
                if let Some(plan) = parse_auth_plan(params) {
                    self.meta.merge_plan(plan);
                }
            }
            METHOD_XAI_SESSION_NOTIFICATION => {
                if params
                    .pointer("/update/sessionUpdate")
                    .and_then(Value::as_str)
                    == Some("turn_completed")
                    && let Some(usage) = params.pointer("/update/usage").and_then(parse_raw_usage)
                {
                    self.pending_turn_usage = Some(usage);
                }
            }
            _ => {}
        }
    }

    fn handle_idle_session_update(&mut self, update: SessionUpdate) {
        match update {
            SessionUpdate::UsageUpdate(usage) => self.handle_usage_update(usage),
            SessionUpdate::ConfigOptionUpdate(update) => {
                self.apply_config_options(&update.config_options);
            }
            SessionUpdate::SessionInfoUpdate(info) => {
                if let MaybeUndefined::Value(title) = info.title {
                    let trimmed = title.trim();
                    if !trimmed.is_empty() {
                        self.meta.set_title(trimmed.to_owned());
                    }
                }
            }
            SessionUpdate::CurrentModeUpdate(mode) => {
                self.current_mode = Some(mode.current_mode_id.0.to_string());
            }
            _ => {}
        }
    }

    fn handle_usage_update(&mut self, usage: UsageUpdate) {
        self.context_size = usage.used.min(u32::MAX as u64) as u32;
        let window = usage.size.min(u32::MAX as u64) as u32;
        if window > 0 {
            self.context_window = window;
            if let Some(ref bridge) = self.models {
                bridge.set_context_window(window);
            }
        }
        if let Some(cost) = usage.cost
            && cost.amount > 0.0
        {
            self.cost = Some(cost.amount);
        }
        if let Some(meta) = usage.meta {
            if let Some(model) = meta
                .get("_claude/model")
                .and_then(Value::as_str)
                .filter(|m| !m.is_empty() && !is_generic_model_alias(m))
            {
                self.active_model = Some(model.to_owned());
            }
            if let Some(turn_usage) = meta
                .get("antigravity")
                .and_then(|v| v.get("turnUsage"))
                .and_then(parse_raw_usage)
            {
                self.pending_turn_usage = Some(turn_usage);
            }
        }
    }

    fn resolve_primary_model(
        &self,
        prompt_val: &Value,
        entries: &[(String, TokenUsage)],
    ) -> String {
        if let Some(model) = prompt_val
            .pointer("/_meta/modelId")
            .and_then(Value::as_str)
            .filter(|m| !m.is_empty() && !is_generic_model_alias(m))
        {
            return model.to_owned();
        }
        if let Some(ref model) = self.active_model
            && !is_generic_model_alias(model)
        {
            return model.clone();
        }
        if let Some(ref bridge) = self.models
            && let Some(model) = bridge.current.load_full()
            && !is_generic_model_alias(&model)
        {
            return (*model).clone();
        }
        if let Some((model, _)) = entries.iter().max_by_key(|(_, u)| u.context_tokens()) {
            return model.clone();
        }
        self.fallback_model_id.clone()
    }

    fn is_muse(&self) -> bool {
        self.agent_name
            .as_deref()
            .is_some_and(|name| name.eq_ignore_ascii_case(MUSE_AGENT_NAME))
    }

    fn resolve_muse_log_path(&mut self) -> Option<PathBuf> {
        if let Some(ref path) = self.muse_log_path
            && path.is_file()
        {
            return Some(path.clone());
        }
        let sid = self.session_id.0.as_ref();
        if sid.is_empty() {
            return None;
        }
        let root = muse_sessions_root()?;
        let found = find_muse_session_log(&root, sid)?;
        self.muse_log_path = Some(found.clone());
        Some(found)
    }

    fn seed_muse_cursor(&mut self) {
        if !self.is_muse() {
            return;
        }
        if let Some(path) = self.resolve_muse_log_path() {
            let _ = read_muse_session_usage(&path, &mut self.muse_last_seq);
        }
    }

    fn read_muse_turn_usage(&mut self) -> Vec<(String, TokenUsage)> {
        if !self.is_muse() {
            return Vec::new();
        }
        let Some(path) = self.resolve_muse_log_path() else {
            return Vec::new();
        };
        read_muse_session_usage(&path, &mut self.muse_last_seq)
    }

    fn emit_turn_usage(&mut self, prompt_val: &Value, event_tx: &EventSender) {
        let mut per_model = parse_model_usage_breakdown(prompt_val);
        let top_raw = prompt_val
            .get("usage")
            .and_then(parse_raw_usage)
            .or_else(|| prompt_val.pointer("/_meta/usage").and_then(parse_raw_usage))
            .or_else(|| prompt_val.get("_meta").and_then(parse_raw_usage))
            .or_else(|| self.pending_turn_usage.take());
        self.pending_turn_usage = None;
        if per_model.is_empty() && top_raw.is_none() {
            per_model = self.read_muse_turn_usage();
        }

        let primary_model = self.resolve_primary_model(prompt_val, &per_model);
        let agent_turn_cost = match self.cost {
            Some(cum) if cum > self.billed_cumulative_cost => {
                let delta = cum - self.billed_cumulative_cost;
                self.billed_cumulative_cost = cum;
                Some(delta)
            }
            _ => None,
        };

        let entries: Vec<(String, TokenUsage)> = if !per_model.is_empty() {
            // Put primary model last so status bar context & pending turn badge reflect it.
            let primary_idx = per_model
                .iter()
                .position(|(m, _)| *m == primary_model)
                .or_else(|| {
                    per_model
                        .iter()
                        .enumerate()
                        .max_by_key(|(_, (_, u))| u.context_tokens())
                        .map(|(idx, _)| idx)
                });
            if let Some(idx) = primary_idx {
                let primary = per_model.remove(idx);
                per_model.push(primary);
            }
            per_model
        } else if let Some(raw) = top_raw {
            vec![(primary_model.clone(), raw.into_token_usage())]
        } else if self.context_size > 0 || agent_turn_cost.is_some() {
            vec![(primary_model.clone(), TokenUsage::default())]
        } else {
            return;
        };

        let context_window = if self.context_window > 0 {
            self.context_window
        } else {
            self.model_context_windows
                .get(&primary_model)
                .copied()
                .or_else(|| lookup_catalog_pricing(&primary_model).and_then(|p| p.context_window))
                .unwrap_or(0)
        };
        if context_window > 0 {
            self.context_window = context_window;
            if let Some(ref bridge) = self.models {
                bridge.set_context_window(context_window);
            }
        }

        let primary_tokens = entries
            .last()
            .map_or(0, |(_, u)| u.context_tokens().min(u32::MAX as u64) as u32);
        let context_size = if self.context_size > 0 {
            self.context_size
        } else {
            primary_tokens
        };
        self.context_size = context_size;

        let last_idx = entries.len() - 1;
        let mut aux_cost_sum = 0.0;
        let mut billed: Vec<(String, TokenUsage, Option<f64>, Option<f64>)> =
            Vec::with_capacity(entries.len());
        for (idx, (model, usage)) in entries.into_iter().enumerate() {
            let catalog_cost = lookup_catalog_pricing(&model).map(|p| p.estimate(&usage));
            let (cost, subsidised_list_cost) = match agent_turn_cost {
                Some(total_delta) if idx == last_idx => {
                    (Some((total_delta - aux_cost_sum).max(0.0)), None)
                }
                Some(_) => {
                    if let Some(c) = catalog_cost {
                        aux_cost_sum += c;
                    }
                    (catalog_cost, None)
                }
                None => (None, catalog_cost),
            };
            billed.push((model, usage, cost, subsidised_list_cost));
        }

        for (model, usage, cost, subsidised_list_cost) in billed {
            let _ = event_tx.send(AgentEvent::TurnComplete(Box::new(TurnCompleteEvent {
                message: Message {
                    role: Role::Assistant,
                    ..Default::default()
                },
                usage,
                model,
                provider: Arc::from(ACP_PROVIDER_SLUG),
                cost,
                subsidised_list_cost,
                context_size: Some(context_size),
                context_window,
            })));
        }
    }

    fn alloc_id(&mut self) -> i64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    async fn write_json(&mut self, value: &Value) -> io::Result<()> {
        let mut line = serde_json::to_string(value).map_err(io::Error::other)?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await
    }

    async fn send_request(&mut self, id: i64, method: &str, params: &impl Serialize) -> Result<()> {
        let params_value = serde_json::to_value(params)?;
        let msg = json!({
            "jsonrpc": JSONRPC_VERSION,
            "id": id,
            "method": method,
            "params": params_value,
        });
        self.write_json(&msg)
            .await
            .with_context(|| format!("send ACP request `{method}`"))
    }

    async fn send_notification(&mut self, method: &str, params: &impl Serialize) -> Result<()> {
        let params_value = serde_json::to_value(params)?;
        let msg = json!({
            "jsonrpc": JSONRPC_VERSION,
            "method": method,
            "params": params_value,
        });
        self.write_json(&msg)
            .await
            .with_context(|| format!("send ACP notification `{method}`"))
    }

    async fn send_response(&mut self, response: Response<Value>) -> io::Result<()> {
        let mut value = serde_json::to_value(&response).map_err(io::Error::other)?;
        if let Value::Object(ref mut map) = value {
            map.insert("jsonrpc".into(), Value::String(JSONRPC_VERSION.into()));
        }
        self.write_json(&value).await
    }

    async fn send_method_not_found(&mut self, id: RequestId, method: &str) -> io::Result<()> {
        let err = AcpError::new(
            i32::from(ErrorCode::MethodNotFound),
            format!("method not supported by maki ACP client: {method}"),
        );
        self.send_response(Response::new(id, Err(err))).await
    }

    async fn call_simple(&mut self, method: &str, params: &impl Serialize) -> Result<Value> {
        let id = self.alloc_id();
        self.send_request(id, method, params).await?;
        loop {
            let line = self.read_line().await?;
            let Some(msg) = parse_json_line(&line) else {
                continue;
            };
            if let Some(req_id) = incoming_request_id(&msg)
                && let Some(req_method) = msg.get("method").and_then(Value::as_str)
            {
                let _ = self.send_method_not_found(req_id, req_method).await;
                continue;
            }
            if matches_response_id(&msg, id) {
                return extract_rpc_result(msg, method);
            }
            if let Some(notif_method) = msg.get("method").and_then(Value::as_str) {
                let notif_params = msg.get("params").cloned().unwrap_or(Value::Null);
                self.handle_notification(notif_method, &notif_params, None);
            }
        }
    }

    async fn read_line(&mut self) -> Result<String> {
        match self.stdout.next_line().await {
            Ok(Some(line)) => Ok(line),
            Ok(None) => bail!("{}", self.format_exit_error("ACP agent closed stdout")),
            Err(err) => bail!(
                "{}",
                self.format_exit_error(&format!("reading ACP stdout failed: {err}"))
            ),
        }
    }

    fn format_exit_error(&self, headline: &str) -> String {
        let tail = self.stderr_tail.lock().unwrap_or_else(|e| e.into_inner());
        if tail.is_empty() {
            return headline.to_owned();
        }
        let joined: Vec<&str> = tail.iter().map(String::as_str).collect();
        format!("{headline}\n\n{}", joined.join("\n"))
    }

    async fn sync_mode(&mut self, mode: &AgentMode, yolo: bool) {
        if self.available_modes.is_empty() {
            return;
        }
        let Some(target) = select_mode_target(&self.available_modes, mode, yolo) else {
            return;
        };
        if self.current_mode.as_deref() == Some(target.as_str()) {
            return;
        }
        let req = SetSessionModeRequest::new(
            self.session_id.clone(),
            SessionModeId::from(target.clone()),
        );
        match self.call_simple(METHOD_SESSION_SET_MODE, &req).await {
            Ok(_) => self.current_mode = Some(target),
            Err(err) => warn!(error = %err, mode = %target, "failed to sync ACP session mode"),
        }
    }

    fn handle_session_update(&mut self, update: SessionUpdate, event_tx: &EventSender) {
        match update {
            SessionUpdate::AgentMessageChunk(chunk) => {
                if let Some(text) = content_block_text(&chunk.content) {
                    let _ = event_tx.send(AgentEvent::TextDelta { text });
                }
            }
            SessionUpdate::AgentThoughtChunk(chunk) => {
                if let Some(text) = content_block_text(&chunk.content) {
                    let _ = event_tx.send(AgentEvent::ThinkingDelta { text });
                }
            }
            SessionUpdate::ToolCall(tc) => self.handle_tool_call(tc, event_tx),
            SessionUpdate::ToolCallUpdate(update) => self.handle_tool_call_update(update, event_tx),
            SessionUpdate::Plan(plan) => self.handle_plan(plan, event_tx),
            SessionUpdate::UsageUpdate(usage) => self.handle_usage_update(usage),
            SessionUpdate::CurrentModeUpdate(mode) => {
                let id = mode.current_mode_id.0.to_string();
                let changed = self.current_mode.as_deref() != Some(id.as_str());
                self.current_mode = Some(id.clone());
                if changed {
                    let _ = event_tx.send(AgentEvent::Notice {
                        text: format!("ACP mode: {id}"),
                    });
                }
            }
            SessionUpdate::ConfigOptionUpdate(update) => {
                self.apply_config_options(&update.config_options);
            }
            SessionUpdate::SessionInfoUpdate(info) => {
                if let MaybeUndefined::Value(title) = info.title {
                    let trimmed = title.trim();
                    if !trimmed.is_empty() {
                        self.meta.set_title(trimmed.to_owned());
                    }
                }
            }
            _ => {}
        }
    }

    fn handle_tool_call(&mut self, tc: ToolCall, event_tx: &EventSender) {
        let id = tc.tool_call_id.0.to_string();
        let name: Arc<str> = resolve_tool_name(tc.name.as_deref(), tc.kind);
        let title = clean_tool_title(&tc.title, &name);
        let location_path = tc.locations.first().map(|loc| loc.path.clone());
        let state = self
            .tools
            .entry(id.clone())
            .or_insert_with(|| AcpToolState {
                name: Arc::clone(&name),
                kind: tc.kind,
                title: title.clone(),
                location_path: location_path.clone(),
                raw_input: tc.raw_input.clone(),
                started: false,
                finished: false,
                output_text: String::new(),
                diff: None,
            });
        state.name = name;
        state.kind = tc.kind;
        state.title = title;
        if location_path.is_some() {
            state.location_path = location_path;
        }
        if tc.raw_input.is_some() {
            state.raw_input = tc.raw_input;
        }
        apply_tool_contents(state, &tc.content);

        if !state.started {
            emit_tool_start(&id, state, event_tx);
            state.started = true;
        }

        match tc.status {
            ToolCallStatus::Completed | ToolCallStatus::Failed => {
                if !state.finished {
                    emit_tool_done(
                        &id,
                        state,
                        tc.status == ToolCallStatus::Failed,
                        tc.raw_output.as_ref(),
                        event_tx,
                    );
                    state.finished = true;
                }
            }
            _ => {
                if !state.output_text.is_empty() && !state.is_read_file() {
                    let _ = event_tx.send(AgentEvent::ToolOutput {
                        id,
                        content: state.output_text.clone(),
                    });
                }
            }
        }
    }

    fn handle_tool_call_update(&mut self, update: ToolCallUpdate, event_tx: &EventSender) {
        let id = update.tool_call_id.0.to_string();
        let fields = update.fields;
        let state = self.tools.entry(id.clone()).or_insert_with(|| {
            let kind = fields.kind.unwrap_or_default();
            let name = resolve_tool_name(fields.name.as_deref(), kind);
            let title = clean_tool_title(fields.title.as_deref().unwrap_or(""), &name);
            let location_path = fields
                .locations
                .as_ref()
                .and_then(|locs| locs.first())
                .map(|loc| loc.path.clone());
            AcpToolState {
                name,
                kind,
                title,
                location_path,
                raw_input: fields.raw_input.clone(),
                started: false,
                finished: false,
                output_text: String::new(),
                diff: None,
            }
        });

        let mut header_changed = false;
        if let Some(kind) = fields.kind {
            state.kind = kind;
        }
        if fields.name.as_deref().is_some_and(|n| !n.is_empty()) {
            let next_name = resolve_tool_name(fields.name.as_deref(), state.kind);
            if next_name != state.name {
                state.name = next_name;
                header_changed = true;
            }
        } else if let Some(kind) = fields.kind
            && state.name.as_ref() == DEFAULT_TOOL_NAME
        {
            state.name = Arc::from(tool_kind_label(kind));
            header_changed = true;
        }
        if let Some(raw_title) = fields.title {
            let title = clean_tool_title(&raw_title, &state.name);
            if !title.is_empty() && title != state.title {
                state.title = title;
                header_changed = true;
            }
        }
        if let Some(loc) = fields.locations.as_ref().and_then(|locs| locs.first()) {
            state.location_path = Some(loc.path.clone());
        }
        if let Some(raw_input) = fields.raw_input {
            state.raw_input = Some(raw_input);
            header_changed = true;
        }
        if let Some(contents) = fields.content {
            apply_tool_contents(state, &contents);
        }

        if !state.started || (header_changed && !state.finished) {
            emit_tool_start(&id, state, event_tx);
            state.started = true;
        }

        match fields.status {
            Some(ToolCallStatus::Completed | ToolCallStatus::Failed) => {
                if !state.finished {
                    emit_tool_done(
                        &id,
                        state,
                        fields.status == Some(ToolCallStatus::Failed),
                        fields.raw_output.as_ref(),
                        event_tx,
                    );
                    state.finished = true;
                }
            }
            _ => {
                if !state.output_text.is_empty() && !state.finished && !state.is_read_file() {
                    let _ = event_tx.send(AgentEvent::ToolOutput {
                        id,
                        content: state.output_text.clone(),
                    });
                }
            }
        }
    }

    fn handle_plan(&mut self, plan: Plan, event_tx: &EventSender) {
        if plan.entries.is_empty() {
            return;
        }
        let lines: Vec<String> = plan
            .entries
            .iter()
            .map(|entry| {
                let marker = match entry.status {
                    PlanEntryStatus::Completed => "[✓]",
                    PlanEntryStatus::InProgress => "[•]",
                    _ => "[ ]",
                };
                format!("{marker} {}", entry.content)
            })
            .collect();
        let text = format!("Plan:\n{}", lines.join("\n"));
        if self.last_plan.as_deref() == Some(text.as_str()) {
            return;
        }
        self.last_plan = Some(text.clone());
        let _ = event_tx.send(AgentEvent::Notice { text });
    }
}

pub(super) struct AcpLoop {
    config: AcpAgentConfig,
    spawner: Spawner,
    cwd: PathBuf,
    agent_tx: UnboundedSender<Envelope>,
    answer_rx: UnboundedReceiver<String>,
    cmd_rx: UnboundedReceiver<AcpCommand>,
    models: Option<AcpModelBridge>,
    permissions: Arc<PermissionManager>,
    meta: AcpSessionMeta,
    start: AcpSessionStart,
    queue: Arc<QueueReceiver>,
    notify_rx: Receiver<()>,
    cancels: Arc<RunCancels>,
    session: Option<AcpSession>,
    next_perm_id: u64,
}

impl AcpLoop {
    pub(super) fn new(
        config: AcpAgentConfig,
        ends: LoopEnds,
        cmd_rx: UnboundedReceiver<AcpCommand>,
        models: Option<AcpModelBridge>,
        permissions: Arc<PermissionManager>,
        meta: AcpSessionMeta,
        start: AcpSessionStart,
    ) -> Self {
        let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        Self::with_spawner(
            config,
            ends,
            cmd_rx,
            models,
            permissions,
            meta,
            start,
            cwd,
            Box::new(spawn_process),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_spawner(
        config: AcpAgentConfig,
        ends: LoopEnds,
        cmd_rx: UnboundedReceiver<AcpCommand>,
        models: Option<AcpModelBridge>,
        permissions: Arc<PermissionManager>,
        meta: AcpSessionMeta,
        start: AcpSessionStart,
        cwd: PathBuf,
        spawner: Spawner,
    ) -> Self {
        Self {
            config,
            spawner,
            cwd,
            agent_tx: ends.agent_tx,
            answer_rx: ends.answer_rx,
            cmd_rx,
            models,
            permissions,
            meta,
            start,
            queue: ends.queue,
            notify_rx: ends.notify_rx,
            cancels: ends.cancels,
            session: None,
            next_perm_id: 1,
        }
    }

    pub(super) async fn run(mut self) {
        let teardown = self.cancels.teardown().clone();
        match teardown.race(self.ensure_connected()).await {
            Err(_) => return,
            Ok(Err(err)) => {
                let event_tx = EventSender::new(self.agent_tx.clone(), REPLAY_RUN_ID);
                let _ = event_tx.send(AgentEvent::Error {
                    message: format!("{err:#}"),
                    auth: false,
                    totals: RunTotals::default(),
                });
                self.start = AcpSessionStart::New;
            }
            Ok(Ok(())) => {}
        }

        let mut cmd_open = true;
        loop {
            let has_session = self.session.is_some();
            tokio::select! {
                biased;

                cmd = self.cmd_rx.recv(), if cmd_open => {
                    match cmd {
                        Some(cmd) => self.handle_command(cmd).await,
                        None => cmd_open = false,
                    }
                }

                notified = self.notify_rx.recv() => {
                    if notified.is_none() {
                        break;
                    }
                    self.drain_commands().await;
                    let mut last_run_id = None;
                    while let Some(mut run) = self.queue.pop_run() {
                        let Some(run_id) = run.drop_cancelled(self.cancels.min_run_id()) else {
                            continue;
                        };
                        last_run_id = Some(run_id);
                        self.process_run(run, run_id).await;
                        self.drain_commands().await;
                    }
                    if let Some(run_id) = last_run_id {
                        let event_tx = EventSender::new(self.agent_tx.clone(), run_id);
                        self.queue
                            .publish_if_empty(|| event_tx.try_send(AgentEvent::QueueDrained));
                    }
                }

                line_res = read_optional_session_line(&mut self.session), if has_session => {
                    match line_res {
                        Ok(line) => {
                            if let Some(msg) = parse_json_line(&line)
                                && let Some(session) = self.session.as_mut()
                                && let Some(method) = msg.get("method").and_then(Value::as_str)
                            {
                                if let Some(rpc_id) = incoming_request_id(&msg) {
                                    let _ = session.send_method_not_found(rpc_id, method).await;
                                } else {
                                    let params = msg.get("params").cloned().unwrap_or(Value::Null);
                                    session.handle_notification(method, &params, None);
                                }
                            }
                        }
                        Err(_) => {
                            self.session = None;
                        }
                    }
                }
            }
        }
    }

    async fn drain_commands(&mut self) {
        while let Ok(cmd) = self.cmd_rx.try_recv() {
            self.handle_command(cmd).await;
        }
    }

    async fn handle_command(&mut self, cmd: AcpCommand) {
        match cmd {
            AcpCommand::SetModel(model_id) => {
                self.config.model = Some(model_id.clone());
                if let Some(session) = self.session.as_mut()
                    && let Err(err) = session.set_model(&model_id).await
                {
                    warn!(error = %err, model = %model_id, "ACP model switch failed");
                }
            }
            AcpCommand::ListSessions { cwd, reply } => {
                let res = match self.ensure_connected().await {
                    Ok(()) => match self.session.as_mut() {
                        Some(session) => session
                            .list_sessions(cwd.as_deref())
                            .await
                            .map_err(|err| format!("{err:#}")),
                        None => Err("ACP session unavailable".into()),
                    },
                    Err(err) => Err(format!("{err:#}")),
                };
                let _ = reply.send(res);
            }
            AcpCommand::RefreshQuota { reply } => {
                let quota = match self.session.as_mut() {
                    Some(session) => session.refresh_quota().await,
                    None => self.meta.quota(),
                };
                let _ = reply.send(quota);
            }
        }
    }

    async fn ensure_connected(&mut self) -> Result<()> {
        if self.session.is_some() {
            return Ok(());
        }
        let io = (self.spawner)(&self.config)
            .with_context(|| format!("failed to spawn ACP agent `{}`", self.config.program))?;
        let replay_tx = EventSender::new(self.agent_tx.clone(), REPLAY_RUN_ID);
        let session = AcpSession::connect(
            io,
            &self.config,
            self.cwd.clone(),
            self.models.clone(),
            self.meta.clone(),
            &self.start,
            &replay_tx,
        )
        .await?;
        self.session = Some(session);
        Ok(())
    }

    async fn process_run(&mut self, run: QueueRun, run_id: u64) {
        let live = self.cancels.start(run_id);
        let event_tx = EventSender::new(self.agent_tx.clone(), run_id);
        let result = match run {
            QueueRun::Compact(_) => {
                let _ = event_tx.send(AgentEvent::Notice {
                    text: COMPACT_UNSUPPORTED_NOTICE.into(),
                });
                let _ = event_tx.send(self.done_event(DoneReason::Compact));
                Ok(())
            }
            QueueRun::Messages(messages) => {
                let inputs = messages
                    .into_iter()
                    .map(|queued| {
                        if !queued.displayed {
                            let _ = event_tx.send(AgentEvent::QueueItemConsumed {
                                text: queued.text,
                                images: queued.input.images.clone(),
                            });
                        }
                        queued.input
                    })
                    .collect();
                match shared_queue::merge_inputs(inputs) {
                    Some(input) => self.run_prompt(input, &event_tx, live.token()).await,
                    None => Ok(()),
                }
            }
        };

        if let Err(err) = result {
            let _ = event_tx.send(AgentEvent::Error {
                message: format!("{err:#}"),
                auth: false,
                totals: RunTotals::default(),
            });
        }
    }

    fn done_event(&self, reason: DoneReason) -> AgentEvent {
        let (context_size, context_window, cost, num_turns) = match &self.session {
            Some(s) => (s.context_size, s.context_window, s.cost, s.turns),
            None => (0, 0, None, 0),
        };
        AgentEvent::Done {
            usage: TokenUsage::default(),
            cost,
            list_cost: None,
            context_size,
            context_window,
            num_turns,
            reason,
        }
    }

    async fn run_prompt(
        &mut self,
        input: AgentInput,
        event_tx: &EventSender,
        cancel: &CancelToken,
    ) -> Result<()> {
        while self.answer_rx.try_recv().is_ok() {}
        self.ensure_connected().await?;

        let Some(session) = self.session.as_mut() else {
            bail!("ACP session unavailable");
        };

        session.pending_turn_usage = None;
        session
            .sync_mode(&input.mode, self.permissions.is_yolo())
            .await;

        let blocks = build_prompt_blocks(&input);
        if blocks.is_empty() {
            let _ = event_tx.send(self.done_event(DoneReason::EndTurn));
            return Ok(());
        }

        let prompt_id = session.alloc_id();
        let req = PromptRequest::new(session.session_id.clone(), blocks);
        if let Err(err) = session
            .send_request(prompt_id, METHOD_SESSION_PROMPT, &req)
            .await
        {
            self.session = None;
            return Err(err);
        }

        let mut pending_permissions: HashMap<String, PendingPermission> = HashMap::new();
        let mut cancel_sent = false;
        let cancel_deadline = sleep(CANCEL_GRACE);
        tokio::pin!(cancel_deadline);

        let outcome = loop {
            let Some(session) = self.session.as_mut() else {
                break Err(color_eyre::eyre::eyre!("ACP session disconnected"));
            };

            tokio::select! {
                biased;

                () = cancel.cancelled(), if !cancel_sent => {
                    cancel_sent = true;
                    cancel_deadline.as_mut().reset(tokio::time::Instant::now() + CANCEL_GRACE);
                    let notif = CancelNotification::new(session.session_id.clone());
                    let _ = session.send_notification(METHOD_SESSION_CANCEL, &notif).await;
                    for (_, pending) in pending_permissions.drain() {
                        let resp = RequestPermissionResponse::new(RequestPermissionOutcome::Cancelled);
                        if let Ok(val) = serde_json::to_value(resp) {
                            let _ = session.send_response(Response::new(pending.rpc_id, Ok(val))).await;
                        }
                    }
                }

                () = &mut cancel_deadline, if cancel_sent => {
                    let _ = event_tx.send(AgentEvent::Notice {
                        text: CANCEL_TIMEOUT_NOTICE.into(),
                    });
                    break Ok(DoneReason::Cancelled);
                }

                answer = self.answer_rx.recv(), if !pending_permissions.is_empty() => {
                    let Some(raw) = answer else {
                        break Ok(DoneReason::Cancelled);
                    };
                    let Some(tagged) = TaggedAnswer::decode(&raw) else {
                        continue;
                    };
                    let Some(pending) = pending_permissions.remove(&tagged.request_id) else {
                        continue;
                    };
                    let perm_outcome = answer_to_outcome(&tagged.answer, &pending.options);
                    let resp = RequestPermissionResponse::new(perm_outcome);
                    if let Ok(val) = serde_json::to_value(resp)
                        && let Err(err) = session.send_response(Response::new(pending.rpc_id, Ok(val))).await
                    {
                        break Err(err.into());
                    }
                }

                line_res = session.read_line() => {
                    let line = match line_res {
                        Ok(line) => line,
                        Err(err) => {
                            self.session = None;
                            break Err(err);
                        }
                    };
                    let Some(msg) = parse_json_line(&line) else {
                        continue;
                    };

                    if matches_response_id(&msg, prompt_id) {
                        match extract_rpc_result(msg, METHOD_SESSION_PROMPT) {
                            Ok(val) => {
                                let resp: PromptResponse = serde_json::from_value(val.clone())
                                    .context("decode ACP session/prompt response")?;
                                session.turns += 1;
                                session.emit_turn_usage(&val, event_tx);
                                break match resp.stop_reason {
                                    StopReason::Cancelled => Ok(DoneReason::Cancelled),
                                    StopReason::MaxTokens => Ok(DoneReason::MaxTokens),
                                    StopReason::MaxTurnRequests => Ok(DoneReason::MaxTurns),
                                    StopReason::Refusal => {
                                        Err(color_eyre::eyre::eyre!(REFUSAL_ERROR))
                                    }
                                    _ => Ok(DoneReason::EndTurn),
                                };
                            }
                            Err(err) => break Err(err),
                        }
                    }

                    if let Some(method) = msg.get("method").and_then(Value::as_str) {
                        if let Some(rpc_id) = incoming_request_id(&msg) {
                            if method == METHOD_REQUEST_PERMISSION {
                                let params = msg.get("params").cloned().unwrap_or(Value::Null);
                                match serde_json::from_value::<RequestPermissionRequest>(params) {
                                    Ok(perm_req) => {
                                        if self.permissions.is_yolo() {
                                            let perm_outcome = pick_option_by_kinds(
                                                &perm_req.options,
                                                &[
                                                    PermissionOptionKind::AllowOnce,
                                                    PermissionOptionKind::AllowAlways,
                                                ],
                                            );
                                            let resp = RequestPermissionResponse::new(perm_outcome);
                                            if let Ok(val) = serde_json::to_value(resp) {
                                                let _ = session
                                                    .send_response(Response::new(rpc_id, Ok(val)))
                                                    .await;
                                            }
                                        } else {
                                            let ui_req_id = format!("acp-perm-{}", self.next_perm_id);
                                            self.next_perm_id += 1;
                                            let (tool, scopes, reason) =
                                                permission_prompt_fields(&perm_req);
                                            pending_permissions.insert(
                                                ui_req_id.clone(),
                                                PendingPermission {
                                                    rpc_id,
                                                    options: perm_req.options,
                                                },
                                            );
                                            let _ = event_tx.send(AgentEvent::PermissionRequest {
                                                id: ui_req_id,
                                                tool,
                                                scopes,
                                                reason,
                                            });
                                        }
                                    }
                                    Err(err) => {
                                        warn!(error = %err, "failed to decode ACP permission request");
                                        let resp = RequestPermissionResponse::new(
                                            RequestPermissionOutcome::Cancelled,
                                        );
                                        if let Ok(val) = serde_json::to_value(resp) {
                                            let _ = session
                                                .send_response(Response::new(rpc_id, Ok(val)))
                                                .await;
                                        }
                                    }
                                }
                            } else {
                                let _ = session.send_method_not_found(rpc_id, method).await;
                            }
                        } else {
                            let params = msg.get("params").cloned().unwrap_or(Value::Null);
                            session.handle_notification(method, &params, Some(event_tx));
                        }
                    }
                }
            }
        };

        if let Some(session) = self.session.as_mut() {
            for (_, pending) in pending_permissions.drain() {
                let resp = RequestPermissionResponse::new(RequestPermissionOutcome::Cancelled);
                if let Ok(val) = serde_json::to_value(resp) {
                    let _ = session
                        .send_response(Response::new(pending.rpc_id, Ok(val)))
                        .await;
                }
            }
        }

        match outcome {
            Ok(reason) => {
                let _ = event_tx.send(self.done_event(reason));
                Ok(())
            }
            Err(err) => Err(err),
        }
    }
}

async fn read_optional_session_line(session: &mut Option<AcpSession>) -> Result<String> {
    match session.as_mut() {
        Some(s) => s.read_line().await,
        None => std::future::pending().await,
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct RawTurnUsage {
    input: u64,
    output: u64,
    cached_read: u64,
    cached_write: u64,
    thought: u64,
    total: u64,
}

impl RawTurnUsage {
    fn is_zero(&self) -> bool {
        self.input == 0
            && self.output == 0
            && self.cached_read == 0
            && self.cached_write == 0
            && self.thought == 0
            && self.total == 0
    }

    fn into_token_usage(self) -> TokenUsage {
        let cached_total = self.cached_read.saturating_add(self.cached_write);
        let output = if self.thought > 0
            && self.total > 0
            && (self.input + self.output + self.thought == self.total
                || self.input + cached_total + self.output + self.thought == self.total)
        {
            self.output.saturating_add(self.thought)
        } else {
            self.output
        };
        let input = if cached_total > 0
            && self.total > 0
            && self.input >= cached_total
            && self.input.saturating_add(output) == self.total
        {
            self.input - cached_total
        } else {
            self.input
        };
        TokenUsage {
            input,
            output,
            cache_creation: self.cached_write,
            cache_read: self.cached_read,
            cost: None,
        }
    }
}

fn json_u64(obj: &Value, keys: &[&str]) -> u64 {
    keys.iter()
        .find_map(|k| obj.get(*k).and_then(Value::as_u64))
        .unwrap_or(0)
}

fn parse_raw_usage(val: &Value) -> Option<RawTurnUsage> {
    if !val.is_object() {
        return None;
    }
    let raw = RawTurnUsage {
        input: json_u64(val, &["inputTokens", "input_tokens"]),
        output: json_u64(val, &["outputTokens", "output_tokens"]),
        cached_read: json_u64(
            val,
            &[
                "cachedReadTokens",
                "cachedInputTokens",
                "cached_read_tokens",
                "cached_input_tokens",
            ],
        ),
        cached_write: json_u64(
            val,
            &[
                "cachedWriteTokens",
                "cacheCreationTokens",
                "cacheWriteInputTokens",
                "cached_write_tokens",
                "cache_creation_tokens",
            ],
        ),
        thought: json_u64(
            val,
            &[
                "thoughtTokens",
                "reasoningTokens",
                "reasoningOutputTokens",
                "thought_tokens",
                "reasoning_tokens",
            ],
        ),
        total: json_u64(val, &["totalTokens", "total_tokens"]),
    };
    (!raw.is_zero()).then_some(raw)
}

fn parse_model_usage_breakdown(prompt_val: &Value) -> Vec<(String, TokenUsage)> {
    let mut out = Vec::new();
    if let Some(items) = prompt_val
        .pointer("/_meta/quota/model_usage")
        .and_then(Value::as_array)
    {
        for item in items {
            let Some(model) = item.get("model").and_then(Value::as_str) else {
                continue;
            };
            if let Some(raw) = item.get("token_count").and_then(parse_raw_usage) {
                out.push((model.to_owned(), raw.into_token_usage()));
            }
        }
    }
    if out.is_empty()
        && let Some(map) = prompt_val
            .pointer("/_meta/usage/modelUsage")
            .and_then(Value::as_object)
    {
        for (model, val) in map {
            if let Some(raw) = parse_raw_usage(val) {
                out.push((model.clone(), raw.into_token_usage()));
            }
        }
    }
    out
}

fn parse_auth_plan(params: &Value) -> Option<String> {
    if let Some(accounts) = params.get("accounts").and_then(Value::as_array) {
        let active = accounts
            .iter()
            .find(|a| a.get("active").and_then(Value::as_bool) == Some(true))
            .or_else(|| accounts.first());
        if let Some(label) = active
            .and_then(|a| a.get("label"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(label.to_owned());
        }
    }
    params
        .pointer("/authStatus/label")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn parse_quota_pools(val: &Value) -> Vec<UsageLimit> {
    let Some(pools) = val.get("pools").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut limits = Vec::new();
    for pool in pools {
        let Some(meters) = pool.get("meters").and_then(Value::as_array) else {
            continue;
        };
        if meters.is_empty() {
            continue;
        }
        let pool_label = pool
            .get("label")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        for meter in meters {
            let label = meter
                .get("label")
                .and_then(Value::as_str)
                .or(pool_label)
                .or_else(|| meter.get("meterId").and_then(Value::as_str))
                .unwrap_or("quota")
                .to_owned();
            let percentage = meter
                .get("usedPercent")
                .and_then(Value::as_f64)
                .map(|p| p.round().clamp(0.0, 100.0) as u32);
            let reset_at = meter
                .get("resetsAt")
                .and_then(Value::as_str)
                .and_then(|s| s.parse::<Timestamp>().ok())
                .map(|ts| ts.as_millisecond().max(0) as u64);
            let detail = match (
                meter.get("remaining").and_then(Value::as_f64),
                meter.get("unit").and_then(Value::as_str),
            ) {
                (Some(rem), Some(unit)) => Some(format!("{rem} {unit} left")),
                (Some(rem), None) => Some(format!("{rem} left")),
                _ => None,
            };
            if percentage.is_none() && detail.is_none() {
                continue;
            }
            limits.push(UsageLimit {
                label,
                percentage,
                reset_at,
                detail,
            });
        }
    }
    limits
}

fn is_generic_model_alias(model_id: &str) -> bool {
    GENERIC_MODEL_ALIASES
        .iter()
        .any(|alias| model_id.eq_ignore_ascii_case(alias))
}

fn muse_sessions_root() -> Option<PathBuf> {
    if let Ok(xdg) = env::var("XDG_DATA_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("muse").join("sessions"));
    }
    env::var("HOME")
        .ok()
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".local/share/muse/sessions"))
}

fn find_muse_session_log(root: &Path, session_id: &str) -> Option<PathBuf> {
    find_muse_session_log_depth(root, session_id, 0)
}

fn find_muse_session_log_depth(dir: &Path, session_id: &str, depth: usize) -> Option<PathBuf> {
    let direct = dir.join(session_id).join(MUSE_SESSION_FILE);
    if direct.is_file() {
        return Some(direct);
    }
    if depth >= MUSE_SEARCH_MAX_DEPTH {
        return None;
    }
    let mut subdirs: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| !n.starts_with('.'))
        })
        .collect();
    // Date folders (YYYY/MM/DD) sort descending so the current session is hit first.
    subdirs.sort_by(|a, b| b.cmp(a));
    for sub in subdirs {
        if let Some(found) = find_muse_session_log_depth(&sub, session_id, depth + 1) {
            return Some(found);
        }
    }
    None
}

fn read_muse_session_usage(path: &Path, last_seq: &mut u64) -> Vec<(String, TokenUsage)> {
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut max_seq = *last_seq;
    let mut entries: Vec<(String, TokenUsage)> = Vec::new();
    for line in text.lines() {
        let Ok(obj) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let seq = obj.get("sequence").and_then(Value::as_u64).unwrap_or(0);
        if seq <= *last_seq {
            continue;
        }
        max_seq = max_seq.max(seq);
        let Some(event) = obj.pointer("/payload/event") else {
            continue;
        };
        if event.get("kind").and_then(Value::as_str) != Some(MUSE_EVENT_MODEL_COMPLETED) {
            continue;
        }
        let Some(usage_val) = event.get("usage") else {
            continue;
        };
        let raw_input = json_u64(usage_val, &["input_tokens"]);
        let output = json_u64(usage_val, &["output_tokens"]);
        let cache_read = json_u64(usage_val, &["cache_read_tokens", "cached_tokens"]);
        let cache_write = json_u64(usage_val, &["cache_write_tokens"]);
        let fresh_input = raw_input.saturating_sub(cache_read.saturating_add(cache_write));
        let delta = TokenUsage {
            input: fresh_input,
            output,
            cache_creation: cache_write,
            cache_read,
            cost: None,
        };
        if delta == TokenUsage::default() {
            continue;
        }
        let model = event
            .get("model")
            .and_then(Value::as_str)
            .filter(|m| !m.is_empty())
            .unwrap_or(MUSE_AGENT_NAME)
            .to_owned();
        if let Some((_, existing)) = entries.iter_mut().find(|(m, _)| *m == model) {
            *existing += delta;
        } else {
            entries.push((model, delta));
        }
    }
    *last_seq = max_seq;
    entries
}

fn extract_model_options(
    options: &[SessionConfigOption],
) -> Option<(SessionConfigId, String, Vec<String>)> {
    let opt = options.iter().find(|opt| {
        opt.category == Some(SessionConfigOptionCategory::Model)
            || opt.id.0.as_ref() == MODEL_CONFIG_ID
    })?;
    let SessionConfigKind::Select(select) = &opt.kind else {
        return None;
    };
    let values = match &select.options {
        SessionConfigSelectOptions::Ungrouped(items) => {
            items.iter().map(|item| item.value.0.to_string()).collect()
        }
        SessionConfigSelectOptions::Grouped(groups) => groups
            .iter()
            .flat_map(|group| group.options.iter().map(|item| item.value.0.to_string()))
            .collect(),
        _ => Vec::new(),
    };
    Some((opt.id.clone(), select.current_value.0.to_string(), values))
}

fn parse_json_line(line: &str) -> Option<Value> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(val) => Some(val),
        Err(err) => {
            debug!(error = %err, line = %trimmed, "ignored non-JSON line from ACP agent");
            None
        }
    }
}

fn incoming_request_id(msg: &Value) -> Option<RequestId> {
    msg.get("id")
        .and_then(|v| serde_json::from_value::<RequestId>(v.clone()).ok())
}

fn matches_response_id(msg: &Value, expected: i64) -> bool {
    msg.get("method").is_none() && msg.get("id").and_then(Value::as_i64) == Some(expected)
}

fn extract_rpc_result(msg: Value, method: &str) -> Result<Value> {
    if let Some(err) = msg.get("error") {
        let code = err.get("code").and_then(Value::as_i64).unwrap_or(-32603);
        let message = err
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("unknown ACP error");
        bail!("ACP `{method}` error ({code}): {message}");
    }
    Ok(msg.get("result").cloned().unwrap_or(Value::Null))
}

fn build_prompt_blocks(input: &AgentInput) -> Vec<ContentBlock> {
    let mut blocks = Vec::new();
    for msg in &input.preamble {
        for block in &msg.content {
            match block {
                MsgContentBlock::Text { text } if !text.is_empty() => {
                    blocks.push(ContentBlock::Text(TextContent::new(text.clone())));
                }
                MsgContentBlock::Image { source } => {
                    blocks.push(ContentBlock::Image(ImageContent::new(
                        source.data.as_ref(),
                        source.media_type.mime(),
                    )));
                }
                _ => {}
            }
        }
    }
    if !input.message.is_empty() || input.images.is_empty() {
        blocks.push(ContentBlock::Text(TextContent::new(input.message.clone())));
    }
    for img in &input.images {
        blocks.push(ContentBlock::Image(ImageContent::new(
            img.data.as_ref(),
            img.media_type.mime(),
        )));
    }
    blocks
}

fn content_block_text(block: &ContentBlock) -> Option<String> {
    match block {
        ContentBlock::Text(t) => Some(t.text.clone()),
        ContentBlock::ResourceLink(link) => Some(format!("[{}]({})", link.name, link.uri)),
        _ => None,
    }
}

fn resolve_tool_name(raw_name: Option<&str>, kind: ToolKind) -> Arc<str> {
    let Some(name) = raw_name.filter(|n| !n.is_empty()) else {
        return Arc::from(tool_kind_label(kind));
    };
    if READ_TOOL_ALIASES
        .iter()
        .any(|alias| name.eq_ignore_ascii_case(alias))
    {
        return Arc::from(READ_TOOL_NAME);
    }
    if LIST_TOOL_ALIASES
        .iter()
        .any(|alias| name.eq_ignore_ascii_case(alias))
    {
        return Arc::from(LIST_TOOL_NAME);
    }
    Arc::from(name)
}

fn clean_tool_title(title: &str, name: &str) -> String {
    if title.is_empty() {
        return name.to_owned();
    }
    if name == READ_TOOL_NAME {
        for prefix in READ_TITLE_PREFIXES {
            if let Some(rest) = title.strip_prefix(prefix)
                && !rest.is_empty()
            {
                return rest.to_owned();
            }
        }
    }
    title.to_owned()
}

fn parse_showing_lines_header(line: &str) -> Option<(usize, usize)> {
    let rest = line.strip_prefix(SHOWING_LINES_PREFIX)?;
    let (range, total_str) = rest.split_once(" of ")?;
    let (start_str, _end_str) = range.split_once('-')?;
    let start = start_str.trim().parse::<usize>().ok()?;
    let total = total_str.trim().parse::<usize>().ok()?;
    Some((start.max(1), total))
}

fn strip_numbered_line(line: &str) -> Option<(usize, &str)> {
    let trimmed = line.trim_start_matches(' ');
    let digits_len = trimmed.bytes().take_while(u8::is_ascii_digit).count();
    if digits_len == 0 {
        return None;
    }
    let nr = trimmed[..digits_len].parse::<usize>().ok()?;
    let after = &trimmed[digits_len..];
    if let Some(rest) = after.strip_prefix(": ") {
        Some((nr, rest))
    } else if after == ":" {
        Some((nr, ""))
    } else if let Some(rest) = after.strip_prefix('→') {
        Some((nr, rest))
    } else if let Some(rest) = after.strip_prefix('\t') {
        Some((nr, rest))
    } else {
        None
    }
}

fn parse_read_code(path: String, text: &str) -> ToolOutput {
    let mut raw_lines = text.lines().peekable();
    let header = raw_lines
        .peek()
        .and_then(|line| parse_showing_lines_header(line));
    if header.is_some() {
        raw_lines.next();
    }
    let body: Vec<&str> = raw_lines.collect();

    let mut first_nr = None;
    let mut stripped = Vec::with_capacity(body.len());
    let mut all_numbered = !body.is_empty();
    for line in &body {
        if let Some((nr, content)) = strip_numbered_line(line) {
            if first_nr.is_none() {
                first_nr = Some(nr);
            }
            stripped.push(content.to_owned());
        } else {
            all_numbered = false;
            break;
        }
    }

    let lines = if all_numbered {
        stripped
    } else {
        body.into_iter().map(str::to_owned).collect()
    };
    let start_line = header
        .map(|(start, _)| start)
        .or(if all_numbered { first_nr } else { None })
        .unwrap_or(1)
        .max(1);
    let total_lines = header.map_or(lines.len(), |(_, total)| total.max(lines.len()));

    ToolOutput::ReadCode {
        path,
        start_line,
        lines,
        total_lines,
        instructions: None,
    }
}

fn tool_kind_label(kind: ToolKind) -> &'static str {
    match kind {
        ToolKind::Read => "read",
        ToolKind::Edit => "edit",
        ToolKind::Delete => "delete",
        ToolKind::Move => "move",
        ToolKind::Search => "search",
        ToolKind::Execute => "bash",
        ToolKind::Think => "think",
        ToolKind::Fetch => "fetch",
        ToolKind::SwitchMode => "mode",
        _ => DEFAULT_TOOL_NAME,
    }
}

fn apply_tool_contents(state: &mut AcpToolState, contents: &[ToolCallContent]) {
    if contents.is_empty() {
        return;
    }
    let mut text_parts = Vec::new();
    for item in contents {
        match item {
            ToolCallContent::Diff(diff) => {
                state.diff = Some(diff.clone());
            }
            ToolCallContent::Content(content) => {
                if let Some(text) = content_block_text(&content.content)
                    && !text.is_empty()
                {
                    text_parts.push(text);
                }
            }
            _ => {}
        }
    }
    if !text_parts.is_empty() {
        state.output_text = text_parts.join("\n");
    }
}

fn emit_tool_start(id: &str, state: &AcpToolState, event_tx: &EventSender) {
    let _ = event_tx.send(AgentEvent::ToolStart(Box::new(ToolStartEvent {
        id: id.to_owned(),
        tool: Arc::clone(&state.name),
        summary: state.title.clone(),
        render_header: None,
        annotation: None,
        input: None,
        raw_input: state.raw_input.clone(),
        output: None,
    })));
}

fn emit_tool_done(
    id: &str,
    state: &AcpToolState,
    is_error: bool,
    raw_output: Option<&Value>,
    event_tx: &EventSender,
) {
    let output = if let Some(ref diff) = state.diff {
        ToolOutput::Diff {
            path: diff.path.to_string_lossy().into_owned(),
            before: diff.old_text.clone().unwrap_or_default(),
            after: diff.new_text.clone(),
            summary: state.title.clone(),
        }
    } else if state.is_read_file() && !is_error && !state.output_text.is_empty() {
        parse_read_code(state.read_path(), &state.output_text)
    } else if !state.output_text.is_empty() {
        ToolOutput::Plain(TextOutput::from(state.output_text.clone()))
    } else if let Some(raw) = raw_output {
        let rendered = match raw {
            Value::String(s) => s.clone(),
            Value::Null => String::new(),
            other => serde_json::to_string_pretty(other).unwrap_or_default(),
        };
        ToolOutput::Plain(TextOutput::from(rendered))
    } else {
        ToolOutput::Plain(TextOutput::from(String::new()))
    };
    let _ = event_tx.send(AgentEvent::ToolDone(Box::new(ToolDoneEvent::new(
        id.to_owned(),
        Arc::clone(&state.name),
        output,
        is_error,
    ))));
}

fn permission_prompt_fields(
    req: &RequestPermissionRequest,
) -> (ToolKey, Vec<String>, Option<String>) {
    let raw_name = req
        .tool_call
        .fields
        .name
        .as_deref()
        .filter(|n| !n.is_empty())
        .or_else(|| req.tool_call.fields.kind.map(tool_kind_label))
        .unwrap_or(DEFAULT_TOOL_NAME);
    let sanitized: String = raw_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(64)
        .collect();
    let tool = ToolKey::parse(&sanitized)
        .unwrap_or_else(|_| ToolKey::Native(Arc::from(DEFAULT_TOOL_NAME)));

    let scope = req
        .tool_call
        .fields
        .title
        .clone()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            req.tool_call
                .fields
                .locations
                .as_ref()
                .and_then(|locs| locs.first())
                .map(|loc| loc.path.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| FALLBACK_SCOPE_LABEL.to_owned());

    let options_hint = req
        .options
        .iter()
        .map(|o| o.name.as_str())
        .collect::<Vec<_>>()
        .join(" / ");
    let reason = (!options_hint.is_empty()).then_some(options_hint);
    (tool, vec![scope], reason)
}

fn pick_option_by_kinds(
    options: &[PermissionOption],
    preferred: &[PermissionOptionKind],
) -> RequestPermissionOutcome {
    for kind in preferred {
        if let Some(opt) = options.iter().find(|o| o.kind == *kind) {
            return RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new(
                PermissionOptionId::from(opt.option_id.0.clone()),
            ));
        }
    }
    RequestPermissionOutcome::Cancelled
}

fn answer_to_outcome(
    answer: &PermissionAnswer,
    options: &[PermissionOption],
) -> RequestPermissionOutcome {
    match answer {
        PermissionAnswer::AllowOnce => pick_option_by_kinds(
            options,
            &[
                PermissionOptionKind::AllowOnce,
                PermissionOptionKind::AllowAlways,
            ],
        ),
        PermissionAnswer::AllowSession
        | PermissionAnswer::AllowAlwaysProject
        | PermissionAnswer::AllowAlwaysGlobal => pick_option_by_kinds(
            options,
            &[
                PermissionOptionKind::AllowAlways,
                PermissionOptionKind::AllowOnce,
            ],
        ),
        PermissionAnswer::Deny
        | PermissionAnswer::DenyWithGuidance(_)
        | PermissionAnswer::Unattended => pick_option_by_kinds(
            options,
            &[
                PermissionOptionKind::RejectOnce,
                PermissionOptionKind::RejectAlways,
            ],
        ),
        PermissionAnswer::DenyAlwaysProject | PermissionAnswer::DenyAlwaysGlobal => {
            pick_option_by_kinds(
                options,
                &[
                    PermissionOptionKind::RejectAlways,
                    PermissionOptionKind::RejectOnce,
                ],
            )
        }
    }
}

fn parse_acp_timestamp(value: &str) -> Option<u64> {
    let ts: Timestamp = value.parse().ok()?;
    u64::try_from(ts.as_second()).ok()
}

fn find_preferred_mode(available: &[String], candidates: &[&str]) -> Option<String> {
    candidates.iter().find_map(|candidate| {
        available
            .iter()
            .find(|m| m.eq_ignore_ascii_case(candidate))
            .cloned()
    })
}

fn select_mode_target(available: &[String], mode: &AgentMode, yolo: bool) -> Option<String> {
    match mode {
        AgentMode::Plan(_) => find_preferred_mode(available, PLAN_MODES),
        AgentMode::Build if yolo => find_preferred_mode(available, YOLO_MODES)
            .or_else(|| find_preferred_mode(available, BUILD_MODES)),
        AgentMode::Build => find_preferred_mode(available, BUILD_MODES),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use agent_client_protocol_schema::v1::{
        AgentCapabilities, InitializeResponse, PermissionOption, PermissionOptionId,
        PermissionOptionKind, RequestPermissionOutcome, ToolCallUpdateFields,
    };
    use arc_swap::ArcSwap;
    use maki_agent::{
        AgentEvent, AgentInput, AgentMode, CancelMap, DoneReason, HistorySnapshot, InputSource,
        SessionMailbox, ToolOutput,
    };
    use maki_config::PermissionsConfig;
    use maki_config::project::{self, TrustMode};
    use maki_providers::RequestOptions;
    use maki_storage::id::MakiId;
    use serde_json::{Value, json};
    use test_case::test_case;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, duplex};
    use tokio::sync::mpsc::unbounded_channel;
    use tokio::time::timeout;

    use super::*;
    use crate::agent::shared_queue::{QueueItem, QueuedInput};

    const TEST_TIMEOUT: Duration = Duration::from_secs(5);
    const SESSION_ID: &str = "sess-test-1";
    const HELLO_PROMPT: &str = "say hi";
    const REPLY_CHUNK_1: &str = "Hello, ";
    const REPLY_CHUNK_2: &str = "world!";
    const THOUGHT_TEXT: &str = "thinking...";
    const TOOL_ID: &str = "call_1";
    const TOOL_TITLE: &str = "Edit foo.rs";
    const DIFF_PATH: &str = "/tmp/foo.rs";
    const DIFF_OLD: &str = "old\n";
    const DIFF_NEW: &str = "new\n";
    const OPT_ALLOW_ONCE: &str = "allow_once";
    const OPT_ALLOW_ALWAYS: &str = "allow_always";
    const OPT_REJECT_ONCE: &str = "reject_once";
    const OPT_REJECT_ALWAYS: &str = "reject_always";

    fn test_permissions(yolo: bool) -> Arc<PermissionManager> {
        let cwd = PathBuf::from("/tmp");
        Arc::new(PermissionManager::new(
            PermissionsConfig {
                yolo,
                ..Default::default()
            },
            cwd.clone(),
            project::resolve_noninteractive(&cwd, TrustMode::Session).project_config,
            Arc::default(),
        ))
    }

    #[test_case("agy", "agy", &["acp"] ; "agy_preset")]
    #[test_case("AGY", "agy", &["acp"] ; "agy_preset_case_insensitive")]
    #[test_case("antigravity", "agy", &["acp"] ; "antigravity_preset")]
    #[test_case("claude", "npx", &["-y", "@agentclientprotocol/claude-agent-acp"] ; "claude_preset")]
    #[test_case("claude-code", "npx", &["-y", "@agentclientprotocol/claude-agent-acp"] ; "claude_code_preset")]
    #[test_case("codex", "npx", &["-y", "@agentclientprotocol/codex-acp"] ; "codex_preset")]
    #[test_case("mistral", "vibe-acp", &[] ; "mistral_preset")]
    #[test_case("vibe", "vibe-acp", &[] ; "vibe_preset")]
    #[test_case("grok", "grok", &["agent", "stdio"] ; "grok_preset")]
    #[test_case("opencode", "opencode", &["acp"] ; "opencode_preset")]
    #[test_case("opencode2", "opencode2", &["acp"] ; "opencode2_preset")]
    #[test_case("muse", "muse", &["acp"] ; "muse_preset")]
    #[test_case("agy acp --verbose", "agy", &["acp", "--verbose"] ; "custom_command_not_expanded")]
    fn parse_expands_presets_and_keeps_custom_commands(
        input: &str,
        expected_program: &str,
        expected_args: &[&str],
    ) {
        let cfg = AcpAgentConfig::parse(input, None).unwrap();
        assert_eq!(cfg.program, expected_program);
        assert_eq!(cfg.args, expected_args);
    }

    #[test_case("agy acp", None, "acp:agy" ; "direct_binary")]
    #[test_case("/usr/local/bin/agy acp", Some("gemini-4"), "acp:agy/gemini-4" ; "binary_with_path_and_model")]
    #[test_case("npx -y @agentclientprotocol/claude-agent-acp", None, "acp:claude-agent-acp" ; "npx_scoped_package")]
    fn display_id_formats_clean_label(cmd: &str, model: Option<&str>, expected: &str) {
        let cfg = AcpAgentConfig::parse(cmd, model.map(str::to_owned)).unwrap();
        assert_eq!(cfg.display_id(), expected);
    }

    #[test]
    fn parse_rejects_empty_command() {
        assert!(AcpAgentConfig::parse("   ", None).is_err());
    }

    #[test_case(Some("read_file"), ToolKind::Read => "read" ; "agy_read_file")]
    #[test_case(Some("Read"), ToolKind::Read => "read" ; "claude_read")]
    #[test_case(Some("list_dir"), ToolKind::Read => "list" ; "agy_list_dir")]
    #[test_case(Some("run_command"), ToolKind::Execute => "run_command" ; "keeps_non_read_name")]
    #[test_case(None, ToolKind::Read => "read" ; "falls_back_to_kind")]
    fn resolve_tool_name_normalizes_read_aliases(raw: Option<&str>, kind: ToolKind) -> String {
        resolve_tool_name(raw, kind).to_string()
    }

    #[test_case("File snake/snake.lua", "read" => "snake/snake.lua" ; "strips_file_prefix")]
    #[test_case("Read src/lib.rs", "read" => "src/lib.rs" ; "strips_read_prefix")]
    #[test_case("File something", "bash" => "File something" ; "keeps_other_tool_titles")]
    fn clean_tool_title_trims_redundant_read_prefix(title: &str, name: &str) -> String {
        clean_tool_title(title, name)
    }

    #[test]
    fn parse_read_code_handles_agy_and_claude_formats() {
        let agy = "Showing lines 81-83 of 220\n81: local a = 1\n82:\n83: return a";
        match parse_read_code("snake/snake.lua".into(), agy) {
            ToolOutput::ReadCode {
                path,
                start_line,
                lines,
                total_lines,
                ..
            } => {
                assert_eq!(path, "snake/snake.lua");
                assert_eq!(start_line, 81);
                assert_eq!(total_lines, 220);
                assert_eq!(lines, vec!["local a = 1", "", "return a"]);
            }
            other => panic!("expected ReadCode, got {other:?}"),
        }

        let claude = "     5→fn main() {}\n     6→// end";
        match parse_read_code("main.rs".into(), claude) {
            ToolOutput::ReadCode {
                start_line,
                lines,
                total_lines,
                ..
            } => {
                assert_eq!(start_line, 5);
                assert_eq!(total_lines, 2);
                assert_eq!(lines, vec!["fn main() {}", "// end"]);
            }
            other => panic!("expected ReadCode, got {other:?}"),
        }
    }

    #[test_case(&["default", "accept-edits", "auto", "plan"], false, false => Some("default".into()) ; "agy_build_default")]
    #[test_case(&["default", "accept-edits", "auto", "plan"], false, true => Some("auto".into()) ; "agy_build_yolo")]
    #[test_case(&["default", "accept-edits", "auto", "plan"], true, true => Some("plan".into()) ; "agy_plan_ignores_yolo")]
    #[test_case(&["default", "acceptEdits", "plan", "dontAsk", "bypassPermissions"], false, true => Some("bypassPermissions".into()) ; "claude_prefers_bypass")]
    #[test_case(&["default", "plan"], false, true => Some("default".into()) ; "fallback_when_no_yolo_mode")]
    fn select_mode_target_picks_expected_mode(
        available: &[&str],
        plan: bool,
        yolo: bool,
    ) -> Option<String> {
        let modes: Vec<String> = available.iter().map(|s| (*s).to_owned()).collect();
        let agent_mode = if plan {
            AgentMode::Plan(PathBuf::from("/tmp/plan.md"))
        } else {
            AgentMode::Build
        };
        select_mode_target(&modes, &agent_mode, yolo)
    }

    #[test_case(PermissionAnswer::AllowOnce, OPT_ALLOW_ONCE ; "allow_once")]
    #[test_case(PermissionAnswer::AllowSession, OPT_ALLOW_ALWAYS ; "allow_session")]
    #[test_case(PermissionAnswer::Deny, OPT_REJECT_ONCE ; "deny")]
    #[test_case(PermissionAnswer::DenyAlwaysProject, OPT_REJECT_ALWAYS ; "deny_always")]
    fn answer_maps_to_expected_permission_option(answer: PermissionAnswer, expected_id: &str) {
        let options = vec![
            PermissionOption::new(
                PermissionOptionId::from(OPT_ALLOW_ONCE),
                "Allow once",
                PermissionOptionKind::AllowOnce,
            ),
            PermissionOption::new(
                PermissionOptionId::from(OPT_ALLOW_ALWAYS),
                "Allow always",
                PermissionOptionKind::AllowAlways,
            ),
            PermissionOption::new(
                PermissionOptionId::from(OPT_REJECT_ONCE),
                "Reject once",
                PermissionOptionKind::RejectOnce,
            ),
            PermissionOption::new(
                PermissionOptionId::from(OPT_REJECT_ALWAYS),
                "Reject always",
                PermissionOptionKind::RejectAlways,
            ),
        ];
        match answer_to_outcome(&answer, &options) {
            RequestPermissionOutcome::Selected(selected) => {
                assert_eq!(selected.option_id.0.as_ref(), expected_id);
            }
            other => panic!("expected Selected({expected_id}), got {other:?}"),
        }
    }

    fn make_input(text: &str) -> AgentInput {
        let opts = RequestOptions::default();
        AgentInput {
            message: text.to_owned(),
            mode: AgentMode::Build,
            images: Vec::new(),
            preamble: Vec::new(),
            earlier: Vec::new(),
            thinking: opts.thinking,
            fast: opts.fast,
            workflow: false,
            prompt: None,
            source: InputSource::Tui,
        }
    }

    async fn write_rpc(writer: &mut (impl AsyncWrite + Unpin), val: &Value) {
        let mut s = serde_json::to_string(val).unwrap();
        s.push('\n');
        writer.write_all(s.as_bytes()).await.unwrap();
        writer.flush().await.unwrap();
    }

    async fn read_rpc(lines: &mut Lines<BufReader<impl AsyncRead + Unpin>>) -> Value {
        let line = timeout(TEST_TIMEOUT, lines.next_line())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        serde_json::from_str(&line).unwrap()
    }

    #[tokio::test]
    async fn full_prompt_streams_thought_tool_diff_permission_and_text() {
        let (client_in, server_in) = duplex(16 * 1024);
        let (server_out, client_out) = duplex(16 * 1024);
        let (_stderr_w, client_err) = duplex(1024);

        let io = Mutex::new(Some(AcpIo {
            stdin: Box::new(client_in),
            stdout: Box::new(client_out),
            stderr: Box::new(client_err),
            process: None,
        }));

        let (agent_tx, mut agent_rx) = unbounded_channel();
        let (answer_tx, answer_rx) = unbounded_channel();
        let (queue_tx, queue_rx, notify_rx) = shared_queue::queue();
        let cancels = RunCancels::new();
        let ends = LoopEnds {
            shared_history: Arc::new(ArcSwap::from_pointee(HistorySnapshot::default())),
            agent_tx,
            answer_rx,
            queue: Arc::new(queue_rx),
            notify_rx,
            cancels: Arc::clone(&cancels),
            mailbox: SessionMailbox::register(MakiId::generate()),
            subagent_cancels: Arc::new(CancelMap::new()),
        };

        let (_cmd_tx, cmd_rx) = unbounded_channel();
        let cfg = AcpAgentConfig::parse("fake-acp", None).unwrap();
        let acp_loop = AcpLoop::with_spawner(
            cfg,
            ends,
            cmd_rx,
            None,
            test_permissions(false),
            AcpSessionMeta::default(),
            AcpSessionStart::New,
            PathBuf::from("/tmp"),
            Box::new(move |_| {
                io.lock()
                    .unwrap()
                    .take()
                    .ok_or_else(|| io::Error::other("already spawned"))
            }),
        );
        let loop_task = tokio::spawn(acp_loop.run());

        let server_task = tokio::spawn(async move {
            let mut reader = BufReader::new(server_in).lines();
            let mut writer = server_out;

            let init_msg = read_rpc(&mut reader).await;
            assert_eq!(init_msg["method"], METHOD_INITIALIZE);
            let init_resp = InitializeResponse::new(ProtocolVersion::V1)
                .agent_capabilities(AgentCapabilities::new());
            write_rpc(
                &mut writer,
                &json!({"jsonrpc": JSONRPC_VERSION, "id": init_msg["id"], "result": init_resp}),
            )
            .await;

            let new_msg = read_rpc(&mut reader).await;
            assert_eq!(new_msg["method"], METHOD_SESSION_NEW);
            let new_resp = NewSessionResponse::new(SESSION_ID);
            write_rpc(
                &mut writer,
                &json!({"jsonrpc": JSONRPC_VERSION, "id": new_msg["id"], "result": new_resp}),
            )
            .await;

            let prompt_msg = read_rpc(&mut reader).await;
            assert_eq!(prompt_msg["method"], METHOD_SESSION_PROMPT);

            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "method": METHOD_SESSION_UPDATE,
                    "params": {
                        "sessionId": SESSION_ID,
                        "update": {
                            "sessionUpdate": "agent_thought_chunk",
                            "content": {"type": "text", "text": THOUGHT_TEXT}
                        }
                    }
                }),
            )
            .await;

            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "method": METHOD_SESSION_UPDATE,
                    "params": {
                        "sessionId": SESSION_ID,
                        "update": {
                            "sessionUpdate": "tool_call",
                            "toolCallId": TOOL_ID,
                            "title": TOOL_TITLE,
                            "kind": "edit",
                            "status": "in_progress"
                        }
                    }
                }),
            )
            .await;

            let perm_req = RequestPermissionRequest::new(
                SESSION_ID,
                ToolCallUpdate::new(TOOL_ID, ToolCallUpdateFields::default().title(TOOL_TITLE)),
                vec![PermissionOption::new(
                    PermissionOptionId::from(OPT_ALLOW_ONCE),
                    "Allow once",
                    PermissionOptionKind::AllowOnce,
                )],
            );
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "id": 99,
                    "method": METHOD_REQUEST_PERMISSION,
                    "params": perm_req
                }),
            )
            .await;

            let perm_reply = read_rpc(&mut reader).await;
            assert_eq!(perm_reply["id"], 99);
            assert_eq!(perm_reply["result"]["outcome"]["optionId"], OPT_ALLOW_ONCE);

            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "method": METHOD_SESSION_UPDATE,
                    "params": {
                        "sessionId": SESSION_ID,
                        "update": {
                            "sessionUpdate": "tool_call_update",
                            "toolCallId": TOOL_ID,
                            "status": "completed",
                            "content": [{
                                "type": "diff",
                                "path": DIFF_PATH,
                                "oldText": DIFF_OLD,
                                "newText": DIFF_NEW
                            }]
                        }
                    }
                }),
            )
            .await;

            for chunk in [REPLY_CHUNK_1, REPLY_CHUNK_2] {
                write_rpc(
                    &mut writer,
                    &json!({
                        "jsonrpc": JSONRPC_VERSION,
                        "method": METHOD_SESSION_UPDATE,
                        "params": {
                            "sessionId": SESSION_ID,
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": chunk}
                            }
                        }
                    }),
                )
                .await;
            }

            let prompt_resp = PromptResponse::new(StopReason::EndTurn);
            write_rpc(
                &mut writer,
                &json!({"jsonrpc": JSONRPC_VERSION, "id": prompt_msg["id"], "result": prompt_resp}),
            )
            .await;
        });

        queue_tx.push(QueueItem::Message(QueuedInput {
            text: HELLO_PROMPT.into(),
            input: make_input(HELLO_PROMPT),
            run_id: 1,
            displayed: true,
        }));

        let mut got_thought = String::new();
        let mut got_text = String::new();
        let mut got_diff = false;
        let mut got_done = false;

        while let Some(env) = timeout(TEST_TIMEOUT, agent_rx.recv()).await.unwrap() {
            match env.event {
                AgentEvent::ThinkingDelta { text } => got_thought.push_str(&text),
                AgentEvent::TextDelta { text } => got_text.push_str(&text),
                AgentEvent::PermissionRequest { id, .. } => {
                    let encoded = TaggedAnswer::new(&id, PermissionAnswer::AllowOnce).encode();
                    answer_tx.send(encoded).unwrap();
                }
                AgentEvent::ToolDone(done) => {
                    if let ToolOutput::Diff {
                        path,
                        before,
                        after,
                        ..
                    } = &*done.output
                    {
                        assert_eq!(path, DIFF_PATH);
                        assert_eq!(before, DIFF_OLD);
                        assert_eq!(after, DIFF_NEW);
                        got_diff = true;
                    }
                }
                AgentEvent::Done { reason, .. } => {
                    assert_eq!(reason, DoneReason::EndTurn);
                    got_done = true;
                }
                AgentEvent::QueueDrained => break,
                _ => {}
            }
        }

        drop(queue_tx);
        server_task.await.unwrap();
        loop_task.await.unwrap();

        assert_eq!(got_thought, THOUGHT_TEXT);
        assert_eq!(got_text, format!("{REPLY_CHUNK_1}{REPLY_CHUNK_2}"));
        assert!(got_diff);
        assert!(got_done);
    }

    #[tokio::test]
    async fn cancel_sends_session_cancel_and_cancels_pending_permission() {
        let (client_in, server_in) = duplex(16 * 1024);
        let (server_out, client_out) = duplex(16 * 1024);
        let (_stderr_w, client_err) = duplex(1024);

        let io = Mutex::new(Some(AcpIo {
            stdin: Box::new(client_in),
            stdout: Box::new(client_out),
            stderr: Box::new(client_err),
            process: None,
        }));

        let (agent_tx, mut agent_rx) = unbounded_channel();
        let (_answer_tx, answer_rx) = unbounded_channel();
        let (queue_tx, queue_rx, notify_rx) = shared_queue::queue();
        let cancels = RunCancels::new();
        let ends = LoopEnds {
            shared_history: Arc::new(ArcSwap::from_pointee(HistorySnapshot::default())),
            agent_tx,
            answer_rx,
            queue: Arc::new(queue_rx),
            notify_rx,
            cancels: Arc::clone(&cancels),
            mailbox: SessionMailbox::register(MakiId::generate()),
            subagent_cancels: Arc::new(CancelMap::new()),
        };

        let (_cmd_tx, cmd_rx) = unbounded_channel();
        let cfg = AcpAgentConfig::parse("fake-acp", None).unwrap();
        let acp_loop = AcpLoop::with_spawner(
            cfg,
            ends,
            cmd_rx,
            None,
            test_permissions(false),
            AcpSessionMeta::default(),
            AcpSessionStart::New,
            PathBuf::from("/tmp"),
            Box::new(move |_| {
                io.lock()
                    .unwrap()
                    .take()
                    .ok_or_else(|| io::Error::other("already spawned"))
            }),
        );
        let loop_task = tokio::spawn(acp_loop.run());

        let server_task = tokio::spawn(async move {
            let mut reader = BufReader::new(server_in).lines();
            let mut writer = server_out;

            let init_msg = read_rpc(&mut reader).await;
            let init_resp = InitializeResponse::new(ProtocolVersion::V1)
                .agent_capabilities(AgentCapabilities::new());
            write_rpc(
                &mut writer,
                &json!({"jsonrpc": JSONRPC_VERSION, "id": init_msg["id"], "result": init_resp}),
            )
            .await;

            let new_msg = read_rpc(&mut reader).await;
            let new_resp = NewSessionResponse::new(SESSION_ID);
            write_rpc(
                &mut writer,
                &json!({"jsonrpc": JSONRPC_VERSION, "id": new_msg["id"], "result": new_resp}),
            )
            .await;

            let prompt_msg = read_rpc(&mut reader).await;

            let perm_req = RequestPermissionRequest::new(
                SESSION_ID,
                ToolCallUpdate::new(TOOL_ID, ToolCallUpdateFields::default().title(TOOL_TITLE)),
                vec![PermissionOption::new(
                    PermissionOptionId::from(OPT_ALLOW_ONCE),
                    "Allow once",
                    PermissionOptionKind::AllowOnce,
                )],
            );
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "id": 77,
                    "method": METHOD_REQUEST_PERMISSION,
                    "params": perm_req
                }),
            )
            .await;

            let cancel_notif = read_rpc(&mut reader).await;
            assert_eq!(cancel_notif["method"], METHOD_SESSION_CANCEL);
            let perm_reply = read_rpc(&mut reader).await;
            assert_eq!(perm_reply["id"], 77);
            assert_eq!(perm_reply["result"]["outcome"]["outcome"], "cancelled");

            let prompt_resp = PromptResponse::new(StopReason::Cancelled);
            write_rpc(
                &mut writer,
                &json!({"jsonrpc": JSONRPC_VERSION, "id": prompt_msg["id"], "result": prompt_resp}),
            )
            .await;
        });

        queue_tx.push(QueueItem::Message(QueuedInput {
            text: HELLO_PROMPT.into(),
            input: make_input(HELLO_PROMPT),
            run_id: 1,
            displayed: true,
        }));

        let mut got_cancelled = false;
        while let Some(env) = timeout(TEST_TIMEOUT, agent_rx.recv()).await.unwrap() {
            match env.event {
                AgentEvent::PermissionRequest { .. } => {
                    cancels.cancel(1);
                }
                AgentEvent::Done { reason, .. } => {
                    assert_eq!(reason, DoneReason::Cancelled);
                    got_cancelled = true;
                }
                AgentEvent::QueueDrained => break,
                _ => {}
            }
        }

        drop(queue_tx);
        server_task.await.unwrap();
        loop_task.await.unwrap();
        assert!(got_cancelled);
    }

    #[tokio::test]
    async fn yolo_auto_approves_permission_requests() {
        let (client_in, server_in) = duplex(16 * 1024);
        let (server_out, client_out) = duplex(16 * 1024);
        let (_stderr_w, client_err) = duplex(1024);

        let io = Mutex::new(Some(AcpIo {
            stdin: Box::new(client_in),
            stdout: Box::new(client_out),
            stderr: Box::new(client_err),
            process: None,
        }));

        let (agent_tx, mut agent_rx) = unbounded_channel();
        let (answer_tx, answer_rx) = unbounded_channel();
        let (queue_tx, queue_rx, notify_rx) = shared_queue::queue();
        let cancels = RunCancels::new();
        let ends = LoopEnds {
            shared_history: Arc::new(ArcSwap::from_pointee(HistorySnapshot::default())),
            agent_tx,
            answer_rx,
            queue: Arc::new(queue_rx),
            notify_rx,
            cancels: Arc::clone(&cancels),
            mailbox: SessionMailbox::register(MakiId::generate()),
            subagent_cancels: Arc::new(CancelMap::new()),
        };

        let (_cmd_tx, cmd_rx) = unbounded_channel();
        let permissions = test_permissions(false);
        let cfg = AcpAgentConfig::parse("fake-acp", None).unwrap();
        let acp_loop = AcpLoop::with_spawner(
            cfg,
            ends,
            cmd_rx,
            None,
            Arc::clone(&permissions),
            AcpSessionMeta::default(),
            AcpSessionStart::New,
            PathBuf::from("/tmp"),
            Box::new(move |_| {
                io.lock()
                    .unwrap()
                    .take()
                    .ok_or_else(|| io::Error::other("already spawned"))
            }),
        );
        let loop_task = tokio::spawn(acp_loop.run());

        let server_task = tokio::spawn(async move {
            let mut reader = BufReader::new(server_in).lines();
            let mut writer = server_out;

            let init_msg = read_rpc(&mut reader).await;
            write_rpc(
                &mut writer,
                &json!({"jsonrpc": JSONRPC_VERSION, "id": init_msg["id"], "result": InitializeResponse::new(ProtocolVersion::V1).agent_capabilities(AgentCapabilities::new())}),
            )
            .await;

            let new_msg = read_rpc(&mut reader).await;
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "id": new_msg["id"],
                    "result": {
                        "sessionId": SESSION_ID,
                        "modes": {
                            "currentModeId": "default",
                            "availableModes": [
                                {"id": "default", "name": "Default"},
                                {"id": "auto", "name": "Auto"},
                                {"id": "plan", "name": "Plan"}
                            ]
                        }
                    }
                }),
            )
            .await;

            let set_auto = read_rpc(&mut reader).await;
            assert_eq!(set_auto["method"], METHOD_SESSION_SET_MODE);
            assert_eq!(set_auto["params"]["modeId"], "auto");
            write_rpc(
                &mut writer,
                &json!({"jsonrpc": JSONRPC_VERSION, "id": set_auto["id"], "result": {}}),
            )
            .await;

            let prompt_msg = read_rpc(&mut reader).await;
            let perm_req = RequestPermissionRequest::new(
                SESSION_ID,
                ToolCallUpdate::new(TOOL_ID, ToolCallUpdateFields::default().title(TOOL_TITLE)),
                vec![
                    PermissionOption::new(
                        PermissionOptionId::from(OPT_ALLOW_ONCE),
                        "Allow once",
                        PermissionOptionKind::AllowOnce,
                    ),
                    PermissionOption::new(
                        PermissionOptionId::from(OPT_ALLOW_ALWAYS),
                        "Allow always",
                        PermissionOptionKind::AllowAlways,
                    ),
                ],
            );
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "id": 55,
                    "method": METHOD_REQUEST_PERMISSION,
                    "params": perm_req
                }),
            )
            .await;

            let perm_reply = read_rpc(&mut reader).await;
            assert_eq!(perm_reply["id"], 55);
            assert_eq!(perm_reply["result"]["outcome"]["optionId"], OPT_ALLOW_ONCE);

            write_rpc(
                &mut writer,
                &json!({"jsonrpc": JSONRPC_VERSION, "id": prompt_msg["id"], "result": PromptResponse::new(StopReason::EndTurn)}),
            )
            .await;

            let set_default = read_rpc(&mut reader).await;
            assert_eq!(set_default["method"], METHOD_SESSION_SET_MODE);
            assert_eq!(set_default["params"]["modeId"], "default");
            write_rpc(
                &mut writer,
                &json!({"jsonrpc": JSONRPC_VERSION, "id": set_default["id"], "result": {}}),
            )
            .await;

            let prompt_msg_2 = read_rpc(&mut reader).await;
            let perm_req_2 = RequestPermissionRequest::new(
                SESSION_ID,
                ToolCallUpdate::new(TOOL_ID, ToolCallUpdateFields::default().title(TOOL_TITLE)),
                vec![PermissionOption::new(
                    PermissionOptionId::from(OPT_ALLOW_ONCE),
                    "Allow once",
                    PermissionOptionKind::AllowOnce,
                )],
            );
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "id": 56,
                    "method": METHOD_REQUEST_PERMISSION,
                    "params": perm_req_2
                }),
            )
            .await;

            let perm_reply_2 = read_rpc(&mut reader).await;
            assert_eq!(perm_reply_2["id"], 56);
            assert_eq!(
                perm_reply_2["result"]["outcome"]["optionId"],
                OPT_ALLOW_ONCE
            );

            write_rpc(
                &mut writer,
                &json!({"jsonrpc": JSONRPC_VERSION, "id": prompt_msg_2["id"], "result": PromptResponse::new(StopReason::EndTurn)}),
            )
            .await;
        });

        assert!(permissions.toggle_yolo());
        queue_tx.push(QueueItem::Message(QueuedInput {
            text: HELLO_PROMPT.into(),
            input: make_input(HELLO_PROMPT),
            run_id: 1,
            displayed: true,
        }));

        while let Some(env) = timeout(TEST_TIMEOUT, agent_rx.recv()).await.unwrap() {
            match env.event {
                AgentEvent::PermissionRequest { .. } => {
                    panic!("yolo mode must not prompt the UI");
                }
                AgentEvent::QueueDrained => break,
                _ => {}
            }
        }

        assert!(!permissions.toggle_yolo());
        queue_tx.push(QueueItem::Message(QueuedInput {
            text: HELLO_PROMPT.into(),
            input: make_input(HELLO_PROMPT),
            run_id: 2,
            displayed: true,
        }));

        let mut prompted_after_disable = false;
        while let Some(env) = timeout(TEST_TIMEOUT, agent_rx.recv()).await.unwrap() {
            match env.event {
                AgentEvent::PermissionRequest { id, .. } => {
                    prompted_after_disable = true;
                    let encoded = TaggedAnswer {
                        request_id: id,
                        answer: PermissionAnswer::AllowOnce,
                    }
                    .encode();
                    answer_tx.send(encoded).unwrap();
                }
                AgentEvent::QueueDrained => break,
                _ => {}
            }
        }
        assert!(prompted_after_disable);

        drop(queue_tx);
        server_task.await.unwrap();
        loop_task.await.unwrap();
    }

    #[tokio::test]
    async fn discovers_models_and_switches_live_via_command() {
        const MODEL_FIRST: &str = "gemini-4-neon";
        const MODEL_SECOND: &str = "claude-opus-5-5";

        let (client_in, server_in) = duplex(16 * 1024);
        let (server_out, client_out) = duplex(16 * 1024);
        let (_stderr_w, client_err) = duplex(1024);

        let io = Mutex::new(Some(AcpIo {
            stdin: Box::new(client_in),
            stdout: Box::new(client_out),
            stderr: Box::new(client_err),
            process: None,
        }));

        let (agent_tx, _agent_rx) = unbounded_channel();
        let (_answer_tx, answer_rx) = unbounded_channel();
        let (cmd_tx, cmd_rx) = unbounded_channel();
        let (queue_tx, queue_rx, notify_rx) = shared_queue::queue();
        let cancels = RunCancels::new();
        let ends = LoopEnds {
            shared_history: Arc::new(ArcSwap::from_pointee(HistorySnapshot::default())),
            agent_tx,
            answer_rx,
            queue: Arc::new(queue_rx),
            notify_rx,
            cancels: Arc::clone(&cancels),
            mailbox: SessionMailbox::register(MakiId::generate()),
            subagent_cancels: Arc::new(CancelMap::new()),
        };

        let available = Arc::new(ArcSwapOption::empty());
        let changed = Arc::new(Notify::new());
        let bridge = AcpModelBridge::new(Arc::clone(&available), Arc::clone(&changed));

        let cfg = AcpAgentConfig::parse("fake-acp", None).unwrap();
        let acp_loop = AcpLoop::with_spawner(
            cfg,
            ends,
            cmd_rx,
            Some(bridge.clone()),
            test_permissions(false),
            AcpSessionMeta::default(),
            AcpSessionStart::New,
            PathBuf::from("/tmp"),
            Box::new(move |_| {
                io.lock()
                    .unwrap()
                    .take()
                    .ok_or_else(|| io::Error::other("already spawned"))
            }),
        );
        let loop_task = tokio::spawn(acp_loop.run());

        let server_task = tokio::spawn(async move {
            let mut reader = BufReader::new(server_in).lines();
            let mut writer = server_out;

            let init_msg = read_rpc(&mut reader).await;
            write_rpc(
                &mut writer,
                &json!({"jsonrpc": JSONRPC_VERSION, "id": init_msg["id"], "result": InitializeResponse::new(ProtocolVersion::V1).agent_capabilities(AgentCapabilities::new())}),
            )
            .await;

            let new_msg = read_rpc(&mut reader).await;
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "id": new_msg["id"],
                    "result": {
                        "sessionId": SESSION_ID,
                        "configOptions": [{
                            "id": MODEL_CONFIG_ID,
                            "name": "Model",
                            "category": "model",
                            "type": "select",
                            "currentValue": MODEL_FIRST,
                            "options": [
                                {"value": MODEL_FIRST, "name": "Gemini 4 Neon"},
                                {"value": MODEL_SECOND, "name": "Claude Opus 5.5"}
                            ]
                        }]
                    }
                }),
            )
            .await;

            let set_msg = read_rpc(&mut reader).await;
            assert_eq!(set_msg["method"], METHOD_SESSION_SET_CONFIG);
            assert_eq!(set_msg["params"]["configId"], MODEL_CONFIG_ID);
            assert_eq!(set_msg["params"]["value"], MODEL_SECOND);
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "id": set_msg["id"],
                    "result": {
                        "configOptions": [{
                            "id": MODEL_CONFIG_ID,
                            "name": "Model",
                            "category": "model",
                            "type": "select",
                            "currentValue": MODEL_SECOND,
                            "options": [
                                {"value": MODEL_FIRST, "name": "Gemini 4 Neon"},
                                {"value": MODEL_SECOND, "name": "Claude Opus 5.5"}
                            ]
                        }]
                    }
                }),
            )
            .await;
        });

        timeout(TEST_TIMEOUT, changed.notified()).await.unwrap();
        let list = available.load_full().unwrap();
        assert!(!list.loading);
        assert_eq!(
            list.specs,
            vec![
                format!("{ACP_PROVIDER_SLUG}/{MODEL_FIRST}"),
                format!("{ACP_PROVIDER_SLUG}/{MODEL_SECOND}"),
            ]
        );
        assert_eq!(
            bridge.current.load_full().as_deref().map(String::as_str),
            Some(MODEL_FIRST)
        );

        cmd_tx
            .send(AcpCommand::SetModel(MODEL_SECOND.into()))
            .unwrap();
        timeout(TEST_TIMEOUT, changed.notified()).await.unwrap();
        assert_eq!(
            bridge.current.load_full().as_deref().map(String::as_str),
            Some(MODEL_SECOND)
        );

        drop(cmd_tx);
        drop(queue_tx);
        server_task.await.unwrap();
        loop_task.await.unwrap();
    }

    #[tokio::test]
    async fn load_session_replays_history_and_lists_sessions_by_cwd() {
        const OLD_SESSION_ID: &str = "sess-old-42";
        const OTHER_SESSION_ID: &str = "sess-other-dir";
        const OLD_TITLE: &str = "Previous Review";
        const REPLAY_USER: &str = "check the project";
        const REPLAY_ASSISTANT: &str = "Looks good.";

        let (client_in, server_in) = duplex(16 * 1024);
        let (server_out, client_out) = duplex(16 * 1024);
        let (_stderr_w, client_err) = duplex(1024);

        let io = Mutex::new(Some(AcpIo {
            stdin: Box::new(client_in),
            stdout: Box::new(client_out),
            stderr: Box::new(client_err),
            process: None,
        }));

        let (agent_tx, mut agent_rx) = unbounded_channel();
        let (_answer_tx, answer_rx) = unbounded_channel();
        let (cmd_tx, cmd_rx) = unbounded_channel();
        let (queue_tx, queue_rx, notify_rx) = shared_queue::queue();
        let cancels = RunCancels::new();
        let ends = LoopEnds {
            shared_history: Arc::new(ArcSwap::from_pointee(HistorySnapshot::default())),
            agent_tx,
            answer_rx,
            queue: Arc::new(queue_rx),
            notify_rx,
            cancels: Arc::clone(&cancels),
            mailbox: SessionMailbox::register(MakiId::generate()),
            subagent_cancels: Arc::new(CancelMap::new()),
        };

        let meta = AcpSessionMeta::default();
        let cfg = AcpAgentConfig::parse("fake-acp", None).unwrap();
        let acp_loop = AcpLoop::with_spawner(
            cfg,
            ends,
            cmd_rx,
            None,
            test_permissions(false),
            meta.clone(),
            AcpSessionStart::Load(OLD_SESSION_ID.into()),
            PathBuf::from("/tmp"),
            Box::new(move |_| {
                io.lock()
                    .unwrap()
                    .take()
                    .ok_or_else(|| io::Error::other("already spawned"))
            }),
        );
        let loop_task = tokio::spawn(acp_loop.run());

        let server_task = tokio::spawn(async move {
            let mut reader = BufReader::new(server_in).lines();
            let mut writer = server_out;

            let init_msg = read_rpc(&mut reader).await;
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "id": init_msg["id"],
                    "result": {
                        "protocolVersion": 1,
                        "agentCapabilities": {
                            "loadSession": true,
                            "sessionCapabilities": { "list": {}, "resume": {} }
                        }
                    }
                }),
            )
            .await;

            let load_msg = read_rpc(&mut reader).await;
            assert_eq!(load_msg["method"], METHOD_SESSION_LOAD);
            assert_eq!(load_msg["params"]["sessionId"], OLD_SESSION_ID);

            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "method": METHOD_SESSION_UPDATE,
                    "params": {
                        "sessionId": OLD_SESSION_ID,
                        "update": {
                            "sessionUpdate": "user_message_chunk",
                            "content": {"type": "text", "text": "check "}
                        }
                    }
                }),
            )
            .await;
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "method": METHOD_SESSION_UPDATE,
                    "params": {
                        "sessionId": OLD_SESSION_ID,
                        "update": {
                            "sessionUpdate": "user_message_chunk",
                            "content": {"type": "text", "text": "the project"}
                        }
                    }
                }),
            )
            .await;
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "method": METHOD_SESSION_UPDATE,
                    "params": {
                        "sessionId": OLD_SESSION_ID,
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": REPLAY_ASSISTANT}
                        }
                    }
                }),
            )
            .await;
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "id": load_msg["id"],
                    "result": {}
                }),
            )
            .await;

            let list_msg = read_rpc(&mut reader).await;
            assert_eq!(list_msg["method"], METHOD_SESSION_LIST);
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "id": list_msg["id"],
                    "result": {
                        "sessions": [
                            {
                                "sessionId": OTHER_SESSION_ID,
                                "cwd": "/var/other",
                                "title": "Other Dir",
                                "updatedAt": "2026-12-08T10:00:00Z"
                            },
                            {
                                "sessionId": OLD_SESSION_ID,
                                "cwd": "/tmp",
                                "title": OLD_TITLE,
                                "updatedAt": "2026-12-08T09:00:00Z"
                            }
                        ]
                    }
                }),
            )
            .await;
        });

        let mut replayed_user = None;
        let mut replayed_assistant = String::new();
        let mut saw_done = false;
        while let Some(env) = timeout(TEST_TIMEOUT, agent_rx.recv()).await.unwrap() {
            assert_eq!(env.run_id, REPLAY_RUN_ID);
            match env.event {
                AgentEvent::QueueItemConsumed { text, .. } => replayed_user = Some(text),
                AgentEvent::TextDelta { text } => replayed_assistant.push_str(&text),
                AgentEvent::Done { reason, .. } => {
                    assert_eq!(reason, DoneReason::EndTurn);
                    saw_done = true;
                    break;
                }
                _ => {}
            }
        }
        assert_eq!(replayed_user.as_deref(), Some(REPLAY_USER));
        assert_eq!(replayed_assistant, REPLAY_ASSISTANT);
        assert!(saw_done);
        assert_eq!(meta.id().as_deref(), Some(OLD_SESSION_ID));

        let (reply_tx, reply_rx) = oneshot::channel();
        cmd_tx
            .send(AcpCommand::ListSessions {
                cwd: Some(PathBuf::from("/tmp")),
                reply: reply_tx,
            })
            .unwrap();
        let sessions = timeout(TEST_TIMEOUT, reply_rx)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].id, OLD_SESSION_ID);
        assert_eq!(sessions[0].title.as_deref(), Some(OLD_TITLE));
        assert!(sessions[0].updated_at > 0);

        drop(cmd_tx);
        drop(queue_tx);
        server_task.await.unwrap();
        loop_task.await.unwrap();
    }

    #[test_case(
        RawTurnUsage { input: 2, output: 4, cached_read: 9446, cached_write: 12228, thought: 0, total: 21680 },
        2, 4, 9446, 12228
        ; "claude_exclusive"
    )]
    #[test_case(
        RawTurnUsage { input: 3570, output: 5, cached_read: 9856, cached_write: 0, thought: 0, total: 13431 },
        3570, 5, 9856, 0
        ; "codex_exclusive"
    )]
    #[test_case(
        RawTurnUsage { input: 4373, output: 8, cached_read: 5364, cached_write: 0, thought: 6, total: 9751 },
        4373, 14, 5364, 0
        ; "opencode_exclusive_plus_thought"
    )]
    #[test_case(
        RawTurnUsage { input: 10204, output: 21, cached_read: 0, cached_write: 0, thought: 19, total: 10225 },
        10204, 21, 0, 0
        ; "agy_thought_included_in_output"
    )]
    #[test_case(
        RawTurnUsage { input: 19877, output: 32, cached_read: 2560, cached_write: 0, thought: 31, total: 19909 },
        17317, 32, 2560, 0
        ; "grok_inclusive_input_and_output"
    )]
    #[test_case(
        RawTurnUsage { input: 10683, output: 3, cached_read: 8640, cached_write: 0, thought: 0, total: 10686 },
        2043, 3, 8640, 0
        ; "mistral_inclusive_input"
    )]
    fn raw_turn_usage_normalizes_for_all_acp_agents(
        raw: RawTurnUsage,
        expected_input: u64,
        expected_output: u64,
        expected_cache_read: u64,
        expected_cache_write: u64,
    ) {
        let usage = raw.into_token_usage();
        assert_eq!(usage.input, expected_input);
        assert_eq!(usage.output, expected_output);
        assert_eq!(usage.cache_read, expected_cache_read);
        assert_eq!(usage.cache_creation, expected_cache_write);
    }

    #[test]
    fn parse_quota_pools_and_auth_plan_extracts_claude_and_codex_shapes() {
        const CLAUDE_PLAN: &str = "Claude Pro";
        const FIVE_HOUR: &str = "5-hour limit";
        const WEEKLY: &str = "Weekly limit";
        const CREDITS: &str = "Credits";

        let auth = json!({
            "state": "authenticated",
            "accounts": [{"label": CLAUDE_PLAN, "active": true}]
        });
        assert_eq!(parse_auth_plan(&auth).as_deref(), Some(CLAUDE_PLAN));

        let claude_pools = json!({
            "pools": [
                {
                    "poolId": "plan",
                    "label": "Plan usage",
                    "meters": [
                        {"meterId": "five_hour", "label": FIVE_HOUR, "usedPercent": 12.4, "resetsAt": "2026-12-18T00:30:00.000Z"},
                        {"meterId": "seven_day", "label": WEEKLY, "usedPercent": 45, "resetsAt": "2026-12-22T07:00:00.000Z"}
                    ]
                },
                {
                    "poolId": "extra_usage",
                    "label": "Extra usage",
                    "state": "unavailable",
                    "meters": []
                }
            ]
        });
        let limits = parse_quota_pools(&claude_pools);
        assert_eq!(limits.len(), 2);
        assert_eq!(limits[0].label, FIVE_HOUR);
        assert_eq!(limits[0].percentage, Some(12));
        assert!(limits[0].reset_at.is_some());
        assert_eq!(limits[1].label, WEEKLY);
        assert_eq!(limits[1].percentage, Some(45));

        let codex_pools = json!({
            "pools": [
                {
                    "poolId": "credits",
                    "label": CREDITS,
                    "meters": [{"meterId": "balance", "unit": "credits", "remaining": 0}]
                }
            ]
        });
        let codex_limits = parse_quota_pools(&codex_pools);
        assert_eq!(codex_limits.len(), 1);
        assert_eq!(codex_limits[0].label, CREDITS);
        assert_eq!(codex_limits[0].percentage, None);
        assert_eq!(codex_limits[0].detail.as_deref(), Some("0 credits left"));
    }

    #[tokio::test]
    async fn acp_loop_emits_turn_complete_with_cost_deltas_and_refreshes_quota() {
        const SID: &str = "s-usage";
        const PLAN_LABEL: &str = "Claude Pro";
        const PRIMARY_MODEL: &str = "claude-opus-5-5";
        const AUX_MODEL: &str = "claude-haiku-5-5";
        const WINDOW: u32 = 1_000_000;
        const TURN1_COST: f64 = 0.10;
        const TURN2_COST: f64 = 0.15;

        let (client_in, server_in) = duplex(16 * 1024);
        let (server_out, client_out) = duplex(16 * 1024);
        let (_err_w, err_r) = duplex(1024);
        let io = Arc::new(Mutex::new(Some(AcpIo {
            stdin: Box::new(client_in),
            stdout: Box::new(client_out),
            stderr: Box::new(err_r),
            process: None,
        })));

        let (agent_tx, mut agent_rx) = unbounded_channel();
        let (_answer_tx, answer_rx) = unbounded_channel();
        let (queue_tx, queue_rx, notify_rx) = shared_queue::queue();
        let (cmd_tx, cmd_rx) = unbounded_channel();
        let available = Arc::new(ArcSwapOption::empty());
        let changed = Arc::new(Notify::new());
        let bridge = AcpModelBridge::new(Arc::clone(&available), Arc::clone(&changed));
        let meta = AcpSessionMeta::default();
        let cancels = RunCancels::new();
        let ends = LoopEnds {
            shared_history: Arc::new(ArcSwap::from_pointee(HistorySnapshot::default())),
            agent_tx,
            answer_rx,
            queue: Arc::new(queue_rx),
            notify_rx,
            cancels: Arc::clone(&cancels),
            mailbox: SessionMailbox::register(MakiId::generate()),
            subagent_cancels: Arc::new(CancelMap::new()),
        };

        let cfg = AcpAgentConfig::parse("fake-acp", None).unwrap();
        let acp_loop = AcpLoop::with_spawner(
            cfg,
            ends,
            cmd_rx,
            Some(bridge.clone()),
            test_permissions(false),
            meta.clone(),
            AcpSessionStart::New,
            PathBuf::from("/tmp"),
            Box::new(move |_| {
                io.lock()
                    .unwrap()
                    .take()
                    .ok_or_else(|| io::Error::other("already spawned"))
            }),
        );
        let loop_task = tokio::spawn(acp_loop.run());

        let server_task = tokio::spawn(async move {
            let mut reader = BufReader::new(server_in).lines();
            let mut writer = server_out;

            let init_msg = read_rpc(&mut reader).await;
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "id": init_msg["id"],
                    "result": {
                        "protocolVersion": 1,
                        "agentCapabilities": { "quota": {} }
                    }
                }),
            )
            .await;
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "method": METHOD_AUTH_STATUS_UPDATE,
                    "params": {
                        "state": "authenticated",
                        "accounts": [{ "label": PLAN_LABEL, "active": true }]
                    }
                }),
            )
            .await;

            let new_msg = read_rpc(&mut reader).await;
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "id": new_msg["id"],
                    "result": { "sessionId": SID }
                }),
            )
            .await;

            // Turn 1: multi-model breakdown + cumulative cost 0.10
            let prompt1 = read_rpc(&mut reader).await;
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "method": METHOD_SESSION_UPDATE,
                    "params": {
                        "sessionId": SID,
                        "update": {
                            "sessionUpdate": "usage_update",
                            "used": 21680,
                            "size": WINDOW,
                            "cost": { "amount": TURN1_COST, "currency": "USD" },
                            "_meta": { "_claude/model": PRIMARY_MODEL }
                        }
                    }
                }),
            )
            .await;
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "id": prompt1["id"],
                    "result": {
                        "stopReason": "end_turn",
                        "usage": {
                            "inputTokens": 2,
                            "outputTokens": 4,
                            "cachedReadTokens": 9446,
                            "cachedWriteTokens": 12228,
                            "totalTokens": 21680
                        },
                        "_meta": {
                            "quota": {
                                "model_usage": [
                                    {
                                        "model": AUX_MODEL,
                                        "token_count": {
                                            "totalTokens": 1224,
                                            "inputTokens": 1210,
                                            "outputTokens": 14
                                        }
                                    },
                                    {
                                        "model": PRIMARY_MODEL,
                                        "token_count": {
                                            "totalTokens": 21680,
                                            "inputTokens": 2,
                                            "cachedInputTokens": 9446,
                                            "cachedWriteTokens": 12228,
                                            "outputTokens": 4
                                        }
                                    }
                                ]
                            }
                        }
                    }
                }),
            )
            .await;

            // Turn 2: cumulative cost rises to 0.15 -> delta must be 0.05
            let prompt2 = read_rpc(&mut reader).await;
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "method": METHOD_SESSION_UPDATE,
                    "params": {
                        "sessionId": SID,
                        "update": {
                            "sessionUpdate": "usage_update",
                            "used": 25000,
                            "size": WINDOW,
                            "cost": { "amount": TURN2_COST, "currency": "USD" },
                            "_meta": { "_claude/model": PRIMARY_MODEL }
                        }
                    }
                }),
            )
            .await;
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "id": prompt2["id"],
                    "result": {
                        "stopReason": "end_turn",
                        "usage": {
                            "inputTokens": 100,
                            "outputTokens": 20,
                            "cachedReadTokens": 24880,
                            "totalTokens": 25000
                        }
                    }
                }),
            )
            .await;

            // RefreshQuota RPC
            let quota_msg = read_rpc(&mut reader).await;
            assert_eq!(quota_msg["method"], METHOD_QUOTA_STATUS);
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "id": quota_msg["id"],
                    "result": {
                        "pools": [{
                            "poolId": "plan",
                            "meters": [{ "meterId": "five_hour", "label": "5-hour limit", "usedPercent": 17 }]
                        }]
                    }
                }),
            )
            .await;
        });

        queue_tx.push(QueueItem::Message(QueuedInput {
            text: "turn 1".into(),
            input: make_input("turn 1"),
            run_id: 1,
            displayed: true,
        }));

        let mut turn1_events = Vec::new();
        while let Some(env) = timeout(TEST_TIMEOUT, agent_rx.recv()).await.unwrap() {
            match env.event {
                AgentEvent::TurnComplete(tc) => turn1_events.push(*tc),
                AgentEvent::Done { .. } => break,
                _ => {}
            }
        }
        assert_eq!(turn1_events.len(), 2);
        assert_eq!(turn1_events[0].model, AUX_MODEL);
        assert_eq!(turn1_events[1].model, PRIMARY_MODEL);
        assert_eq!(turn1_events[1].context_window, WINDOW);
        assert_eq!(turn1_events[1].context_size, Some(21680));
        let turn1_cost_sum: f64 = turn1_events.iter().filter_map(|e| e.cost).sum();
        assert!((turn1_cost_sum - TURN1_COST).abs() < 1e-6);

        queue_tx.push(QueueItem::Message(QueuedInput {
            text: "turn 2".into(),
            input: make_input("turn 2"),
            run_id: 2,
            displayed: true,
        }));

        let mut turn2_events = Vec::new();
        while let Some(env) = timeout(TEST_TIMEOUT, agent_rx.recv()).await.unwrap() {
            match env.event {
                AgentEvent::TurnComplete(tc) => turn2_events.push(*tc),
                AgentEvent::Done { .. } => break,
                _ => {}
            }
        }
        assert_eq!(turn2_events.len(), 1);
        assert!((turn2_events[0].cost.unwrap() - (TURN2_COST - TURN1_COST)).abs() < 1e-6);
        assert_eq!(bridge.context_window.load(Ordering::Relaxed), WINDOW);

        let (reply_tx, reply_rx) = oneshot::channel();
        cmd_tx
            .send(AcpCommand::RefreshQuota { reply: reply_tx })
            .unwrap();
        let quota = timeout(TEST_TIMEOUT, reply_rx)
            .await
            .unwrap()
            .unwrap()
            .expect("expected quota");
        assert_eq!(quota.plan.as_deref(), Some(PLAN_LABEL));
        assert_eq!(quota.limits.len(), 1);
        assert_eq!(quota.limits[0].percentage, Some(17));

        drop(cmd_tx);
        drop(queue_tx);
        server_task.await.unwrap();
        loop_task.await.unwrap();
    }

    #[tokio::test]
    async fn acp_loop_extracts_grok_meta_usage_and_context_window() {
        const SID: &str = "s-grok";
        const MODEL: &str = "grok-4.7";
        const WINDOW: u32 = 256_000;

        let (client_in, server_in) = duplex(16 * 1024);
        let (server_out, client_out) = duplex(16 * 1024);
        let (_err_w, err_r) = duplex(1024);
        let io = Arc::new(Mutex::new(Some(AcpIo {
            stdin: Box::new(client_in),
            stdout: Box::new(client_out),
            stderr: Box::new(err_r),
            process: None,
        })));

        let (agent_tx, mut agent_rx) = unbounded_channel();
        let (_answer_tx, answer_rx) = unbounded_channel();
        let (queue_tx, queue_rx, notify_rx) = shared_queue::queue();
        let (cmd_tx, cmd_rx) = unbounded_channel();
        let cancels = RunCancels::new();
        let ends = LoopEnds {
            shared_history: Arc::new(ArcSwap::from_pointee(HistorySnapshot::default())),
            agent_tx,
            answer_rx,
            queue: Arc::new(queue_rx),
            notify_rx,
            cancels: Arc::clone(&cancels),
            mailbox: SessionMailbox::register(MakiId::generate()),
            subagent_cancels: Arc::new(CancelMap::new()),
        };

        let cfg = AcpAgentConfig::parse("grok", None).unwrap();
        let acp_loop = AcpLoop::with_spawner(
            cfg,
            ends,
            cmd_rx,
            None,
            test_permissions(false),
            AcpSessionMeta::default(),
            AcpSessionStart::New,
            PathBuf::from("/tmp"),
            Box::new(move |_| {
                io.lock()
                    .unwrap()
                    .take()
                    .ok_or_else(|| io::Error::other("already spawned"))
            }),
        );
        let loop_task = tokio::spawn(acp_loop.run());

        let server_task = tokio::spawn(async move {
            let mut reader = BufReader::new(server_in).lines();
            let mut writer = server_out;

            let init_msg = read_rpc(&mut reader).await;
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "id": init_msg["id"],
                    "result": {
                        "protocolVersion": 1,
                        "agentCapabilities": {},
                        "_meta": {
                            "modelState": {
                                "currentModelId": MODEL,
                                "availableModels": [
                                    { "modelId": MODEL, "_meta": { "totalContextTokens": WINDOW } }
                                ]
                            }
                        }
                    }
                }),
            )
            .await;

            let new_msg = read_rpc(&mut reader).await;
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "id": new_msg["id"],
                    "result": { "sessionId": SID }
                }),
            )
            .await;

            let prompt_msg = read_rpc(&mut reader).await;
            write_rpc(
                &mut writer,
                &json!({
                    "jsonrpc": JSONRPC_VERSION,
                    "id": prompt_msg["id"],
                    "result": {
                        "stopReason": "end_turn",
                        "_meta": {
                            "modelId": MODEL,
                            "usage": {
                                "inputTokens": 19877,
                                "outputTokens": 32,
                                "totalTokens": 19909,
                                "cachedReadTokens": 2560,
                                "reasoningTokens": 31,
                                "modelUsage": {
                                    "grok-4.7": {
                                        "inputTokens": 19877,
                                        "outputTokens": 32,
                                        "totalTokens": 19909,
                                        "cachedReadTokens": 2560,
                                        "reasoningTokens": 31
                                    }
                                }
                            }
                        }
                    }
                }),
            )
            .await;
        });

        queue_tx.push(QueueItem::Message(QueuedInput {
            text: "hi".into(),
            input: make_input("hi"),
            run_id: 1,
            displayed: true,
        }));

        let mut tc = None;
        while let Some(env) = timeout(TEST_TIMEOUT, agent_rx.recv()).await.unwrap() {
            match env.event {
                AgentEvent::TurnComplete(event) => tc = Some(*event),
                AgentEvent::Done { .. } => break,
                _ => {}
            }
        }
        let tc = tc.expect("expected TurnComplete for Grok");
        assert_eq!(tc.model, MODEL);
        assert_eq!(tc.context_window, WINDOW);
        assert_eq!(tc.context_size, Some(19909));
        assert_eq!(tc.usage.input, 17317);
        assert_eq!(tc.usage.cache_read, 2560);
        assert_eq!(tc.usage.output, 32);

        drop(cmd_tx);
        drop(queue_tx);
        server_task.await.unwrap();
        loop_task.await.unwrap();
    }

    #[test]
    fn find_muse_session_log_locates_nested_date_path() {
        const SID: &str = "01a287a0-78bb-7ca3-943a-12720d78137b";
        let tmp = tempfile::tempdir().unwrap();
        let nested = tmp.path().join("2026/12/18").join(SID);
        fs::create_dir_all(&nested).unwrap();
        let log_path = nested.join(MUSE_SESSION_FILE);
        fs::write(&log_path, "").unwrap();

        assert_eq!(find_muse_session_log(tmp.path(), SID), Some(log_path));
        assert_eq!(find_muse_session_log(tmp.path(), "missing-sid"), None);
    }

    #[test]
    fn read_muse_session_usage_aggregates_new_model_completed_events_and_advances_cursor() {
        const MODEL: &str = "muse-spark-1.3";
        let tmp = tempfile::tempdir().unwrap();
        let log_path = tmp.path().join(MUSE_SESSION_FILE);
        let turn1 = [
            json!({
                "sequence": 42,
                "payload": { "event": { "kind": "goal_usage_attribution" } }
            }),
            json!({
                "sequence": 43,
                "payload": {
                    "event": {
                        "kind": MUSE_EVENT_MODEL_COMPLETED,
                        "model": MODEL,
                        "usage": {
                            "input_tokens": 35727,
                            "output_tokens": 147,
                            "cache_read_tokens": 0,
                            "cache_write_tokens": 0,
                            "reasoning_tokens": 23
                        }
                    }
                }
            }),
            json!({
                "sequence": 75,
                "payload": {
                    "event": {
                        "kind": MUSE_EVENT_MODEL_COMPLETED,
                        "model": MODEL,
                        "usage": {
                            "input_tokens": 36551,
                            "output_tokens": 134,
                            "cache_read_tokens": 35697,
                            "cache_write_tokens": 0,
                            "reasoning_tokens": 7
                        }
                    }
                }
            }),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
        fs::write(&log_path, format!("{turn1}\n")).unwrap();

        let mut cursor = 0;
        let first = read_muse_session_usage(&log_path, &mut cursor);
        assert_eq!(cursor, 75);
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].0, MODEL);
        assert_eq!(first[0].1.input, 35727 + 854);
        assert_eq!(first[0].1.cache_read, 35697);
        assert_eq!(first[0].1.output, 147 + 134);

        // Second read with no new events returns empty (no double-counting).
        assert!(read_muse_session_usage(&log_path, &mut cursor).is_empty());

        // Turn 2 appends seq 120: only new tokens are returned.
        let turn2_line = json!({
            "sequence": 120,
            "payload": {
                "event": {
                    "kind": MUSE_EVENT_MODEL_COMPLETED,
                    "model": MODEL,
                    "usage": {
                        "input_tokens": 40000,
                        "output_tokens": 200,
                        "cache_read_tokens": 39000,
                        "cache_write_tokens": 0
                    }
                }
            }
        });
        fs::write(&log_path, format!("{turn1}\n{turn2_line}\n")).unwrap();

        let second = read_muse_session_usage(&log_path, &mut cursor);
        assert_eq!(cursor, 120);
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].1.input, 1000);
        assert_eq!(second[0].1.cache_read, 39000);
        assert_eq!(second[0].1.output, 200);
    }
}
