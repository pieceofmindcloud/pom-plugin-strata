//! The Strata engine on this node: one model at a time, loaded when the POM
//! deploys it here and stopped when the POM takes it away.
//!
//! One manager thread owns every child process (the pack tool, then Strata's
//! server, which runs the engine). `query` never waits on it: commands go
//! through a channel and the state is read from a shared snapshot. Children
//! are started from that long-lived thread in their own process group, with
//! the parent-death signal set on Linux, so killing the plugin host takes the
//! engine down with it and never strands GPU memory.

use crate::gguf;
use crate::runtime;
use crate::tuning;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const PLUGIN_DIR: &str = "strata";
const POLL: Duration = Duration::from_secs(2);
/// How long Strata may take to stop before it is killed.
const STOP_GRACE: Duration = Duration::from_secs(45);
/// The context Strata's setup writes when nothing else is asked.
const DEFAULT_CONTEXT: u32 = 32768;
/// Below this the KV is small enough for the engine's default type.
const KV_TYPE_FROM: u32 = 8192;
/// From this context on, the KV lives in RAM and only a window stays in VRAM
/// (Strata's setup does the same).
const KV_STREAM_FROM: u32 = 65536;
const KV_RESIDENT: &str = "32768";

/// What the POM asks for when it deploys a model on this node.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadRequest {
    pub model_path: PathBuf,
    /// The name the network knows the model by.
    pub model_label: String,
    pub context: u32,
    /// GPU indices as this node numbers them; empty = Strata's default (0).
    pub gpus: Vec<u32>,
    /// The node's AMD cards as HIP numbers them (`gpu_devices`): the HIP
    /// runtime runs on them when the node has no NVIDIA card.
    pub amd_gpus: Vec<u32>,
    /// Concurrent requests (Strata's `parallel` batch slots).
    pub sessions: u32,
    /// `int8`, `q4_0` or `k8v4`: the deployment's `kv_cache` setting.
    pub kv: String,
    /// Host RAM in MiB for parked conversations (`--conversation-cache-mib`; 0 = off), and how many it parks
    /// (`--conversation-cache-slots`; `None` = the engine's 4): the deployment's `conversation_cache_*` settings.
    pub conversation_cache_mib: u64,
    pub conversation_cache_slots: Option<u32>,
    /// Engine settings the deployment chose (`crate::settings`).
    pub settings: serde_json::Map<String, Value>,
    /// A POM slice runs as one stage of a split across machines: the link
    /// the POM gives (`{}` for the first stage, which makes its own secret).
    pub link: Option<Link>,
    /// Where the bridge keeps the conversation sessions (`POM_STRATA_SESSIONS`):
    /// the node's KV snapshot folder, so the KV cache clear empties them.
    pub session_dir: Option<PathBuf>,
    /// The vision projector (mmproj) the deployment chose: the engine reads images with it. `None` = text only.
    pub mmproj_path: Option<PathBuf>,
    /// The drafter the deployment chose (`draft_architectures`). None leaves it out.
    pub mtp_draft_path: Option<PathBuf>,
    /// The machine's part in the POM's prefill/decode split (`prefill` or `decode`; `None` = both). The bridge keeps
    /// the sessions on for it: the split hands a prompt's state from one machine to the other as a session.
    pub role: Option<String>,
    /// The split's threshold (the deployment's `prefill_min_tokens`): the bridge of a prefill machine reads a turn
    /// only when the part the decode machine lacks has this many tokens. `None` = the bridge's default.
    pub prefill_min_tokens: Option<u32>,
    /// A range of the whole model this machine serves as one stage
    /// (`{start_layer, end_layer}`, inclusive): Strata cuts it from the whole
    /// model and its whole-model pack at run time (`--stage-layers`), with no
    /// slice file. `None` = the whole model, or a slice file as it is.
    pub range: Option<(u64, u64)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Link {
    /// The earlier stage's secret, which a later stage presents to it.
    pub token: Option<String>,
    /// For a later stage: the loopback port where this node relays the link
    /// to the earlier stage's machine.
    pub prev_port: Option<u16>,
    /// For a later stage: how many frames the POM's relay keeps in flight at
    /// once (the deployment's `prefill_max_inflight_chunks`), so the engine
    /// asks for as many prompt pieces ahead.
    pub max_inflight: Option<u32>,
}

impl Link {
    fn from_json(value: &Value) -> Result<Option<Self>, String> {
        if value.is_null() {
            return Ok(None);
        }
        let token = match &value["token"] {
            Value::Null => None,
            token => Some(
                token
                    .as_str()
                    .filter(|token| {
                        (16..=256).contains(&token.len())
                            && token.bytes().all(|b| b.is_ascii_graphic())
                    })
                    .ok_or("link.token is malformed")?
                    .to_owned(),
            ),
        };
        let prev_port = match &value["prev_port"] {
            Value::Null => None,
            port => Some(
                port.as_u64()
                    .and_then(|port| u16::try_from(port).ok())
                    .filter(|port| *port > 0)
                    .ok_or("link.prev_port is not a port")?,
            ),
        };
        let max_inflight = match &value["max_inflight"] {
            Value::Null => None,
            count => Some(
                count
                    .as_u64()
                    .and_then(|count| u32::try_from(count).ok())
                    .filter(|count| *count > 0)
                    .ok_or("link.max_inflight is not a positive count")?,
            ),
        };
        Ok(Some(Self {
            token,
            prev_port,
            max_inflight,
        }))
    }
}

impl LoadRequest {
    /// The backend this load runs on: CUDA on the node's NVIDIA cards, HIP on
    /// its AMD ones when it has no NVIDIA card (a process runs one backend).
    pub fn backend(&self) -> runtime::Backend {
        if self.gpus.is_empty() && !self.amd_gpus.is_empty() {
            runtime::Backend::Hip
        } else {
            runtime::Backend::Main
        }
    }

    /// The cards of this load, numbered as its backend's runtime numbers them.
    pub fn backend_gpus(&self) -> &[u32] {
        match self.backend() {
            runtime::Backend::Main => &self.gpus,
            runtime::Backend::Hip => &self.amd_gpus,
        }
    }

    pub fn from_json(value: &Value) -> Result<Self, String> {
        let model_path = value["model_path"]
            .as_str()
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
            .ok_or("model_path is missing")?;
        if !model_path.is_absolute() {
            return Err("model_path must be absolute".into());
        }
        let model_label = value["model_label"]
            .as_str()
            .filter(|label| !label.trim().is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| {
                model_path
                    .file_stem()
                    .map(|stem| stem.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "strata".into())
            });
        let context = value["n_ctx"]
            .as_u64()
            .filter(|context| *context >= 2048)
            .map(|context| context.min(1 << 20) as u32)
            .unwrap_or(DEFAULT_CONTEXT);
        let gpus = value["gpus"]
            .as_array()
            .map(|list| {
                list.iter()
                    .filter_map(Value::as_u64)
                    .filter(|gpu| *gpu < 64)
                    .map(|gpu| gpu as u32)
                    .collect()
            })
            .unwrap_or_default();
        let amd_gpus = value["gpu_devices"]
            .as_array()
            .map(|list| {
                list.iter()
                    .filter(|device| device["vendor"] == "amd")
                    .filter_map(|device| device["ordinal"].as_u64())
                    .filter(|ordinal| *ordinal < 64)
                    .map(|ordinal| ordinal as u32)
                    .collect()
            })
            .unwrap_or_default();
        let sessions = value["max_sessions"]
            .as_u64()
            .map(|sessions| sessions.clamp(1, 8) as u32)
            .unwrap_or(1);
        // The deployment's `kv_cache` setting, the same on every machine of it: a session saved with one format does not
        // restore with another (Strata's config fingerprint), so the node's own `kv` (its llama.cpp cache type, which
        // the POM sends and which can differ between machines) is not used. It is the plugin's, not Strata's: taken
        // out of the settings Strata's rules apply.
        let mut settings = crate::settings::select(&value["settings"]);
        let kv = match settings.remove("kv_cache").as_ref().and_then(Value::as_str) {
            Some("q4_0") => "q4_0",
            Some("k8v4") => "k8v4",
            _ => "int8",
        }
        .to_owned();
        // Conversation parking is an engine option, not one of Strata's editable keys: also the plugin's.
        let conversation_cache_mib = settings
            .remove("conversation_cache_mib")
            .as_ref()
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let conversation_cache_slots = settings
            .remove("conversation_cache_slots")
            .as_ref()
            .and_then(Value::as_u64)
            .filter(|slots| *slots > 0)
            .map(|slots| slots.min(64) as u32);
        let role = match value["role"].as_str() {
            None | Some("both") => None,
            Some(role @ ("prefill" | "shared")) => Some(role.to_owned()),
            Some(other) => return Err(format!("unknown inference role {other}")),
        };
        let prefill_min_tokens = value["prefill_min_tokens"]
            .as_u64()
            .map(|tokens| tokens.min(u64::from(u32::MAX)) as u32);
        let range = match &value["range"] {
            Value::Null => None,
            range => {
                let start = range["start_layer"].as_u64();
                let end = range["end_layer"].as_u64();
                match (start, end) {
                    (Some(start), Some(end)) if start <= end => Some((start, end)),
                    _ => return Err("range needs start_layer <= end_layer".into()),
                }
            }
        };
        Ok(Self {
            range,
            role,
            prefill_min_tokens,
            model_path,
            model_label,
            context,
            gpus,
            amd_gpus,
            sessions,
            kv,
            conversation_cache_mib,
            conversation_cache_slots,
            settings,
            link: Link::from_json(&value["link"])?,
            session_dir: match value["session_dir"].as_str().filter(|dir| !dir.is_empty()) {
                Some(dir) => {
                    let dir = PathBuf::from(dir);
                    if !dir.is_absolute() {
                        return Err("session_dir must be absolute".into());
                    }
                    Some(dir)
                }
                None => None,
            },
            mmproj_path: match value["mmproj_path"]
                .as_str()
                .filter(|path| !path.is_empty())
            {
                Some(path) => {
                    let path = PathBuf::from(path);
                    if !path.is_absolute() {
                        return Err("mmproj_path must be absolute".into());
                    }
                    if !path.is_file() {
                        return Err(format!(
                            "the vision projector {} is not on this machine",
                            path.display()
                        ));
                    }
                    Some(path)
                }
                None => None,
            },
            mtp_draft_path: match value["mtp_draft_path"]
                .as_str()
                .filter(|path| !path.is_empty())
            {
                Some(path) => {
                    let path = PathBuf::from(path);
                    if !path.is_absolute() {
                        return Err("mtp_draft_path must be absolute".into());
                    }
                    if !path.is_file() {
                        return Err(format!(
                            "the drafter {} is not on this machine",
                            path.display()
                        ));
                    }
                    Some(path)
                }
                None => None,
            },
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// No model.
    Idle,
    /// The runtime is being downloaded.
    Installing,
    /// The pack tool is preparing the model for Strata.
    Preparing,
    /// Strata is reading the weights.
    Loading,
    Ready,
    Stopping,
    Error,
}

impl Phase {
    pub fn as_str(self) -> &'static str {
        match self {
            Phase::Idle => "idle",
            Phase::Installing => "installing",
            Phase::Preparing => "preparing",
            Phase::Loading => "loading",
            Phase::Ready => "ready",
            Phase::Stopping => "stopping",
            Phase::Error => "error",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Snapshot {
    pub phase: Phase,
    pub detail: Option<String>,
    pub runtime: Option<PathBuf>,
    /// The HIP runtime (AMD cards), when there is one.
    pub runtime_hip: Option<PathBuf>,
    pub runtime_version: Option<String>,
    pub runtime_error: Option<String>,
    pub request: Option<LoadRequest>,
    /// The context Strata reports once loaded.
    pub context: Option<u32>,
    pub port: Option<u16>,
    /// A stage server's loopback port (an earlier stage of a split model).
    pub link_port: Option<u16>,
    /// The secret of this machine's earlier stage, from the load on.
    pub link_token: Option<String>,
    pub api_key: String,
    pub busy: bool,
    /// Requests the bridge is serving now (generations and session steps, queued or running).
    pub in_flight: u32,
    pub since: Instant,
    pub log: PathBuf,
    /// What the loaded model can be calibrated as (a whole Flash-Next model): its tuning key and target.
    pub tunable: Option<(String, tuning::Target)>,
    /// The tuning entry the load applied, if any.
    pub tuned: Option<String>,
    /// A calibration is running (the engine is stopped meanwhile and loaded again after).
    pub tuning: Option<(String, tuning::Target)>,
    /// How the last calibration ended (the result file's content).
    pub tune_last: Option<Value>,
}

impl Snapshot {
    /// For the POM (`engine.status`) and the plugin screen: never the key.
    pub fn status_json(&self) -> Value {
        json!({
            "state": self.phase.as_str(),
            "detail": self.detail,
            "model": self.request.as_ref().map(|request| request.model_label.clone()),
            "model_path": self.request.as_ref().map(|request| request.model_path.display().to_string()),
            "gpus": self.request.as_ref().map(|request| request.gpus.clone()),
            "n_ctx": self.context.or(self.request.as_ref().map(|request| request.context)),
            "busy": self.busy,
            "in_flight": self.in_flight,
            // An earlier stage of a split model runs the engine alone: no
            // server, so no Strata app to open; the last stage has it.
            "earlier_stage": self.port.is_none() && self.link_port.is_some(),
            "runtime": {
                "ready": self.runtime.is_some(),
                "version": self.runtime_version,
                "error": self.runtime_error,
            },
            "seconds_in_state": self.since.elapsed().as_secs(),
        })
    }

    /// How the POM node reaches the generation route, while the model is ready.
    pub fn upstream_json(&self) -> Value {
        match (self.phase, self.port) {
            (Phase::Ready, Some(port)) => {
                json!({"status": "ready", "port": port, "token": self.api_key})
            }
            (_, None) if self.link_port.is_some() => json!({
                "status": "error",
                "error": "this machine runs an earlier stage of the model; the last stage serves the requests",
            }),
            (Phase::Error, _) => json!({"status": "error", "error": self.detail}),
            _ => json!({"status": "starting"}),
        }
    }

    /// Where the POM node relays the stage link of a split model to, while
    /// this machine's earlier stage is ready (`engine.link`).
    /// The secret goes with every answer once a load gave this machine an
    /// earlier stage: the POM hands it only to the next stage's machine.
    pub fn link_json(&self) -> Value {
        let mut answer = match (self.phase, self.link_port) {
            (Phase::Ready, Some(port)) => json!({"status": "ready", "port": port}),
            (Phase::Error, _) => json!({"status": "error", "error": self.detail}),
            _ => json!({"status": "starting"}),
        };
        if let Some(token) = &self.link_token {
            answer["token"] = json!(token);
        }
        answer
    }

    /// The service the POM draws next to this machine.
    pub fn service(&self) -> Value {
        let (status, detail) = match (self.phase, &self.runtime) {
            (Phase::Installing, _) => ("installing", self.detail.clone()),
            (_, None) => (
                if self.runtime_error.is_some() {
                    "error"
                } else {
                    "waiting"
                },
                self.runtime_error
                    .clone()
                    .or(Some("the Strata runtime is not installed".into())),
            ),
            (Phase::Error, _) => ("error", self.detail.clone()),
            (Phase::Preparing | Phase::Loading, _) => (
                "starting",
                self.request
                    .as_ref()
                    .map(|request| request.model_label.clone()),
            ),
            (Phase::Ready, _) => (
                "ready",
                self.request
                    .as_ref()
                    .map(|request| request.model_label.clone()),
            ),
            _ => ("ready", Some("no model loaded".into())),
        };
        json!({
            "id": "strata",
            "kind": "inference",
            "name": "Strata",
            // The POM's Logs screen gives Strata a tab, read through `rpc.logs`.
            "logs": true,
            "status": status,
            "version": self.runtime_version,
            "detail": detail.map(|text| text.chars().take(190).collect::<String>()),
            "architectures": gguf::ARCHITECTURES,
            // A POM slice of a model runs as one stage of a split across machines.
            "stages": true,
            // Only Flash-Next runs in slices: the POM offers Qwen3.6 as the whole model only (stage_architectures).
            "stage_architectures": gguf::STAGE_ARCHITECTURES,
            // The architectures whose stage it can also cut from the whole model (`range` in `engine.load`): the
            // machine keeps the whole file, no slice is written - Flash-Next with Strata's --stage-layers, DeepSeek-V4.1
            // with a pack of the range's layers read in place (range_pack_dir).
            // Qwen3.6 (strata-q36) cuts its stage from the whole file too (--stage-layers), one session, no drafts.
            "stage_ranges": [gguf::STRATA_ARCHITECTURE, gguf::DEEPSEEK41_ARCHITECTURE, gguf::QWEN36_ARCHITECTURE],
            // Where the POM offers a drafter file to choose: the other families' drafts are the engine's own.
            "draft_architectures": [gguf::DEEPSEEK41_ARCHITECTURE],
            // The POM settings that apply to those stages (the nodes carry the hidden state between them), and the
            // prefill/decode role of a machine that runs the whole model.
            "pom_settings": [
                "prefill_max_inflight_chunks",
                "hidden_state_dtype",
                "inference_role",
                "prefill_min_tokens"
            ],
            // Images are read through the deployment's vision projector (`mmproj_path`), when one is chosen.
            "vision": true,
            "settings": crate::settings::schema(),
        })
    }
}

enum Command_ {
    Load(Box<LoadRequest>),
    Unload,
    Stop,
    Tune,
    TuneStop,
}

pub struct Engine {
    shared: Arc<Mutex<Snapshot>>,
    commands: Sender<Command_>,
    thread: Option<JoinHandle<()>>,
}

pub fn plugin_directory() -> Result<PathBuf, String> {
    let parent = std::env::var_os("POM_PLUGIN_DB")
        .map(PathBuf::from)
        .and_then(|database| database.parent().map(Path::to_path_buf))
        .filter(|parent| !parent.as_os_str().is_empty());
    let parent = match parent {
        Some(parent) => parent,
        None => std::env::current_dir().map_err(|error| error.to_string())?,
    };
    Ok(parent.join(PLUGIN_DIR))
}

fn random_key() -> String {
    let mut bytes = [0u8; 24];
    getrandom::getrandom(&mut bytes).expect("system randomness");
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

impl Engine {
    pub fn start(base: PathBuf) -> Self {
        Self::start_in(base.clone(), base)
    }

    /// An audit engine (GPU work metering, `engine.audit.*`): a stage of a
    /// model loaded for a re-execution, in its own folder `base`, with the
    /// runtime and packs of the main engine's folder `store`.
    pub fn start_audit(base: PathBuf, store: PathBuf) -> Self {
        Self::start_in(base, store)
    }

    fn start_in(base: PathBuf, store: PathBuf) -> Self {
        let _ = std::fs::create_dir_all(base.join("run"));
        let shared = Arc::new(Mutex::new(Snapshot {
            phase: Phase::Idle,
            detail: None,
            runtime: None,
            runtime_hip: None,
            runtime_version: None,
            runtime_error: None,
            request: None,
            context: None,
            port: None,
            link_port: None,
            link_token: None,
            api_key: random_key(),
            busy: false,
            in_flight: 0,
            since: Instant::now(),
            log: base.join("run/strata-server.log"),
            tunable: None,
            tuned: None,
            tuning: None,
            tune_last: None,
        }));
        let (commands, receiver) = channel();
        let thread_shared = Arc::clone(&shared);
        let thread = thread::Builder::new()
            .name("pom-plugin-strata-engine".into())
            .spawn(move || Manager::new(base, store, thread_shared, receiver).run())
            .expect("start the engine manager");
        Self {
            shared,
            commands,
            thread: Some(thread),
        }
    }

    pub fn snapshot(&self) -> Snapshot {
        self.shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub fn load(&self, request: LoadRequest) -> Result<(), String> {
        gguf::inspect(&request.model_path)?;
        self.commands
            .send(Command_::Load(Box::new(request)))
            .map_err(|_| "the engine manager stopped".to_owned())
    }

    pub fn unload(&self) {
        let _ = self.commands.send(Command_::Unload);
    }

    /// Calibrates the loaded model on this machine (the Tuning tab): the engine stops, Strata's calibration runs
    /// with the same command line, its result is saved and the model is loaded again with it.
    pub fn tune(&self) -> Result<(), String> {
        let snapshot = self.snapshot();
        if snapshot.tuning.is_some() {
            return Err("a calibration is already running".into());
        }
        if snapshot.phase != Phase::Ready || snapshot.tunable.is_none() {
            return Err(
                "calibrate needs a whole Qwen3.8-Flash-Next model served by Strata on this machine"
                    .into(),
            );
        }
        self.commands
            .send(Command_::Tune)
            .map_err(|_| "the engine manager stopped".to_owned())
    }

    pub fn tune_stop(&self) {
        let _ = self.commands.send(Command_::TuneStop);
    }

    pub fn log_tail(&self, lines: usize) -> Vec<String> {
        let path = self.snapshot().log;
        let Ok(text) = std::fs::read(&path) else {
            return Vec::new();
        };
        let start = text.len().saturating_sub(256 * 1024);
        String::from_utf8_lossy(&text[start..])
            .lines()
            .rev()
            .take(lines)
            .map(str::to_owned)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect()
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.commands.send(Command_::Stop);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// A child process in its own group.
pub(crate) struct Group {
    child: Child,
}

impl Group {
    pub(crate) fn spawn(command: &mut Command) -> std::io::Result<Self> {
        #[cfg(unix)]
        unsafe {
            use std::os::unix::process::CommandExt;
            command.pre_exec(|| {
                libc::setsid();
                #[cfg(target_os = "linux")]
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                Ok(())
            });
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // its own process group and no console window of its own
            const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            command.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
        }
        // The plugin host talks to the POM over its own stdin/stdout: a child
        // must never inherit them.
        command.stdin(Stdio::null());
        Ok(Self {
            child: command.spawn()?,
        })
    }

    /// Windows has no process group to signal: ends the child's whole tree
    /// (the bridge, Strata's server and the engine it started).
    #[cfg(windows)]
    fn kill_tree(&self) {
        use std::os::windows::process::CommandExt;
        let _ = Command::new("taskkill")
            .args(["/T", "/F", "/PID", &self.child.id().to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(0x0800_0000)
            .status();
    }

    /// Copies the child's output, line by line, to the Strata log file and to
    /// this process's stderr. The POM reads the plugin host's stderr into the
    /// node's log, which is what reaches the network's admins as the process
    /// log - the same path llama.cpp's lines take.
    fn forward_output(&mut self, log: &Path) {
        for stream in self.take_output() {
            let log = log.to_path_buf();
            let _ = thread::Builder::new()
                .name("pom-plugin-strata-output".into())
                .spawn(move || copy_lines(stream, &log));
        }
    }

    /// The child's stdout and stderr, once.
    pub(crate) fn take_output(&mut self) -> Vec<Box<dyn std::io::Read + Send>> {
        [
            self.child
                .stdout
                .take()
                .map(|out| Box::new(out) as Box<dyn std::io::Read + Send>),
            self.child
                .stderr
                .take()
                .map(|err| Box::new(err) as Box<dyn std::io::Read + Send>),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    pub(crate) fn exited(&mut self) -> Option<std::process::ExitStatus> {
        self.child.try_wait().ok().flatten()
    }

    /// Asks the group to end (SIGTERM), without waiting.
    pub(crate) fn signal_term(&self) {
        #[cfg(unix)]
        self.signal(libc::SIGTERM);
    }

    fn signal(&self, _signal: i32) {
        #[cfg(unix)]
        unsafe {
            libc::kill(-(self.child.id() as i32), _signal);
        }
    }

    /// Asks the group to end, then forces it after `grace`.
    pub(crate) fn stop(mut self, grace: Duration) {
        #[cfg(unix)]
        self.signal(libc::SIGTERM);
        #[cfg(windows)]
        self.kill_tree();
        let deadline = Instant::now() + grace;
        while Instant::now() < deadline {
            if self.exited().is_some() {
                // The engine may still be closing after the server ended.
                #[cfg(unix)]
                self.signal(libc::SIGTERM);
                thread::sleep(Duration::from_millis(500));
                #[cfg(unix)]
                self.signal(libc::SIGKILL);
                return;
            }
            thread::sleep(Duration::from_millis(200));
        }
        #[cfg(unix)]
        self.signal(libc::SIGKILL);
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

enum Work {
    None,
    Packing {
        group: Group,
        request: Box<LoadRequest>,
    },
    Serving {
        group: Group,
    },
    /// The engine alone, as the stage server of an earlier stage.
    Staging {
        group: Group,
    },
    /// Strata's calibration of the loaded model; the load is made again when it ends.
    Tuning {
        group: Group,
        request: Box<LoadRequest>,
    },
}

struct Manager {
    base: PathBuf,
    /// Where the runtime, the packs and the drafters live: `base`, except for
    /// an audit engine, which works in its own folder but shares the main
    /// engine's (`Engine::start_audit`).
    store: PathBuf,
    shared: Arc<Mutex<Snapshot>>,
    commands: Receiver<Command_>,
    work: Work,
    installer: Option<(runtime::Backend, Receiver<Result<PathBuf, String>>)>,
    /// A load asked while the runtime was not ready yet.
    waiting: Option<LoadRequest>,
    /// The engine variables of the tuning entry the next server start applies.
    tune_env: serde_json::Map<String, Value>,
}

impl Manager {
    fn new(
        base: PathBuf,
        store: PathBuf,
        shared: Arc<Mutex<Snapshot>>,
        commands: Receiver<Command_>,
    ) -> Self {
        Self {
            base,
            store,
            shared,
            commands,
            work: Work::None,
            installer: None,
            waiting: None,
            tune_env: serde_json::Map::new(),
        }
    }

    fn update(&self, change: impl FnOnce(&mut Snapshot)) {
        let mut snapshot = self
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        change(&mut snapshot);
    }

    fn set_phase(&self, phase: Phase, detail: Option<String>) {
        self.update(|snapshot| {
            if snapshot.phase != phase {
                snapshot.since = Instant::now();
            }
            snapshot.phase = phase;
            snapshot.detail = detail;
        });
    }

    fn runtime(&self) -> Option<PathBuf> {
        self.shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .runtime
            .clone()
    }

    fn find_runtime(&mut self) {
        // the HIP runtime is looked for, never downloaded, here: a load on AMD cards installs it (load)
        let hip = runtime::local_runtime(runtime::Backend::Hip).or_else(|| {
            runtime::installed_dir(&self.store, runtime::Backend::Hip)
                .filter(|dir| runtime::is_runtime(dir))
        });
        self.update(|snapshot| snapshot.runtime_hip = hip);
        let cuda = runtime::local_runtime(runtime::Backend::Main).or_else(|| {
            runtime::installed_dir(&self.store, runtime::Backend::Main)
                .filter(|dir| runtime::is_runtime(dir))
        });
        if let Some(dir) = cuda {
            let version = runtime::version_of(&dir);
            self.update(|snapshot| {
                snapshot.runtime = Some(dir);
                snapshot.runtime_version = version;
            });
            return;
        }
        if !runtime::has_release(runtime::Backend::Main) {
            self.update(|snapshot| {
                snapshot.runtime_error = Some(
                    "no Strata runtime: this is a development build without build/runtime \
                     (run scripts/build-runtime.sh in the plugin source)"
                        .into(),
                )
            });
            return;
        }
        self.install(runtime::Backend::Main);
    }

    /// Downloads the pinned runtime of `backend` on a thread (poll_installer).
    fn install(&mut self, backend: runtime::Backend) {
        let (sender, receiver) = channel();
        let base = self.store.clone();
        let shared = Arc::clone(&self.shared);
        self.set_phase(
            Phase::Installing,
            Some(format!("downloading the Strata {} runtime", backend.name())),
        );
        let _ = thread::Builder::new()
            .name("pom-plugin-strata-install".into())
            .spawn(move || {
                let result = runtime::install(&base, backend, &|done, total| {
                    if let Ok(mut snapshot) = shared.lock() {
                        snapshot.detail = Some(format!(
                            "downloading the Strata {} runtime: {} of {} MB",
                            backend.name(),
                            done >> 20,
                            total >> 20
                        ));
                    }
                });
                let _ = sender.send(result);
            });
        self.installer = Some((backend, receiver));
    }

    fn run(mut self) {
        self.find_runtime();
        loop {
            match self.commands.recv_timeout(POLL) {
                Ok(Command_::Load(request)) => self.load(*request),
                Ok(Command_::Unload) => self.unload(),
                Ok(Command_::Tune) => self.tune(),
                Ok(Command_::TuneStop) => self.tune_stop(),
                Ok(Command_::Stop) | Err(RecvTimeoutError::Disconnected) => {
                    self.unload();
                    return;
                }
                Err(RecvTimeoutError::Timeout) => {}
            }
            self.poll_installer();
            self.poll_work();
        }
    }

    fn poll_installer(&mut self) {
        let Some((backend, receiver)) = &self.installer else {
            return;
        };
        let backend = *backend;
        let Ok(result) = receiver.try_recv() else {
            return;
        };
        self.installer = None;
        match result {
            Ok(dir) if backend == runtime::Backend::Hip => {
                self.update(|snapshot| snapshot.runtime_hip = Some(dir));
                self.set_phase(Phase::Idle, None);
                if let Some(request) = self.waiting.take() {
                    self.load(request);
                }
            }
            Ok(dir) => {
                let version = runtime::version_of(&dir);
                self.update(|snapshot| {
                    snapshot.runtime = Some(dir);
                    snapshot.runtime_version = version;
                    snapshot.runtime_error = None;
                });
                self.set_phase(Phase::Idle, None);
                if let Some(request) = self.waiting.take() {
                    self.load(request);
                }
            }
            Err(error) => {
                self.update(|snapshot| snapshot.runtime_error = Some(error.clone()));
                self.set_phase(Phase::Error, Some(error));
            }
        }
    }

    fn unload(&mut self) {
        self.waiting = None;
        match std::mem::replace(&mut self.work, Work::None) {
            Work::None => {}
            Work::Packing { group, .. }
            | Work::Serving { group, .. }
            | Work::Staging { group }
            | Work::Tuning { group, .. } => {
                self.set_phase(Phase::Stopping, None);
                group.stop(STOP_GRACE);
            }
        }
        self.update(|snapshot| {
            snapshot.tunable = None;
            snapshot.tuned = None;
            snapshot.tuning = None;
            snapshot.request = None;
            snapshot.context = None;
            snapshot.port = None;
            snapshot.link_port = None;
            snapshot.link_token = None;
            snapshot.busy = false;
            snapshot.in_flight = 0;
        });
        if self.installer.is_none() {
            self.set_phase(Phase::Idle, None);
        }
    }

    /// The last line Strata wrote: why it stopped, most of the time.
    fn last_log_line(&self) -> Option<String> {
        let path = self.shared.lock().ok()?.log.clone();
        let text = std::fs::read(path).ok()?;
        let start = text.len().saturating_sub(8 * 1024);
        String::from_utf8_lossy(&text[start..])
            .lines()
            .rev()
            .map(str::trim)
            .find(|line| !line.is_empty() && !line.starts_with("[pom] starting"))
            .map(|line| line.chars().take(300).collect())
    }

    fn fail(&mut self, error: String) {
        self.append_log(&format!("[pom] {error}"));
        self.set_phase(Phase::Error, Some(error));
    }

    fn append_log(&self, line: &str) {
        use std::io::Write;
        let path = self.shared.lock().map(|snapshot| snapshot.log.clone());
        if let Ok(path) = path {
            if let Ok(mut file) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                let _ = writeln!(file, "{line}");
            }
        }
    }

    fn python_command(&self, runtime: &Path) -> Result<Command, String> {
        // STRATA_PYTHON, else the runtime's own (macOS, Windows), else the node's (a Linux POM image has 3.12)
        let python = std::env::var_os("STRATA_PYTHON")
            .or_else(|| runtime::python(runtime).map(PathBuf::into_os_string))
            .unwrap_or_else(|| "python3".into());
        let python_path = std::env::join_paths([runtime.join("pylib"), runtime.join("strata")])
            .map_err(|error| format!("bad runtime path: {error}"))?;
        let mut command = Command::new(python);
        command
            .env("PYTHONPATH", python_path)
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .env(
                "STRATA_GGUF_PY",
                runtime.join("strata/third_party/llama.cpp/gguf-py"),
            )
            .env("TMPDIR", self.base.join("run"))
            .current_dir(self.base.join("run"))
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        Ok(command)
    }

    fn load(&mut self, request: LoadRequest) {
        self.unload();
        self.update(|snapshot| snapshot.request = Some(request.clone()));
        if request.backend() == runtime::Backend::Hip {
            let hip = self
                .shared
                .lock()
                .ok()
                .and_then(|snapshot| snapshot.runtime_hip.clone());
            let Some(runtime) = hip else {
                if self.installer.is_some() {
                    self.waiting = Some(request);
                    return;
                }
                if runtime::has_release(runtime::Backend::Hip) {
                    self.waiting = Some(request);
                    self.install(runtime::Backend::Hip);
                    return;
                }
                return self.fail(
                    "this node's GPUs are AMD and there is no Strata HIP runtime \
                     (scripts/build-runtime.sh --hip in the plugin source)"
                        .into(),
                );
            };
            return self.load_with(runtime, request);
        }
        let Some(runtime) = self.runtime() else {
            if self.installer.is_some() {
                self.waiting = Some(request);
                return;
            }
            let error = self
                .shared
                .lock()
                .ok()
                .and_then(|snapshot| snapshot.runtime_error.clone())
                .unwrap_or_else(|| "the Strata runtime is not installed".into());
            return self.fail(error);
        };
        self.load_with(runtime, request)
    }

    /// The load once the runtime of its backend is here.
    fn load_with(&mut self, runtime: PathBuf, mut request: LoadRequest) {
        let mut model = match gguf::inspect(&request.model_path) {
            Ok(model) => model,
            Err(error) => return self.fail(error),
        };
        if let Some((start, end)) = request.range {
            if let Err(error) = apply_range(&mut model, start, end) {
                return self.fail(error);
            }
        }
        if let Some(stage) = model.stage {
            match &request.link {
                None => return self.fail("a POM slice needs the stage link the POM gives".into()),
                Some(link)
                    if !stage.first() && (link.prev_port.is_none() || link.token.is_none()) =>
                {
                    return self.fail(
                        "a later stage needs the relay to the earlier stage and its secret".into(),
                    )
                }
                // A stage before the last (the first or a middle one) serves the next: its own secret, which the
                // POM asks before the engine is up. A middle stage also presents the earlier one's (link.token).
                Some(_) if !stage.last() => {
                    let token = random_key();
                    self.update(|snapshot| snapshot.link_token = Some(token));
                }
                Some(_) => {}
            }
        }
        let qwen36 = model.architecture == gguf::QWEN36_ARCHITECTURE;
        let deepseek41 = model.architecture == gguf::DEEPSEEK41_ARCHITECTURE;
        // Sessions carry a prompt from a prefill machine to a decode machine, and this engine's are off here: a
        // machine that only shares the whole model with others answers on its own.
        if deepseek41 && matches!(request.role.as_deref(), Some("prefill" | "decode")) {
            return self.fail(
                "the prefill/decode split runs Qwen3.8-Flash-Next only; deploy DeepSeek-V4.1-Flash without it".into(),
            );
        }
        // Qwen3.6's engine has no batch slots to hand a prompt over in: a prefill machine cannot work, but a machine
        // that only shares the whole model with others answers on its own, without sessions
        if qwen36 && request.role.as_deref() == Some("prefill") {
            return self.fail(
                "a prefill machine runs Qwen3.8-Flash-Next only; give this Qwen3.6-35B-A3B machine the prefill and \
                 decode role"
                    .into(),
            );
        }
        if qwen36 && request.role.is_some() {
            self.append_log(
                "Qwen3.6-35B-A3B shares no sessions with the other machines: each one reads its own prompts",
            );
            request.role = None;
        }
        let pack = range_pack_dir(self.pack_dir(&request.model_path), &model);
        let drafter = request.mtp_draft_path.as_deref();
        if pack_ready(&pack, &model, drafter) {
            return self.serve(runtime, request, &model, pack);
        }
        self.append_log(&format!(
            "[pom] preparing {} for Strata in {}",
            request.model_path.display(),
            pack.display()
        ));
        let mut command = match self.python_command(&runtime) {
            Ok(command) => command,
            Err(error) => return self.fail(error),
        };
        // Qwen3.6-35B-A3B needs only its tokenizer: the engine reads the GGUF itself (as Strata's setup does).
        let tool = if deepseek41 {
            "strata/tools/dsv41/pack_gguf.py"
        } else if qwen36 {
            "strata/tools/strata_tokenizer.py"
        } else {
            "strata/tools/iq_pack.py"
        };
        command.arg(runtime.join(tool));
        if deepseek41 {
            let drafter = deepseek41_drafter(&model, request.mtp_draft_path.as_deref());
            if let Some(path) = drafter {
                self.append_log(&format!("[pom] DSpark drafter: {}", path.display()));
            }
            let range = model.stage.filter(|_| model.range);
            let engram = model
                .ple_shard
                .as_deref()
                .filter(|table| !model.shards.iter().any(|shard| shard.as_path() == *table));
            match deepseek41_pack_args(&model.shards, &pack, drafter, range, engram) {
                Ok(args) => command.args(args),
                Err(error) => return self.fail(error),
            };
        } else {
            command
                .arg("--gguf")
                .arg(&request.model_path)
                .arg("--out")
                .arg(&pack);
        }
        if pack_needs_compat_bf16(&model) {
            command.arg("--compat-bf16");
        }
        match Group::spawn(&mut command) {
            Ok(mut group) => {
                group.forward_output(
                    &self
                        .shared
                        .lock()
                        .map(|snapshot| snapshot.log.clone())
                        .unwrap_or_default(),
                );
                self.set_phase(
                    Phase::Preparing,
                    Some("preparing the model for Strata".into()),
                );
                self.work = Work::Packing {
                    group,
                    request: Box::new(request),
                };
            }
            Err(error) => self.fail(format!("the pack tool did not start: {error}")),
        }
    }

    fn pack_dir(&self, model: &Path) -> PathBuf {
        use sha2::{Digest, Sha256};
        let stem = model
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let stem: String = stem
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .take(80)
            .collect();
        let size = std::fs::metadata(model).map(|meta| meta.len()).unwrap_or(0);
        let digest = Sha256::digest(format!("{}\0{size}", model.display()).as_bytes());
        let tag: String = digest[..4]
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        self.store.join("packs").join(format!("{stem}-{tag}"))
    }

    fn mtp_dir(&self, model: &Path) -> Option<PathBuf> {
        let mut candidates = vec![self.store.join("mtp/rt")];
        for ancestor in model.ancestors().skip(1).take(3) {
            candidates.push(ancestor.join("mtp/rt"));
        }
        candidates
            .into_iter()
            .find(|dir| dir.join("experts.bin").is_file())
    }

    fn serve(
        &mut self,
        runtime: PathBuf,
        request: LoadRequest,
        model: &gguf::Model,
        pack: PathBuf,
    ) {
        let port = match free_port() {
            Ok(port) => port,
            Err(error) => return self.fail(error),
        };
        if model.architecture == gguf::DEEPSEEK41_ARCHITECTURE {
            if request.mmproj_path.is_some() {
                self.append_log(
                    "[pom] DeepSeek-V4.1-Flash runs text only here: the projector is not used",
                );
            }
            let prev = request.link.as_ref().and_then(|link| link.prev_port);
            let drafter = deepseek41_drafter(model, request.mtp_draft_path.as_deref()).is_some();
            let args = deepseek41_engine_args(&pack, request.context, prev, drafter);
            if model.stage.is_some_and(|stage| !stage.last()) {
                return self.serve_stage(runtime, request, args, port, "engine/strata-dsv41");
            }
            return self.start_server(
                runtime,
                request,
                args,
                pack,
                port,
                Some(gguf::DEEPSEEK41_ARCHITECTURE),
            );
        }
        if model.architecture == gguf::QWEN36_ARCHITECTURE && model.range {
            // A stage of a split Qwen3.6: strata-q36 cuts it from the whole file (--stage-layers), one session; the
            // last stage drafts from the file's MTP block (two per step, as the whole model), its verify windows
            // going through the earlier stage.
            let Some(stage) = model.stage else {
                return self.fail("a Qwen3.6 range without its layers".into());
            };
            let mut args: Vec<String> = vec![
                "--native".into(),
                request.model_path.display().to_string(),
                "--stage-layers".into(),
                format!("{}-{}", stage.start, stage.end),
                "--max-context".into(),
                request.context.to_string(),
                "--prefill".into(),
                "auto".into(),
            ];
            if !stage.last() {
                return self.serve_stage(runtime, request, args, port, "engine/strata");
            }
            let Some(prev) = request.link.as_ref().and_then(|link| link.prev_port) else {
                return self.fail(
                    "the last stage of a split Qwen3.6 has no link to the earlier stage".into(),
                );
            };
            args.push("--stage-prev".into());
            args.push(format!("127.0.0.1:{prev}"));
            args.extend(["--mtp", "2"].map(str::to_owned));
            return self.start_server(
                runtime,
                request,
                args,
                pack,
                port,
                Some(gguf::QWEN36_ARCHITECTURE),
            );
        }
        if model.architecture == gguf::QWEN36_ARCHITECTURE {
            // Strata's setup starts it so (install_own_path): the GGUF as it is, the experts that fit in VRAM and
            // the rest on the CPU, two drafts per step from the file's MTP block.
            let args: Vec<String> = [
                "--native",
                &request.model_path.display().to_string(),
                "--max-context",
                &request.context.to_string(),
                "--prefill",
                "auto",
                "--mtp",
                "2",
            ]
            .map(str::to_owned)
            .to_vec();
            return self.start_server(
                runtime,
                request,
                args,
                pack,
                port,
                Some(gguf::QWEN36_ARCHITECTURE),
            );
        }
        let mut args: Vec<String> = vec![
            "--pack".into(),
            pack.display().to_string(),
            "--native".into(),
            request.model_path.display().to_string(),
        ];
        if model.range {
            if let Some(stage) = model.stage {
                args.push("--stage-layers".into());
                args.push(format!("{}-{}", stage.start, stage.end));
            }
        }
        // A stage past layer 1 never runs the PLE block: no table to read.
        let ple_needed = !(model.range && model.stage.is_some_and(|stage| stage.start > 1));
        if model.shards.len() <= 2 && ple_needed {
            if let Some(ple) = &model.ple_shard {
                args.push("--ple-gguf".into());
                args.push(ple.display().to_string());
            }
        }
        let name = request.model_path.to_string_lossy().to_lowercase();
        let profile = if name.contains("coder") {
            "expert-profile-coder.bin"
        } else {
            "expert-profile.bin"
        };
        args.extend(
            [
                "--expert-profile",
                &runtime
                    .join("strata/data")
                    .join(profile)
                    .display()
                    .to_string(),
                "--expert-cache",
                "auto",
                "--prefill",
                "auto",
            ]
            .map(str::to_owned),
        );
        let stage_server = model.stage.is_some_and(|stage| !stage.last());
        if stage_server {
            // The drafter belongs to the last stage, with the head.
        } else if let Some(mtp) = self.mtp_dir(&request.model_path) {
            args.extend(["--spec", "4", "--spec-min-p", "0.5", "--mtp"].map(str::to_owned));
            args.push(mtp.display().to_string());
            // Every machine of a prefill/decode split answers, and runs its turns in batch slots (a session is
            // restored there and the turn is saved from there), where the solo path's drafts never run: each slot
            // proposes its own MTP token instead.
            if request.role.is_some() {
                args.push("--batch-mtp".into());
            }
        } else {
            // No drafter for this model (a slice without one): the native IQ engine still needs a verify window
            // (--spec T >= 2); the windows come from suffix matches in the context.
            args.extend(["--spec", "4"].map(str::to_owned));
        }
        if let Some(port) = request.link.as_ref().and_then(|link| link.prev_port) {
            args.push("--stage-prev".into());
            args.push(format!("127.0.0.1:{port}"));
        }
        args.push("--max-context".into());
        args.push(request.context.to_string());
        if request.context > KV_TYPE_FROM {
            args.push("--kv".into());
            args.push(request.kv.clone());
        }
        args.extend(conversation_cache_args(&request));
        if request.context >= KV_STREAM_FROM {
            args.push("--kv-resident".into());
            args.push(KV_RESIDENT.into());
        }
        if stage_server {
            return self.serve_stage(runtime, request, args, port, "engine/strata");
        }
        // A whole model takes this machine's calibration for it (the Tuning tab), when there is one.
        if !model.range {
            let target = tuning::Target {
                model: request
                    .model_path
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_else(|| request.model_label.clone()),
                context: request.context,
                gpus: request.backend_gpus().to_vec(),
                vision: request.mmproj_path.is_some(),
            };
            let key = target.key();
            let entry = tuning::lookup(&self.store, &key);
            if let Some(entry) = &entry {
                args = tuning::apply(&args, entry);
                self.tune_env = tuning::env(entry);
                self.append_log(&format!("[pom] tuning applied: {}", entry["settings"]));
            } else {
                self.append_log(
                    "[pom] no tuning for this machine and model: Strata's defaults (Tuning tab)",
                );
            }
            self.update(|snapshot| {
                snapshot.tuned = entry.as_ref().map(|_| key.clone());
                snapshot.tunable = Some((key, target));
            });
        }
        self.start_server(runtime, request, args, pack, port, None)
    }

    /// Strata's server (through the plugin's bridge) for a whole model: its
    /// config, then the process. `arch` names a family other than Flash-Next.
    fn start_server(
        &mut self,
        runtime: PathBuf,
        request: LoadRequest,
        args: Vec<String>,
        pack: PathBuf,
        port: u16,
        arch: Option<&str>,
    ) {
        let api_key = self
            .shared
            .lock()
            .map(|snapshot| snapshot.api_key.clone())
            .unwrap_or_default();
        let deepseek41 = arch == Some(gguf::DEEPSEEK41_ARCHITECTURE);
        let engine = if deepseek41 {
            "engine/strata-dsv41"
        } else {
            "engine/strata"
        };
        let mut config = json!({
            "exe": runtime::exe(&runtime, engine).display().to_string(),
            "args": args,
            "cwd": self.base.join("run").display().to_string(),
            "tokenizer": pack.join("tokenizer").display().to_string(),
            "model_name": request.model_label,
            "log": self.base.join("run/strata-engine.log").display().to_string(),
            "lib_dirs": [],
            "port": port,
            "host": "127.0.0.1",
            "api_key": api_key,
            "open_browser": false,
        });
        if let Some(arch) = arch {
            config["arch"] = json!(arch);
        }
        // Several GPUs share the model (or this stage's layers): the bridge adds the layer split for a list.
        // The cards are numbered as the backend's runtime numbers them (HIP_VISIBLE_DEVICES for AMD).
        if let Some(gpu) = config_gpu(request.backend_gpus(), arch) {
            config["gpu"] = gpu;
        }
        config["gpus_asked"] = json!(!request.backend_gpus().is_empty());
        // Vision: the projector is read on the CPU, so the image encoder does not take VRAM from the model.
        // Strata's vision section names its encoder, the projector and the model the projector belongs to.
        if let Some(mmproj) = request.mmproj_path.as_ref().filter(|_| !deepseek41) {
            let encoder = runtime::exe(&runtime, "engine/strata-vision");
            if !encoder.is_file() {
                return self.fail(format!(
                    "this Strata runtime has no vision encoder ({}): build the runtime again \
                     (scripts/build-runtime.sh), or deploy without vision",
                    encoder.display()
                ));
            }
            config["vision"] = json!({
                "exe": encoder.display().to_string(),
                "mmproj": mmproj.display().to_string(),
                "model": request.model_path.display().to_string(),
                "gpu": false,
            });
        }
        if cfg!(target_os = "macos") {
            config["backend"] = json!("metal");
        }
        if request.backend() == runtime::Backend::Hip {
            config["backend"] = json!("hip");
            // the ROCm libraries the HIP runtime carries (a POM node has none)
            config["lib_dirs"] = json!([runtime.join("lib").display().to_string()]);
        }
        // a prefill/decode role hands the prompt's state over as a session, which lives in a batch slot
        let parallel = if request.role.is_some() {
            request.sessions.max(2)
        } else {
            request.sessions
        };
        if parallel > 1 {
            config["parallel"] = json!(parallel);
        }
        let mut env = serde_json::Map::new();
        if let Some(token) = request.link.as_ref().and_then(|link| link.token.as_ref()) {
            env.insert("STRATA_STAGE_TOKEN".into(), json!(token));
        }
        // The POM's micro-pipelining: as many prompt pieces ahead as its relay keeps in flight.
        if let Some(count) = request.link.as_ref().and_then(|link| link.max_inflight) {
            env.insert("STRATA_STAGE_INFLIGHT".into(), json!(count.to_string()));
        }
        env.extend(std::mem::take(&mut self.tune_env));
        if !env.is_empty() {
            config["env"] = Value::Object(env);
        }
        // A tool call the model writes in a near form (`<parameter=NAME>` as the opener, no `<function=NAME>`) is
        // still the call. Strata reads it only when this is on (its default is off), and the POM's chat needs it:
        // without it the call stays as text and the request ends with no tool execution.
        config["tool_call_recovery"] = json!(true);
        // Applied by the bridge with Strata's own rules (serve/runconfig.py). The prefill/decode role is the bridge's
        // own, as session_save is: it takes it out before Strata's rules see the rest.
        let mut pom_settings = request.settings.clone();
        if let Some(role) = &request.role {
            pom_settings.insert("inference_role".into(), json!(role));
            if let Some(tokens) = request.prefill_min_tokens {
                pom_settings.insert("prefill_min_tokens".into(), json!(tokens));
            }
        }
        if !pom_settings.is_empty() {
            config["pom_settings"] = Value::Object(pom_settings);
        }
        let config_path = self.base.join("run/strata.json");
        if let Err(error) = write_private(
            &config_path,
            &serde_json::to_vec_pretty(&config).unwrap_or_default(),
        ) {
            return self.fail(format!("cannot write the Strata config: {error}"));
        }
        let mut command = match self.python_command(&runtime) {
            Ok(command) => command,
            Err(error) => return self.fail(error),
        };
        command
            .arg(runtime.join("pom_strata_server.py"))
            .arg("--engine")
            .arg("strata")
            .arg("--config")
            .arg(&config_path)
            .arg("--port")
            .arg(port.to_string());
        // DeepSeek-V4.1-Flash's sessions are not saved here: a split holds its state across machines.
        if let Some(dir) = request.session_dir.as_ref().filter(|_| !deepseek41) {
            command.env("POM_STRATA_SESSIONS", dir);
        }
        self.append_log(&format!(
            "[pom] starting Strata for {} on 127.0.0.1:{port}",
            request.model_label
        ));
        match Group::spawn(&mut command) {
            Ok(mut group) => {
                group.forward_output(
                    &self
                        .shared
                        .lock()
                        .map(|snapshot| snapshot.log.clone())
                        .unwrap_or_default(),
                );
                self.update(|snapshot| {
                    snapshot.port = Some(port);
                    snapshot.request = Some(request.clone());
                });
                self.set_phase(
                    Phase::Loading,
                    Some(format!("loading {}", request.model_label)),
                );
                self.work = Work::Serving { group };
            }
            Err(error) => self.fail(format!("Strata did not start: {error}")),
        }
    }

    /// An earlier stage of a split model: the engine alone, answering the
    /// later stage's machine (through the POM's relay) on a loopback port. No
    /// server, no head, no requests of its own.
    fn serve_stage(
        &mut self,
        runtime: PathBuf,
        request: LoadRequest,
        args: Vec<String>,
        port: u16,
        engine: &str,
    ) {
        let Some(token) = self
            .shared
            .lock()
            .ok()
            .and_then(|snapshot| snapshot.link_token.clone())
        else {
            return self.fail("the earlier stage has no link secret".into());
        };
        let mut command = Command::new(runtime::exe(&runtime, engine));
        command
            .arg("--serve")
            .arg("--stage-serve")
            .arg(format!("127.0.0.1:{port}"))
            .args(&args)
            .env("STRATA_STAGE_TOKEN", &token)
            .current_dir(self.base.join("run"))
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        // A middle stage: the earlier stage's secret, and how many prompt pieces it asks of it at once.
        if let Some(link) = request.link.as_ref() {
            if let Some(prev) = &link.token {
                command.env("STRATA_STAGE_PREV_TOKEN", prev);
            }
            if let Some(count) = link.max_inflight {
                command.env("STRATA_STAGE_INFLIGHT", count.to_string());
            }
        }
        // This node's GPUs for the stage: several share its layers (the engine places them, --layer-split auto).
        let gpus = request.backend_gpus();
        if !gpus.is_empty() {
            let list: Vec<String> = gpus.iter().map(u32::to_string).collect();
            if request.backend() == runtime::Backend::Hip {
                command.env("HIP_VISIBLE_DEVICES", list.join(","));
            } else {
                // numbered as nvidia-smi and the node number them, not fastest first
                command
                    .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
                    .env("CUDA_VISIBLE_DEVICES", list.join(","));
            }
            // strata-dsv41 spreads its layers over every card it sees and has no --layer-split ("unknown option")
            if gpus.len() > 1 && engine != "engine/strata-dsv41" {
                command.args(["--layer-split", "auto"]);
            }
        }
        // The bridge applies the deployment's engine settings to a whole model or the last stage; an earlier stage
        // runs the engine alone, and of those settings only the VRAM reserve is about it (the rest are about
        // answering). Without this it was dropped, and the stage left the engine's default free.
        command.args(vram_reserve_args(
            &request.settings,
            engine == "engine/strata-dsv41",
        ));
        if request.backend() == runtime::Backend::Hip {
            let lib = runtime.join("lib");
            let path = match std::env::var_os("LD_LIBRARY_PATH") {
                Some(old) if !old.is_empty() => {
                    format!("{}:{}", lib.display(), old.to_string_lossy())
                }
                _ => lib.display().to_string(),
            };
            command.env("LD_LIBRARY_PATH", path);
        }
        self.append_log(&format!(
            "[pom] starting Strata as an earlier stage of {} on 127.0.0.1:{port}",
            request.model_label
        ));
        match Group::spawn(&mut command) {
            Ok(mut group) => {
                group.forward_output(
                    &self
                        .shared
                        .lock()
                        .map(|snapshot| snapshot.log.clone())
                        .unwrap_or_default(),
                );
                self.update(|snapshot| {
                    snapshot.link_port = Some(port);
                    snapshot.request = Some(request.clone());
                });
                self.set_phase(
                    Phase::Loading,
                    Some(format!("loading {} (earlier stage)", request.model_label)),
                );
                self.work = Work::Staging { group };
            }
            Err(error) => self.fail(format!("Strata did not start: {error}")),
        }
    }

    /// Whether the stage server on `port` has said it listens.
    fn stage_listening(&self, port: u16) -> bool {
        let Ok(path) = self.shared.lock().map(|snapshot| snapshot.log.clone()) else {
            return false;
        };
        let Ok(text) = std::fs::read(path) else {
            return false;
        };
        let start = text.len().saturating_sub(256 * 1024);
        String::from_utf8_lossy(&text[start..]).contains(&format!("listening on 127.0.0.1:{port} "))
    }

    /// Starts Strata's calibration with the loaded model's command line (its tuning flags taken out).
    fn tune(&mut self) {
        let (Some((key, target)), Some(request), Some(runtime)) = ({
            let snapshot = self
                .shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (
                snapshot.tunable.clone(),
                snapshot.request.clone(),
                snapshot.runtime.clone(),
            )
        }) else {
            return;
        };
        if !matches!(self.work, Work::Serving { .. }) || request.backend() != runtime::Backend::Main
        {
            return;
        }
        let config_path = self.base.join("run/strata.json");
        let mut config: Value = match std::fs::read(&config_path)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        {
            Some(config) => config,
            None => return self.append_log("[pom] calibrate: the engine config is missing"),
        };
        let args: Vec<String> = config["args"]
            .as_array()
            .map(|args| {
                args.iter()
                    .filter_map(|a| a.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        config["args"] = json!(tuning::strip(&args));
        config["log"] = json!(self.base.join("run/tune-engine.log").display().to_string());
        // the calibration runs the engine alone: one session, no server settings
        if let Some(map) = config.as_object_mut() {
            for key in ["parallel", "pom_settings", "api_key", "vision", "port"] {
                map.remove(key);
            }
        }
        for path in [tuning::PROGRESS, tuning::RESULT] {
            let _ = std::fs::remove_file(self.base.join(path));
        }
        let written = write_private(
            &self.base.join(tuning::CONFIG),
            &serde_json::to_vec_pretty(&config).unwrap_or_default(),
        )
        .and_then(|_| std::fs::write(self.base.join(tuning::WRAPPER), tuning::WRAPPER_SOURCE));
        if let Err(error) = written {
            return self.append_log(&format!("[pom] calibrate: cannot write its files: {error}"));
        }
        let mut command = match self.python_command(&runtime) {
            Ok(command) => command,
            Err(error) => return self.append_log(&format!("[pom] calibrate: {error}")),
        };
        command
            .arg(self.base.join(tuning::WRAPPER))
            .arg(self.base.join(tuning::CONFIG))
            .arg(self.base.join(tuning::PROGRESS))
            .arg(self.base.join(tuning::RESULT));
        // the cards come from the config's "gpu", as for the server (child_env)
        // the engine leaves the GPU to the calibration
        if let Work::Serving { group } = std::mem::replace(&mut self.work, Work::None) {
            self.set_phase(Phase::Stopping, Some("stopping for the calibration".into()));
            group.stop(STOP_GRACE);
        }
        self.append_log(&format!(
            "[pom] calibrating {} on this machine",
            request.model_label
        ));
        match Group::spawn(&mut command) {
            Ok(mut group) => {
                group.forward_output(&self.base.join("run/strata-server.log"));
                self.update(|snapshot| {
                    snapshot.port = None;
                    snapshot.tuning = Some((key, target));
                });
                self.set_phase(
                    Phase::Loading,
                    Some("calibrating the engine for this machine".into()),
                );
                self.work = Work::Tuning {
                    group,
                    request: Box::new(request),
                };
            }
            Err(error) => {
                self.append_log(&format!("[pom] calibrate did not start: {error}"));
                self.load(request);
            }
        }
    }

    fn tune_stop(&mut self) {
        if let Work::Tuning { group, .. } = &mut self.work {
            group.signal_term();
        }
    }

    /// The calibration ended: its result is saved (when it measured) and the model is loaded again.
    fn tune_finished(&mut self) {
        let Work::Tuning { request, .. } = std::mem::replace(&mut self.work, Work::None) else {
            return;
        };
        let result: Value = std::fs::read(self.base.join(tuning::RESULT))
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_else(|| json!({"ok": false, "error": "the calibration stopped without a result; see the log"}));
        let target = self
            .shared
            .lock()
            .ok()
            .and_then(|snapshot| snapshot.tuning.clone());
        let mut last = result.clone();
        if let (true, Some((key, target))) = (result["ok"].as_bool().unwrap_or(false), &target) {
            let settings = result["settings"].as_object().cloned().unwrap_or_default();
            let env = result["env"].as_object().cloned().unwrap_or_default();
            match tuning::save(
                &self.store,
                key,
                Some(target),
                settings,
                env,
                "calibrated",
                Some(json!({"report": result["report"], "seconds": result["seconds"]})),
            ) {
                Ok(()) => {
                    self.append_log(&format!("[pom] calibration saved: {}", result["settings"]))
                }
                Err(error) => {
                    self.append_log(&format!("[pom] calibration not saved: {error}"));
                    last = json!({"ok": false, "error": error});
                }
            }
        } else {
            self.append_log(&format!(
                "[pom] calibration ended without a result: {}",
                result["error"].as_str().unwrap_or("unknown")
            ));
        }
        self.update(|snapshot| {
            snapshot.tuning = None;
            snapshot.tune_last = Some(last);
        });
        self.load(*request);
    }

    fn poll_work(&mut self) {
        match &mut self.work {
            Work::None => {}
            Work::Tuning { group, .. } => {
                if group.exited().is_some() {
                    self.tune_finished();
                }
            }
            Work::Staging { group } => {
                if let Some(status) = group.exited() {
                    self.work = Work::None;
                    self.update(|snapshot| snapshot.link_port = None);
                    let reason = self
                        .last_log_line()
                        .map(|line| format!(": {line}"))
                        .unwrap_or_default();
                    return self.fail(format!("Strata stopped ({status}){reason}"));
                }
                let (phase, port) = match self.shared.lock() {
                    Ok(snapshot) => (snapshot.phase, snapshot.link_port),
                    Err(_) => return,
                };
                if phase != Phase::Ready && port.is_some_and(|port| self.stage_listening(port)) {
                    self.append_log("[pom] Strata's earlier stage is ready");
                    self.set_phase(Phase::Ready, None);
                }
            }
            Work::Packing { group, request } => {
                let Some(status) = group.exited() else {
                    return;
                };
                let request = (**request).clone();
                self.work = Work::None;
                let (Some(runtime), Ok(mut model)) =
                    (self.runtime(), gguf::inspect(&request.model_path))
                else {
                    return self.fail("the model or the runtime went away".into());
                };
                // The range the load asked for, again: the model was read anew.
                if let Some((start, end)) = request.range {
                    if let Err(error) = apply_range(&mut model, start, end) {
                        return self.fail(error);
                    }
                }
                let pack = range_pack_dir(self.pack_dir(&request.model_path), &model);
                if !status.success()
                    || !pack_ready(&pack, &model, request.mtp_draft_path.as_deref())
                {
                    return self.fail(format!(
                        "preparing the model for Strata failed ({status}); see the Strata log"
                    ));
                }
                self.serve(runtime, request, &model, pack);
            }
            Work::Serving { group, .. } => {
                if let Some(status) = group.exited() {
                    self.work = Work::None;
                    self.update(|snapshot| snapshot.port = None);
                    let reason = self
                        .last_log_line()
                        .map(|line| format!(": {line}"))
                        .unwrap_or_default();
                    return self.fail(format!("Strata stopped ({status}){reason}"));
                }
                let (port, key) = match self.shared.lock() {
                    Ok(snapshot) => (snapshot.port, snapshot.api_key.clone()),
                    Err(_) => return,
                };
                let Some(port) = port else { return };
                let status = ureq::get(&format!("http://127.0.0.1:{port}/pom/status"))
                    .set("Authorization", &format!("Bearer {key}"))
                    .timeout(Duration::from_secs(2))
                    .call()
                    .ok()
                    .and_then(|response| response.into_json::<Value>().ok());
                let Some(status) = status else { return };
                let loaded = status["loaded"].as_bool().unwrap_or(false);
                let context = status["max_context"].as_u64().map(|context| context as u32);
                let busy = status["busy"].as_bool().unwrap_or(false);
                let in_flight = status["in_flight"].as_u64().unwrap_or(0) as u32;
                self.update(|snapshot| {
                    snapshot.busy = busy;
                    snapshot.in_flight = in_flight;
                    if context.is_some_and(|context| context > 0) {
                        snapshot.context = context;
                    }
                });
                let phase = self
                    .shared
                    .lock()
                    .map(|snapshot| snapshot.phase)
                    .unwrap_or(Phase::Idle);
                if loaded && phase != Phase::Ready {
                    self.append_log("[pom] Strata is ready");
                    self.set_phase(Phase::Ready, None);
                }
            }
        }
    }
}

fn copy_lines(stream: Box<dyn std::io::Read + Send>, log: &Path) {
    use std::io::{BufRead, Write};
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log)
        .ok();
    let reader = std::io::BufReader::new(stream);
    for line in reader.split(b'\n').map_while(Result::ok) {
        let line = String::from_utf8_lossy(&line);
        let line = line.trim_end_matches('\r');
        if let Some(file) = file.as_mut() {
            let _ = writeln!(file, "{line}");
        }
        // One write per line, so lines of the two streams never interleave.
        let _ = std::io::stderr()
            .lock()
            .write_all(format!("[strata] {}\n", line.trim_start_matches("[strata] ")).as_bytes());
    }
}

/// The pack tool writes `native_experts.txt` and the tokenizer last; for
/// Qwen3.6-35B-A3B the folder holds only the tokenizer.
/// The config's cards. Qwen3.6's own path runs on one card (its setup names one), the first chosen; the others
/// spread the model over a list, the Qwen engine by the bridge's layer split, DeepSeek-V4.1's by itself.
fn config_gpu(gpus: &[u32], arch: Option<&str>) -> Option<Value> {
    match gpus {
        [] => None,
        [first] => Some(json!(first)),
        [first, ..] if arch == Some(gguf::QWEN36_ARCHITECTURE) => Some(json!(first)),
        many => Some(json!(many)),
    }
}

/// Unsloth's Qwen files keep small projections as Q8_0; the engine reads them as BF16. A slice no longer says
/// how many files its model had, and the flag only converts what needs it. Only `iq_pack.py` takes it.
fn pack_needs_compat_bf16(model: &gguf::Model) -> bool {
    model.architecture == gguf::STRATA_ARCHITECTURE
        && (model.shards.len() > 2 || (model.stage.is_some() && !model.range))
}

/// A range of the whole model becomes this load's stage: the same first,
/// middle and last stage rules as a slice, cut by the engine at run time.
fn apply_range(model: &mut gguf::Model, start: u64, end: u64) -> Result<(), String> {
    if model.stage.is_some() {
        return Err("a range is cut from the whole model; this file is already a POM slice".into());
    }
    if model.architecture != gguf::STRATA_ARCHITECTURE
        && model.architecture != gguf::DEEPSEEK41_ARCHITECTURE
        && model.architecture != gguf::QWEN36_ARCHITECTURE
    {
        return Err(
            "Strata splits only Qwen3.8-Flash-Next, Qwen3.6-35B-A3B and DeepSeek-V4.1-Flash across machines"
                .into(),
        );
    }
    if start > end || end >= model.layers {
        return Err(format!(
            "the range {start}-{end} is not inside the model's {} layers",
            model.layers
        ));
    }
    model.stage = Some(gguf::Stage {
        start,
        end,
        total: model.layers,
    });
    model.range = true;
    Ok(())
}

/// A DeepSeek-V4.1 range has a pack of its own (`pack_gguf.py --layers`: its layers renumbered from 0, the tensors
/// still read in place from the whole model's files), beside the whole model's: Flash-Next's ranges share the whole
/// pack and cut the stage at run time (`--stage-layers`), strata-dsv41 has no such option.
fn range_pack_dir(pack: PathBuf, model: &gguf::Model) -> PathBuf {
    match model.stage {
        Some(stage) if model.range && model.architecture == gguf::DEEPSEEK41_ARCHITECTURE => {
            let name = pack
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            pack.with_file_name(format!("{name}-L{}-{}", stage.start, stage.end))
        }
        _ => pack,
    }
}

/// `tools/dsv41/pack_gguf.py` reads the shards by name from their folder. A range of the whole model is packed as
/// a slice would be (`--layers`).
fn deepseek41_pack_args(
    shards: &[PathBuf],
    pack: &Path,
    drafter: Option<&Path>,
    range: Option<gguf::Stage>,
    engram: Option<&Path>,
) -> Result<Vec<String>, String> {
    let folder = shards
        .first()
        .and_then(|first| first.parent())
        .ok_or("the model has no folder")?;
    let mut args = vec![
        "--model".to_string(),
        folder.display().to_string(),
        "--out".to_string(),
        pack.display().to_string(),
        "--shards".to_string(),
    ];
    for shard in shards {
        let name = shard
            .file_name()
            .ok_or_else(|| format!("no file name in {}", shard.display()))?;
        args.push(name.to_string_lossy().into_owned());
    }
    if let Some(table) = engram {
        args.push("--engram".to_string());
        args.push(table.display().to_string());
    }
    if let Some(stage) = range {
        args.push("--layers".to_string());
        args.push(format!("{}-{}", stage.start, stage.end));
    }
    if let Some(drafter) = drafter {
        // The noise token and the markov rank are constants of the model the IST-DAS files do not carry; Strata's
        // setup states them too, and a pack with noise id 0 drafts deep less often.
        args.extend([
            "--dspark-gguf".to_string(),
            drafter.display().to_string(),
            "--dspark-noise-token".to_string(),
            "128799".to_string(),
            "--dspark-markov-rank".to_string(),
            "256".to_string(),
        ]);
    }
    Ok(args)
}

/// The drafter the deployment chose, for the stage with the head: it reads layers 37-39 and borrows the head, so the
/// earlier stages have no use for it.
fn deepseek41_drafter<'a>(model: &gguf::Model, chosen: Option<&'a Path>) -> Option<&'a Path> {
    if model.stage.is_some_and(|stage| !stage.last()) {
        return None;
    }
    chosen
}

/// A pack made for no drafter, or for another one, is made again. One that has a drafter serves without it too: the
/// engine leaves it out with `--dspark none`.
fn deepseek41_pack_ready(pack: &Path, drafter: Option<&Path>) -> bool {
    if !pack.join("ds4.txt").is_file() || !pack.join("tokenizer/vocab.json").is_file() {
        return false;
    }
    let Ok(tensors) = std::fs::read_to_string(pack.join("tensors.txt")) else {
        return false;
    };
    drafter.is_none_or(|drafter| {
        tensors.contains(" mtp.0.")
            && drafter
                .file_name()
                .is_some_and(|name| tensors.contains(&*name.to_string_lossy()))
    })
}

/// The deployment's `vram_reserve_mib`, as the engine's option: `strata-dsv41` names it `--reserve-mib`, the Qwen
/// engine `--vram-reserve-mib` (the bridge renames it the same way for a whole model). Empty when not set.
fn vram_reserve_args(settings: &serde_json::Map<String, Value>, deepseek41: bool) -> Vec<String> {
    let Some(mib) = settings.get("vram_reserve_mib").and_then(Value::as_u64) else {
        return Vec::new();
    };
    let flag = if deepseek41 {
        "--reserve-mib"
    } else {
        "--vram-reserve-mib"
    };
    vec![flag.to_owned(), mib.to_string()]
}

/// What `strata-dsv41` takes: it places the experts itself and has no flag for the rest of the Qwen engine's.
fn deepseek41_engine_args(
    pack: &Path,
    context: u32,
    prev_port: Option<u16>,
    drafter: bool,
) -> Vec<String> {
    let mut args = vec![
        "--pack".to_string(),
        pack.display().to_string(),
        "--max-context".to_string(),
        context.to_string(),
    ];
    if let Some(port) = prev_port {
        args.push("--stage-prev".to_string());
        args.push(format!("127.0.0.1:{port}"));
    }
    // Asked for outright: "auto" leaves it out where the routed experts are far more than the GPUs hold.
    args.push("--dspark".to_string());
    args.push(if drafter { "on" } else { "none" }.to_string());
    args
}

fn pack_ready(pack: &Path, model: &gguf::Model, drafter: Option<&Path>) -> bool {
    if model.architecture == gguf::DEEPSEEK41_ARCHITECTURE {
        return deepseek41_pack_ready(pack, deepseek41_drafter(model, drafter));
    }
    if model.architecture == gguf::QWEN36_ARCHITECTURE {
        return pack.join("tokenizer/vocab.json").is_file()
            && pack.join("tokenizer/merges.txt").is_file();
    }
    pack.join("native_experts.txt").is_file()
        && pack.join("tokenizer/vocab.json").is_file()
        && pack.join("tokenizer/chat_template.jinja").is_file()
}

fn free_port() -> Result<u16, String> {
    let listener =
        std::net::TcpListener::bind(("127.0.0.1", 0)).map_err(|error| error.to_string())?;
    listener
        .local_addr()
        .map(|address| address.port())
        .map_err(|error| error.to_string())
}

/// The config carries the API key: only this user reads it.
fn write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut options = std::fs::OpenOptions::new();
    options.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)?.write_all(bytes)
}

/// The engine options that park conversations in host RAM, when the deployment gave them a budget. Only a machine
/// that serves the whole model parks: a stage of a split across machines holds a part of each conversation, and the
/// stages would park and evict theirs apart.
fn conversation_cache_args(request: &LoadRequest) -> Vec<String> {
    if request.conversation_cache_mib == 0 || request.link.is_some() {
        return Vec::new();
    }
    let mut args = vec![
        "--conversation-cache-mib".to_owned(),
        request.conversation_cache_mib.to_string(),
    ];
    if let Some(slots) = request.conversation_cache_slots {
        args.push("--conversation-cache-slots".into());
        args.push(slots.to_string());
    }
    args
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An absolute path in the form `path.is_absolute()` takes on the platform: Windows wants a drive.
    fn abs(path: &str) -> String {
        if cfg!(windows) {
            format!("C:{path}")
        } else {
            path.to_string()
        }
    }

    #[test]
    fn conversation_parking_follows_the_deployment_on_a_whole_model_only() {
        let load = |settings: Value| {
            LoadRequest::from_json(&json!({"model_path": abs("/m/x.gguf"), "settings": settings}))
                .unwrap()
        };
        let parked = load(
            json!({"conversation_cache_mib": 8192, "conversation_cache_slots": 6, "lazy_load": true}),
        );
        assert_eq!(
            conversation_cache_args(&parked),
            [
                "--conversation-cache-mib",
                "8192",
                "--conversation-cache-slots",
                "6"
            ]
        );
        // Strata's rules never see them
        assert!(!parked.settings.contains_key("conversation_cache_mib"));
        assert!(!parked.settings.contains_key("conversation_cache_slots"));
        assert!(parked.settings.contains_key("lazy_load"));
        assert_eq!(
            conversation_cache_args(&load(json!({"conversation_cache_mib": 4096}))),
            ["--conversation-cache-mib", "4096"]
        );
        assert!(conversation_cache_args(&load(json!({"conversation_cache_slots": 6}))).is_empty());
        let mut stage = parked.clone();
        stage.link = Link::from_json(&json!({})).unwrap();
        assert!(stage.link.is_some());
        assert!(conversation_cache_args(&stage).is_empty());
    }

    #[test]
    fn a_load_request_is_read_with_safe_defaults() {
        let request = LoadRequest::from_json(&json!({
            "model_path": abs("/models/Q-IQ3_XXS-00001-of-00002.gguf"),
            "model_label": "qwen3.8-flash-next",
            "n_ctx": 65536,
            "gpus": [0, 1, 99],
            "max_sessions": 40,
            "kv": "q4_0",
            "settings": {"kv_cache": "k8v4", "fit_max_tokens": true}
        }))
        .unwrap();
        assert_eq!(request.context, 65536);
        assert_eq!(request.gpus, vec![0, 1]);
        assert_eq!(request.sessions, 8);
        // the deployment's kv_cache, not the node's llama.cpp cache type; Strata's rules do not see it
        assert_eq!(request.kv, "k8v4");
        assert!(!request.settings.contains_key("kv_cache"));
        assert!(request.settings.contains_key("fit_max_tokens"));
        let plain =
            LoadRequest::from_json(&json!({"model_path": abs("/m/x.gguf"), "kv": "q4_0"})).unwrap();
        assert_eq!(plain.model_label, "x");
        assert_eq!(plain.context, DEFAULT_CONTEXT);
        assert_eq!(plain.kv, "int8");
        assert!(LoadRequest::from_json(&json!({"model_path": "relative.gguf"})).is_err());
        // the prefill/decode role: both is no role, an unknown one is refused
        let role = |role: &str| {
            LoadRequest::from_json(&json!({"model_path": abs("/m/x.gguf"), "role": role}))
        };
        assert_eq!(role("prefill").unwrap().role.as_deref(), Some("prefill"));
        assert_eq!(role("both").unwrap().role, None);
        assert_eq!(role("shared").unwrap().role.as_deref(), Some("shared"));
        assert!(role("decode").is_err());
        let threshold = LoadRequest::from_json(
            &json!({"model_path": abs("/m/x.gguf"), "role": "prefill", "prefill_min_tokens": 2048}),
        )
        .unwrap();
        assert_eq!(threshold.prefill_min_tokens, Some(2048));
        assert!(role("other").is_err());
        assert!(LoadRequest::from_json(
            &json!({"model_path": abs("/m/x.gguf"), "mmproj_path": "rel.gguf"})
        )
        .is_err());
        assert!(LoadRequest::from_json(
            &json!({"model_path": abs("/m/x.gguf"), "mmproj_path": "/no/such/mmproj.gguf"})
        )
        .is_err());
        assert!(LoadRequest::from_json(&json!({})).is_err());
    }

    #[test]
    fn the_upstream_is_only_given_while_ready() {
        let mut snapshot = Snapshot {
            phase: Phase::Loading,
            detail: None,
            runtime: None,
            runtime_hip: None,
            runtime_version: None,
            runtime_error: None,
            request: None,
            context: None,
            port: Some(1234),
            link_port: None,
            link_token: None,
            api_key: "k".into(),
            busy: false,
            in_flight: 0,
            since: Instant::now(),
            log: PathBuf::from("/dev/null"),
            tunable: None,
            tuned: None,
            tuning: None,
            tune_last: None,
        };
        assert_eq!(snapshot.upstream_json()["status"], "starting");
        snapshot.phase = Phase::Ready;
        assert_eq!(snapshot.upstream_json()["port"], 1234);
        assert_eq!(snapshot.status_json()["earlier_stage"], false);
        assert!(snapshot.status_json().to_string().find("\"k\"").is_none());
        assert_eq!(snapshot.service()["kind"], "inference");
        assert_eq!(snapshot.service()["status"], "waiting");
        assert_eq!(snapshot.service()["stages"], true);
        assert_eq!(
            snapshot.service()["stage_ranges"][0],
            gguf::STRATA_ARCHITECTURE
        );
        assert_eq!(
            snapshot.service()["stage_ranges"][1],
            gguf::DEEPSEEK41_ARCHITECTURE
        );
        assert_eq!(
            snapshot.service()["stage_ranges"][2],
            gguf::QWEN36_ARCHITECTURE
        );
        assert_eq!(snapshot.service()["vision"], true);
        assert_eq!(snapshot.service()["pom_settings"][1], "hidden_state_dtype");
        snapshot.port = None;
        snapshot.link_port = Some(4321);
        assert_eq!(snapshot.upstream_json()["status"], "error");
        // An earlier stage has no Strata app for the screen to open.
        assert_eq!(snapshot.status_json()["earlier_stage"], true);
        assert_eq!(snapshot.link_json()["port"], 4321);
        assert!(snapshot.link_json().get("token").is_none());
        snapshot.phase = Phase::Loading;
        snapshot.link_token = Some("s".repeat(32));
        assert_eq!(snapshot.link_json()["status"], "starting");
        assert_eq!(snapshot.link_json()["token"], "s".repeat(32));
    }

    #[test]
    fn a_node_with_only_amd_cards_runs_the_hip_runtime() {
        let amd = |ordinal: u32| json!({"vendor": "amd", "ordinal": ordinal, "index": ordinal + 1});
        let nvidia = json!({"vendor": "nvidia", "ordinal": 0, "index": 0});
        let both = LoadRequest::from_json(&json!({
            "model_path": abs("/m/x.gguf"), "gpus": [0], "gpu_devices": [nvidia, amd(0)]
        }))
        .unwrap();
        assert_eq!(both.backend(), runtime::Backend::Main);
        assert_eq!(both.backend_gpus(), &[0]);
        let radeon = LoadRequest::from_json(&json!({
            "model_path": abs("/m/x.gguf"), "gpus": [], "gpu_devices": [amd(0), amd(1)]
        }))
        .unwrap();
        assert_eq!(radeon.backend(), runtime::Backend::Hip);
        assert_eq!(radeon.backend_gpus(), &[0, 1]);
        let none = LoadRequest::from_json(&json!({"model_path": abs("/m/x.gguf")})).unwrap();
        assert_eq!(none.backend(), runtime::Backend::Main);
    }

    /// A range of the whole Flash-Next model becomes its stage; a slice file, another family or a range past the
    /// last layer is refused. The whole model's pack stays the plain one.
    #[test]
    fn a_range_of_the_whole_model_becomes_its_stage() {
        let whole = |architecture: &str| gguf::Model {
            architecture: architecture.into(),
            shards: vec![
                PathBuf::from("/m/a-00001-of-00002.gguf"),
                PathBuf::from("/m/a-00002-of-00002.gguf"),
            ],
            ple_shard: None,
            layers: 48,
            stage: None,
            range: false,
        };
        let mut model = whole(gguf::STRATA_ARCHITECTURE);
        apply_range(&mut model, 24, 47).unwrap();
        assert_eq!(
            model.stage,
            Some(gguf::Stage {
                start: 24,
                end: 47,
                total: 48
            })
        );
        assert!(model.range && model.stage.unwrap().last() && !model.stage.unwrap().first());
        assert!(
            !pack_needs_compat_bf16(&model),
            "a range shares the whole model's pack"
        );

        assert!(apply_range(&mut whole(gguf::STRATA_ARCHITECTURE), 40, 48).is_err());
        // Qwen3.6 splits too (strata-q36 --stage-layers); its 48 layers bound the range like any other.
        let mut qwen36 = whole(gguf::QWEN36_ARCHITECTURE);
        apply_range(&mut qwen36, 0, 23).unwrap();
        assert!(qwen36.range && qwen36.stage.unwrap().first() && !qwen36.stage.unwrap().last());
        assert!(apply_range(&mut whole(gguf::QWEN36_ARCHITECTURE), 30, 48).is_err());
        let mut deepseek = whole(gguf::DEEPSEEK41_ARCHITECTURE);
        apply_range(&mut deepseek, 14, 19).unwrap();
        assert!(
            deepseek.range && !deepseek.stage.unwrap().first() && !deepseek.stage.unwrap().last()
        );
        assert_eq!(
            range_pack_dir(PathBuf::from("/b/packs/m-1a2b"), &deepseek),
            PathBuf::from("/b/packs/m-1a2b-L14-19"),
            "a DeepSeek-V4.1 range has a pack of its own"
        );
        assert_eq!(
            range_pack_dir(PathBuf::from("/b/packs/m-1a2b"), &model),
            PathBuf::from("/b/packs/m-1a2b"),
            "a Flash-Next range shares the whole model's pack"
        );
        let mut slice = whole(gguf::STRATA_ARCHITECTURE);
        slice.stage = Some(gguf::Stage {
            start: 0,
            end: 23,
            total: 48,
        });
        assert!(apply_range(&mut slice, 0, 23).is_err());

        let request = LoadRequest::from_json(&json!({
            "model_path": abs("/m/x.gguf"), "range": {"start_layer": 0, "end_layer": 23}
        }))
        .unwrap();
        assert_eq!(request.range, Some((0, 23)));
        assert!(LoadRequest::from_json(&json!({
            "model_path": abs("/m/x.gguf"), "range": {"start_layer": 9, "end_layer": 3}
        }))
        .is_err());
    }

    #[test]
    fn deepseek41_uses_the_chosen_drafter_on_the_stage_with_the_head_only() {
        let slice = PathBuf::from("/m/cd91.gguf");
        let model = |stage: Option<gguf::Stage>| gguf::Model {
            architecture: gguf::DEEPSEEK41_ARCHITECTURE.into(),
            shards: vec![slice.clone()],
            ple_shard: None,
            layers: 40,
            stage,
            range: false,
        };
        let chosen = PathBuf::from("/d/dspark.gguf");
        let last = gguf::Stage {
            start: 20,
            end: 39,
            total: 40,
        };
        let first = gguf::Stage {
            start: 0,
            end: 19,
            total: 40,
        };
        assert_eq!(
            deepseek41_drafter(&model(Some(last)), Some(&chosen)),
            Some(chosen.as_path())
        );
        assert_eq!(
            deepseek41_drafter(&model(None), Some(&chosen)),
            Some(chosen.as_path())
        );
        assert_eq!(deepseek41_drafter(&model(Some(first)), Some(&chosen)), None);
        assert_eq!(deepseek41_drafter(&model(Some(last)), None), None);
    }

    #[test]
    fn the_drafter_choice_is_read_and_checked() {
        let file = std::env::temp_dir().join(format!("pom-dspark-{}.gguf", std::process::id()));
        std::fs::write(&file, b"x").unwrap();
        let ok = LoadRequest::from_json(
            &json!({"model_path": abs("/m/x.gguf"), "mtp_draft_path": file}),
        )
        .unwrap();
        assert_eq!(ok.mtp_draft_path.as_deref(), Some(file.as_path()));
        assert_eq!(
            LoadRequest::from_json(&json!({"model_path": abs("/m/x.gguf")}))
                .unwrap()
                .mtp_draft_path,
            None
        );
        assert!(LoadRequest::from_json(
            &json!({"model_path": abs("/m/x.gguf"), "mtp_draft_path": "rel.gguf"})
        )
        .is_err());
        assert!(LoadRequest::from_json(
            &json!({"model_path": abs("/m/x.gguf"), "mtp_draft_path": "/no/such.gguf"})
        )
        .is_err());
        let _ = std::fs::remove_file(file);
    }

    #[test]
    fn deepseek41_pack_names_the_drafter_and_the_constants_its_gguf_lacks() {
        let args = deepseek41_pack_args(
            &[PathBuf::from("/m/a.gguf")],
            Path::new("/p"),
            Some(Path::new("/d/dspark.gguf")),
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            args[args.len() - 6..],
            [
                "--dspark-gguf",
                "/d/dspark.gguf",
                "--dspark-noise-token",
                "128799",
                "--dspark-markov-rank",
                "256",
            ]
        );
    }

    #[test]
    fn a_pack_is_made_again_for_another_drafter() {
        let pack = std::env::temp_dir().join(format!("pom-ds41-pack-{}", std::process::id()));
        std::fs::create_dir_all(pack.join("tokenizer")).unwrap();
        std::fs::write(pack.join("ds4.txt"), b"x").unwrap();
        std::fs::write(pack.join("tokenizer/vocab.json"), b"{}").unwrap();
        std::fs::write(
            pack.join("tensors.txt"),
            "file 0 a.gguf\nt layers.0.x F32 0 0 4 1\n",
        )
        .unwrap();
        let chosen = PathBuf::from("/d/dspark-q8.gguf");
        let other = PathBuf::from("/d/dspark-bf16.gguf");
        assert!(deepseek41_pack_ready(&pack, None));
        assert!(!deepseek41_pack_ready(&pack, Some(&chosen)));
        std::fs::write(
            pack.join("tensors.txt"),
            "file 0 a.gguf\nfile 1 ../d/dspark-q8.gguf\nt mtp.0.main_proj.weight F32 1 0 4 1\n",
        )
        .unwrap();
        assert!(deepseek41_pack_ready(&pack, Some(&chosen)));
        assert!(!deepseek41_pack_ready(&pack, Some(&other)));
        assert!(
            deepseek41_pack_ready(&pack, None),
            "the engine leaves the drafter out with --dspark none"
        );
        let _ = std::fs::remove_dir_all(pack);
    }

    #[test]
    fn deepseek41_turns_the_drafter_on_or_leaves_it_out() {
        let on = deepseek41_engine_args(Path::new("/p"), 8192, None, true);
        assert_eq!(on[on.len() - 2..], ["--dspark", "on"]);
        let off = deepseek41_engine_args(Path::new("/p"), 8192, None, false);
        assert_eq!(off[off.len() - 2..], ["--dspark", "none"]);
    }

    #[test]
    fn only_qwen36_is_held_to_the_first_card() {
        assert_eq!(config_gpu(&[], None), None);
        assert_eq!(
            config_gpu(&[1], Some(gguf::QWEN36_ARCHITECTURE)),
            Some(json!(1))
        );
        assert_eq!(
            config_gpu(&[0, 1], Some(gguf::QWEN36_ARCHITECTURE)),
            Some(json!(0))
        );
        assert_eq!(config_gpu(&[0, 1], None), Some(json!([0, 1])));
        assert_eq!(
            config_gpu(&[0, 1], Some(gguf::DEEPSEEK41_ARCHITECTURE)),
            Some(json!([0, 1]))
        );
    }

    #[test]
    fn only_the_qwen_pack_tool_takes_the_bf16_compatibility_flag() {
        let stage = gguf::Stage {
            start: 20,
            end: 39,
            total: 40,
        };
        let model = |architecture: &str, shards: usize, stage: Option<gguf::Stage>| gguf::Model {
            architecture: architecture.into(),
            shards: vec![PathBuf::from("/m/a.gguf"); shards],
            ple_shard: None,
            layers: 40,
            stage,
            range: false,
        };
        assert!(pack_needs_compat_bf16(&model(
            gguf::STRATA_ARCHITECTURE,
            1,
            Some(stage)
        )));
        assert!(pack_needs_compat_bf16(&model(
            gguf::STRATA_ARCHITECTURE,
            3,
            None
        )));
        assert!(!pack_needs_compat_bf16(&model(
            gguf::STRATA_ARCHITECTURE,
            2,
            None
        )));
        assert!(!pack_needs_compat_bf16(&model(
            gguf::DEEPSEEK41_ARCHITECTURE,
            1,
            Some(stage)
        )));
        assert!(!pack_needs_compat_bf16(&model(
            gguf::DEEPSEEK41_ARCHITECTURE,
            6,
            None
        )));
        assert!(!pack_needs_compat_bf16(&model(
            gguf::QWEN36_ARCHITECTURE,
            3,
            None
        )));
    }

    #[test]
    fn a_deepseek41_range_packs_only_its_layers() {
        let shards = vec![PathBuf::from("/m/IQ2/a-00001-of-00002.gguf")];
        let range = gguf::Stage {
            start: 8,
            end: 13,
            total: 40,
        };
        let args = deepseek41_pack_args(&shards, Path::new("/p"), None, Some(range), None).unwrap();
        assert_eq!(args[args.len() - 2..], ["--layers", "8-13"]);
    }

    #[test]
    fn deepseek41_packs_with_its_own_tool_from_the_model_folder() {
        let shards = vec![
            PathBuf::from("/m/IQ2/a-00001-of-00002.gguf"),
            PathBuf::from("/m/IQ2/a-00002-of-00002.gguf"),
        ];
        assert_eq!(
            deepseek41_pack_args(&shards, Path::new("/p"), None, None, None).unwrap(),
            [
                "--model",
                "/m/IQ2",
                "--out",
                "/p",
                "--shards",
                "a-00001-of-00002.gguf",
                "a-00002-of-00002.gguf",
            ]
        );
    }

    #[test]
    fn deepseek_coder_passes_the_separate_engram_and_range() {
        let shards = vec![PathBuf::from("/m/IQ2/Coder-00001-of-00006.gguf")];
        let table = Path::new("/m/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf");
        let range = gguf::Stage {
            start: 20,
            end: 39,
            total: 40,
        };
        let args =
            deepseek41_pack_args(&shards, Path::new("/p"), None, Some(range), Some(table)).unwrap();
        assert_eq!(
            args[6..],
            [
                "--engram",
                "/m/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf",
                "--layers",
                "20-39"
            ]
        );
    }

    #[test]
    fn deepseek41_starts_from_the_pack_and_links_to_the_earlier_stage() {
        assert_eq!(
            deepseek41_engine_args(Path::new("/p"), 8192, Some(4100), false),
            [
                "--pack",
                "/p",
                "--max-context",
                "8192",
                "--stage-prev",
                "127.0.0.1:4100",
                "--dspark",
                "none",
            ]
        );
        assert_eq!(
            deepseek41_engine_args(Path::new("/p"), 8192, None, false),
            ["--pack", "/p", "--max-context", "8192", "--dspark", "none"]
        );
    }

    /// An earlier stage runs the engine alone: the deployment's VRAM reserve reaches it in the engine's own name.
    #[test]
    fn an_earlier_stage_takes_the_vram_reserve_in_its_engine_s_name() {
        let settings = json!({"vram_reserve_mib": 500, "reasoning_effort": "none"});
        let settings = settings.as_object().unwrap();
        assert_eq!(vram_reserve_args(settings, true), ["--reserve-mib", "500"]);
        assert_eq!(
            vram_reserve_args(settings, false),
            ["--vram-reserve-mib", "500"]
        );
        let none = json!({"reasoning_effort": "none"});
        assert!(vram_reserve_args(none.as_object().unwrap(), true).is_empty());
    }

    #[test]
    fn a_stage_link_is_read_and_checked() {
        let token = "t".repeat(32);
        let request = LoadRequest::from_json(&json!({
            "model_path": abs("/m/tail.gguf"),
            "link": {"token": token, "prev_port": 4100, "max_inflight": 4}
        }))
        .unwrap();
        let link = request.link.unwrap();
        assert_eq!(link.prev_port, Some(4100));
        assert_eq!(link.max_inflight, Some(4));
        assert_eq!(link.token.as_deref(), Some(token.as_str()));
        let first = LoadRequest::from_json(&json!({"model_path": abs("/m/head.gguf"), "link": {}}))
            .unwrap()
            .link
            .unwrap();
        assert_eq!((first.token, first.prev_port), (None, None));
        for bad in [
            json!({"token": "short"}),
            json!({"token": token, "prev_port": 0}),
            json!({"token": token, "prev_port": 4100, "max_inflight": 0}),
        ] {
            assert!(
                LoadRequest::from_json(&json!({"model_path": abs("/m/x.gguf"), "link": bad}))
                    .is_err()
            );
        }
        assert!(
            LoadRequest::from_json(&json!({"model_path": abs("/m/x.gguf")}))
                .unwrap()
                .link
                .is_none()
        );
    }
}
