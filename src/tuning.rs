//! Per-machine engine tuning (the Tuning tab).
//!
//! Some Strata engine settings depend on the PC more than on the model: the
//! share of missed experts copied over PCIe, the CPU expert threads, how the
//! VRAM expert tier follows the conversation and the draft confidence floor.
//! Strata measures them with `tools/calibrate.py` (setup's `--calibrate`);
//! its defaults were measured on a Ryzen 5 7600 with an RTX 5070.
//!
//! A calibration is valid for one machine (CPU, RAM, the cards the load runs
//! on) and one model with its context and images setting, the key Strata's own
//! setup uses (`setup.py`, `hardware_key`): the context's KV cache and the
//! image encoder take VRAM from the expert cache. The entries live in
//! `<plugin dir>/tuning.json` on this machine; a whole-model Flash-Next load
//! whose key has one gets its values on the engine's command line
//! (`Engine::serve`). The deployment never carries them.

use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// The tuning file, beside the plugin's runtime and packs.
pub const FILE: &str = "tuning.json";
/// The calibration job's progress, written by the wrapper.
pub const PROGRESS: &str = "run/tune-progress.json";
/// The calibration job's result, written by the wrapper when it ends.
pub const RESULT: &str = "run/tune-result.json";
/// The calibration job's input: the engine config it measures.
pub const CONFIG: &str = "run/tune-config.json";
/// The wrapper the plugin writes next to the job (Strata's sources stay untouched).
pub const WRAPPER: &str = "run/pom_strata_tune.py";
pub const WRAPPER_SOURCE: &str = include_str!("tune.py");

/// One file, written by the manager thread (a calibration ends) and the RPC
/// (an edit, a removal).
static LOCK: Mutex<()> = Mutex::new(());

/// A setting the Tuning tab shows and edits, and `calibrate.py` measures.
pub struct Property {
    pub flag: &'static str,
    pub kind: &'static str,
    pub min: f64,
    pub max: f64,
    pub en: (&'static str, &'static str),
    pub pt: (&'static str, &'static str),
}

pub const PROPERTIES: &[Property] = &[
    Property {
        flag: "--pcie-frac",
        kind: "number",
        min: 0.0,
        max: 1.0,
        en: (
            "PCIe share",
            "Share of the experts missing from VRAM copied to the GPU over PCIe instead of computed by the CPU. A fast link and a slow CPU want more.",
        ),
        pt: (
            "Fração PCIe",
            "Parte dos experts que faltam na VRAM copiada para a GPU pela PCIe em vez de calculada pela CPU. Link rápido e CPU lenta pedem mais.",
        ),
    },
    Property {
        flag: "--pool-workers",
        kind: "integer",
        min: 1.0,
        max: 256.0,
        en: (
            "CPU expert threads",
            "CPU threads that compute experts. Every core is not always fastest.",
        ),
        pt: (
            "Threads de experts na CPU",
            "Threads da CPU que calculam experts. Usar todos os núcleos nem sempre é o mais rápido.",
        ),
    },
    Property {
        flag: "--adapt-every",
        kind: "integer",
        min: 0.0,
        max: 1000.0,
        en: (
            "Expert tier: every",
            "How often (in verify windows) the VRAM expert tier follows the conversation. 0 freezes it.",
        ),
        pt: (
            "Cache de experts: a cada",
            "Com que frequência (em janelas de verificação) o cache de experts na VRAM acompanha a conversa. 0 congela.",
        ),
    },
    Property {
        flag: "--adapt-swaps",
        kind: "integer",
        min: 0.0,
        max: 4096.0,
        en: (
            "Expert tier: swaps",
            "Experts swapped into VRAM each time. A CPU that reads missed experts slowly (DDR4 dual channel, DDR3) gains from more.",
        ),
        pt: (
            "Cache de experts: trocas",
            "Experts trocados na VRAM a cada vez. CPU que lê experts devagar (DDR4 dual channel, DDR3) ganha com mais.",
        ),
    },
    Property {
        flag: "--adapt-decay",
        kind: "number",
        min: 0.0,
        max: 1.0,
        en: (
            "Expert tier: decay",
            "How fast the tier forgets the experts used earlier (closer to 1 remembers longer).",
        ),
        pt: (
            "Cache de experts: decaimento",
            "Quão rápido o cache esquece os experts usados antes (mais perto de 1 lembra por mais tempo).",
        ),
    },
    Property {
        flag: "--spec-min-p",
        kind: "number",
        min: 0.0,
        max: 1.0,
        en: (
            "Draft confidence",
            "How sure the draft layer must be to add another guess to a verify window (default 0.5).",
        ),
        pt: (
            "Confiança do rascunho",
            "Quão segura a camada de rascunho precisa estar para propor mais um token na janela (padrão 0.5).",
        ),
    },
];

/// The properties for the screen.
pub fn properties_json() -> Value {
    Value::Array(
        PROPERTIES
            .iter()
            .map(|p| {
                json!({
                    "flag": p.flag,
                    "kind": p.kind,
                    "min": p.min,
                    "max": p.max,
                    "label": {"en": p.en.0, "pt-BR": p.pt.0},
                    "description": {"en": p.en.1, "pt-BR": p.pt.1},
                })
            })
            .collect(),
    )
}

/// What a calibration is valid for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Target {
    pub model: String,
    pub context: u32,
    pub gpus: Vec<u32>,
    pub vision: bool,
}

impl Target {
    /// The store key: this machine's CPU and RAM, the cards, the model file, its context and images setting.
    pub fn key(&self) -> String {
        self.key_on(&machine())
    }

    fn key_on(&self, machine: &str) -> String {
        let gpus = if self.gpus.is_empty() {
            "all".to_owned()
        } else {
            self.gpus
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",")
        };
        format!(
            "{machine}|gpu {gpus}|{}|{}|{}",
            self.model,
            self.context,
            if self.vision { "images" } else { "text" }
        )
    }
}

/// The CPU model and the RAM, as `setup.py` keys them.
pub fn machine() -> String {
    let cpu = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|text| {
            text.lines()
                .find(|line| line.starts_with("model name"))
                .and_then(|line| line.split_once(':'))
                .map(|(_, name)| name.trim().to_owned())
        })
        .unwrap_or_else(|| "cpu".into());
    let ram = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|text| {
            text.lines()
                .find(|line| line.starts_with("MemTotal:"))
                .and_then(|line| line.split_whitespace().nth(1))
                .and_then(|kib| kib.parse::<u64>().ok())
        })
        .map(|kib| (kib as f64 / 1_048_576.0).round() as u64)
        .unwrap_or(0);
    format!("{cpu}|{ram}GB")
}

fn path(base: &Path) -> PathBuf {
    base.join(FILE)
}

fn read(base: &Path) -> Map<String, Value> {
    std::fs::read(path(base))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .and_then(|value| value.get("entries").and_then(Value::as_object).cloned())
        .unwrap_or_default()
}

fn write(base: &Path, entries: &Map<String, Value>) -> Result<(), String> {
    let body = serde_json::to_vec_pretty(&json!({"entries": entries})).unwrap_or_default();
    let tmp = base.join(format!("{FILE}.tmp"));
    std::fs::write(&tmp, body)
        .and_then(|_| std::fs::rename(&tmp, path(base)))
        .map_err(|error| format!("cannot write the tuning file: {error}"))
}

/// Every entry, keyed.
pub fn entries(base: &Path) -> Map<String, Value> {
    let _guard = LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    read(base)
}

/// The entry for this key, if any.
pub fn lookup(base: &Path, key: &str) -> Option<Value> {
    entries(base).get(key).cloned()
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Checks the values of an edit or a calibration: known flags, numbers in range. Empty means the engine's default.
pub fn validate(settings: &Map<String, Value>) -> Result<Map<String, Value>, String> {
    let mut out = Map::new();
    for (flag, value) in settings {
        let property = PROPERTIES
            .iter()
            .find(|p| p.flag == flag)
            .ok_or_else(|| format!("{flag} is not a tuning setting"))?;
        let text = match value {
            Value::Null => continue,
            Value::String(text) if text.trim().is_empty() => continue,
            Value::String(text) => text.trim().to_owned(),
            Value::Number(number) => number.to_string(),
            _ => return Err(format!("{flag}: not a number")),
        };
        let number: f64 = text
            .parse()
            .map_err(|_| format!("{flag}: {text} is not a number"))?;
        if !(property.min..=property.max).contains(&number) {
            return Err(format!(
                "{flag}: {text} is outside {}-{}",
                property.min, property.max
            ));
        }
        if property.kind == "integer" && number.fract() != 0.0 {
            return Err(format!("{flag}: {text} is not a whole number"));
        }
        out.insert(flag.clone(), Value::String(text));
    }
    Ok(out)
}

/// Saves an entry: a calibration's result (`source` "calibrated", with its report) or an edit ("manual").
pub fn save(
    base: &Path,
    key: &str,
    target: Option<&Target>,
    settings: Map<String, Value>,
    env: Map<String, Value>,
    source: &str,
    report: Option<Value>,
) -> Result<(), String> {
    let settings = validate(&settings)?;
    let _guard = LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut entries = read(base);
    let mut entry = entries
        .get(key)
        .cloned()
        .unwrap_or_else(|| json!({}))
        .as_object()
        .cloned()
        .unwrap_or_default();
    if let Some(target) = target {
        entry.insert("model".into(), json!(target.model));
        entry.insert("context".into(), json!(target.context));
        entry.insert("gpus".into(), json!(target.gpus));
        entry.insert("vision".into(), json!(target.vision));
    } else if entry.is_empty() {
        return Err("no calibration to edit for this key".into());
    }
    entry.insert("settings".into(), Value::Object(settings));
    entry.insert("env".into(), Value::Object(env));
    entry.insert("source".into(), json!(source));
    entry.insert("updated_at".into(), json!(now()));
    if let Some(report) = report {
        entry.insert("report".into(), report);
    }
    entries.insert(key.to_owned(), Value::Object(entry));
    write(base, &entries)
}

pub fn remove(base: &Path, key: &str) -> Result<(), String> {
    let _guard = LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut entries = read(base);
    entries.remove(key);
    write(base, &entries)
}

/// `args` with every tuning flag removed: what a calibration measures from.
pub fn strip(args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut skip = false;
    for arg in args {
        if skip {
            skip = false;
            continue;
        }
        if PROPERTIES.iter().any(|p| p.flag == arg) {
            skip = true;
            continue;
        }
        out.push(arg.clone());
    }
    out
}

/// `args` with an entry's values: a flag already there takes the value, a new one is added.
pub fn apply(args: &[String], entry: &Value) -> Vec<String> {
    let mut out = args.to_vec();
    let Some(settings) = entry.get("settings").and_then(Value::as_object) else {
        return out;
    };
    for property in PROPERTIES {
        let Some(value) = settings.get(property.flag).and_then(Value::as_str) else {
            continue;
        };
        match out.iter().position(|arg| arg == property.flag) {
            Some(at) if at + 1 < out.len() => out[at + 1] = value.to_owned(),
            _ => {
                out.push(property.flag.to_owned());
                out.push(value.to_owned());
            }
        }
    }
    out
}

/// The engine variables an entry sets (Strata's calibration may choose some, on AMD).
pub fn env(entry: &Value) -> Map<String, Value> {
    entry
        .get("env")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn the_key_names_the_machine_the_cards_the_model_and_its_context() {
        let target = Target {
            model: "flash.gguf".into(),
            context: 40000,
            gpus: vec![0],
            vision: false,
        };
        assert_eq!(
            target.key_on("Ryzen|96GB"),
            "Ryzen|96GB|gpu 0|flash.gguf|40000|text"
        );
        let other = Target {
            context: 131072,
            ..target.clone()
        };
        assert_ne!(target.key_on("m"), other.key_on("m"));
    }

    #[test]
    fn an_entry_replaces_or_adds_its_flags() {
        let entry = json!({"settings": {"--spec-min-p": "0.7", "--pcie-frac": "0.35"}});
        let out = apply(&args(&["--pack", "p", "--spec-min-p", "0.5"]), &entry);
        assert_eq!(
            out,
            args(&["--pack", "p", "--spec-min-p", "0.7", "--pcie-frac", "0.35"])
        );
    }

    #[test]
    fn a_calibration_measures_without_earlier_values() {
        let out = strip(&args(&[
            "--pack",
            "p",
            "--pcie-frac",
            "0.2",
            "--spec-min-p",
            "0.5",
            "--mtp",
            "m",
        ]));
        assert_eq!(out, args(&["--pack", "p", "--mtp", "m"]));
    }

    #[test]
    fn values_are_checked() {
        let mut ok = Map::new();
        ok.insert("--pcie-frac".into(), json!("0.55"));
        ok.insert("--pool-workers".into(), json!(6));
        ok.insert("--adapt-swaps".into(), json!(""));
        let checked = validate(&ok).unwrap();
        assert_eq!(checked.len(), 2);
        assert_eq!(checked["--pool-workers"], json!("6"));
        for (flag, value) in [
            ("--pcie-frac", json!("1.5")),
            ("--pool-workers", json!("2.5")),
            ("--threads", json!("4")),
            ("--adapt-decay", json!("x")),
        ] {
            let mut bad = Map::new();
            bad.insert(flag.into(), value);
            assert!(validate(&bad).is_err(), "{flag}");
        }
    }

    #[test]
    fn entries_are_saved_edited_and_removed() {
        let dir = std::env::temp_dir().join(format!("strata-tuning-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let target = Target {
            model: "m.gguf".into(),
            context: 40000,
            gpus: vec![0],
            vision: false,
        };
        let mut settings = Map::new();
        settings.insert("--pcie-frac".into(), json!("0.35"));
        save(
            &dir,
            "k",
            Some(&target),
            settings,
            Map::new(),
            "calibrated",
            Some(json!({"a": 1})),
        )
        .unwrap();
        let mut edit = Map::new();
        edit.insert("--adapt-swaps".into(), json!("160"));
        save(&dir, "k", None, edit, Map::new(), "manual", None).unwrap();
        let entry = lookup(&dir, "k").unwrap();
        assert_eq!(entry["model"], "m.gguf");
        assert_eq!(entry["source"], "manual");
        assert_eq!(entry["settings"], json!({"--adapt-swaps": "160"}));
        assert_eq!(entry["report"], json!({"a": 1}));
        assert!(save(&dir, "none", None, Map::new(), Map::new(), "manual", None).is_err());
        remove(&dir, "k").unwrap();
        assert!(lookup(&dir, "k").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
