//! Where the Strata runtime (engine, server, pack tools, Python packages)
//! lives on this node.
//!
//! The plugin library never embeds it: the engine alone is hundreds of
//! megabytes. Three sources, first match wins:
//!
//! 1. `STRATA_RUNTIME_DIR` in the environment of the POM node - an explicit
//!    directory, for an operator who built it by hand.
//! 2. `build/runtime` of the source this library was compiled from, when it
//!    exists. That is the development flow: `scripts/build-runtime.sh` on the
//!    host, then the POM's local rebuild, which compiles the mounted source;
//!    the node reads the runtime straight from the mount.
//! 3. The release asset pinned at build time (`STRATA_RUNTIME_URL`, size and
//!    SHA-256), downloaded once into the plugin directory and verified before
//!    it is unpacked.
//!
//! One runtime per GPU backend. The main one is the platform's: CUDA for
//! NVIDIA cards on Linux and Windows, Metal on an Apple Silicon Mac. That CUDA is
//! 13; an NVIDIA driver too old for it (before 580) gets the CUDA 12 runtime -
//! `STRATA_RUNTIME_CUDA12_DIR`, `build/cuda12/runtime`,
//! `STRATA_RUNTIME_CUDA12_URL` - which `nvidia` picks (`crate::cuda`). On Linux
//! there is also HIP for AMD cards - `STRATA_RUNTIME_HIP_DIR`,
//! `build/runtime-hip`, `STRATA_RUNTIME_HIP_URL` - which carries the ROCm
//! libraries the engine needs in its `lib/` (a POM node has none). A process
//! runs one backend.
//!
//! The layout is the same on every platform (`scripts/build-runtime*.sh`):
//! programs carry the platform's executable suffix (`exe`), and the macOS and
//! Windows runtimes carry their own Python in `python/` (`python`), where a
//! Linux POM node image already has one.

use sha2::{Digest, Sha256};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

include!(concat!(env!("OUT_DIR"), "/runtime_release.rs"));

/// The GPU backend a runtime's engine was built for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// The platform's own: CUDA on Linux and Windows, Metal on macOS.
    Main,
    /// NVIDIA cards whose driver is older than CUDA 13.
    Cuda12,
    /// AMD cards on Linux.
    Hip,
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Backend::Main if cfg!(target_os = "macos") => "metal",
            Backend::Main => "cuda",
            Backend::Cuda12 => "cuda12",
            Backend::Hip => "hip",
        }
    }

    fn release(self) -> (&'static str, &'static str, u64) {
        match self {
            Backend::Main => (RUNTIME_URL, RUNTIME_SHA256, RUNTIME_SIZE),
            Backend::Cuda12 => (
                RUNTIME_CUDA12_URL,
                RUNTIME_CUDA12_SHA256,
                RUNTIME_CUDA12_SIZE,
            ),
            Backend::Hip => (RUNTIME_HIP_URL, RUNTIME_HIP_SHA256, RUNTIME_HIP_SIZE),
        }
    }
}

/// The runtime this node's NVIDIA cards run on (a Mac's own on macOS): CUDA 13,
/// or CUDA 12 when that is what the driver supports. `Err` says why no engine
/// can run.
pub fn nvidia() -> Result<Backend, String> {
    if cfg!(target_os = "macos") {
        return Ok(Backend::Main);
    }
    let driver = crate::cuda::driver_version();
    let asked = std::env::var("STRATA_CUDA").ok();
    match crate::cuda::choose(driver, asked.as_deref()) {
        crate::cuda::Choice::Cuda13 => Ok(Backend::Main),
        crate::cuda::Choice::Cuda12 => Ok(Backend::Cuda12),
        crate::cuda::Choice::TooOld => Err(
            "this node's NVIDIA driver is too old for Strata: update it to 528 or newer on \
             Windows, 525 or newer on Linux (580 or newer for the CUDA 13 engine)"
                .into(),
        ),
    }
}

/// What a usable runtime directory must contain.
pub fn is_runtime(dir: &Path) -> bool {
    dir.join("RUNTIME.json").is_file()
        && exe(dir, "engine/strata").is_file()
        && dir.join("pom_strata_server.py").is_file()
        && dir.join("strata/serve/server.py").is_file()
}

/// A program of the runtime, with the platform's executable suffix (`.exe` on Windows).
pub fn exe(runtime: &Path, name: &str) -> PathBuf {
    runtime.join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

/// The Python the runtime carries (macOS and Windows), when it carries one.
pub fn python(runtime: &Path) -> Option<PathBuf> {
    let path = if cfg!(windows) {
        runtime.join("python/python.exe")
    } else {
        runtime.join("python/bin/python3")
    };
    path.is_file().then_some(path)
}

pub fn version_of(dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(dir.join("RUNTIME.json")).ok()?;
    let meta: serde_json::Value = serde_json::from_str(&text).ok()?;
    let commit = meta["strata_commit"].as_str().unwrap_or_default();
    let version = meta["runtime_version"].as_str().unwrap_or_default();
    Some(match (version.is_empty(), commit.len() >= 7) {
        (false, _) => version.to_owned(),
        (true, true) => format!("strata {}", &commit[..7]),
        _ => "local".to_owned(),
    })
}

/// A runtime that needs no download, when there is one.
pub fn local_runtime(backend: Backend) -> Option<PathBuf> {
    let (variable, dev) = match backend {
        Backend::Main => ("STRATA_RUNTIME_DIR", DEV_RUNTIME_DIR),
        Backend::Cuda12 => ("STRATA_RUNTIME_CUDA12_DIR", DEV_RUNTIME_CUDA12_DIR),
        Backend::Hip => ("STRATA_RUNTIME_HIP_DIR", DEV_RUNTIME_HIP_DIR),
    };
    if let Some(dir) = std::env::var_os(variable).map(PathBuf::from) {
        return is_runtime(&dir).then_some(dir);
    }
    let dev = PathBuf::from(dev);
    is_runtime(&dev).then_some(dev)
}

/// The directory a pinned release is unpacked into.
pub fn installed_dir(base: &Path, backend: Backend) -> Option<PathBuf> {
    let (_, sha, _) = backend.release();
    (!sha.is_empty()).then(|| base.join("runtime").join(&sha[..16]).join("runtime"))
}

pub fn has_release(backend: Backend) -> bool {
    !backend.release().0.is_empty()
}

/// The window the Linux archives are compressed with (`zstd --long=31`,
/// `scripts/build-runtime.sh`): the engines repeat each other's cuBLAS more
/// than a gigabyte apart. Decompressing takes that much memory for a moment.
const ZSTD_WINDOW_LOG: u32 = 31;

/// Reads a runtime archive's tar, whichever way it was compressed: zstd or
/// gzip, told apart by the first bytes.
fn decompressor(mut file: std::fs::File) -> std::io::Result<Box<dyn Read>> {
    let mut magic = Vec::new();
    std::io::Read::by_ref(&mut file)
        .take(4)
        .read_to_end(&mut magic)?;
    file.seek(SeekFrom::Start(0))?;
    if magic == [0x28, 0xb5, 0x2f, 0xfd] {
        let mut decoder = zstd::stream::read::Decoder::new(file)?;
        decoder.window_log_max(ZSTD_WINDOW_LOG)?;
        return Ok(Box::new(decoder));
    }
    Ok(Box::new(flate2::read::GzDecoder::new(file)))
}

/// Downloads, verifies and unpacks the pinned runtime. `progress` gets the
/// bytes read so far and the expected total.
pub fn install(
    base: &Path,
    backend: Backend,
    progress: &dyn Fn(u64, u64),
) -> Result<PathBuf, String> {
    let (url, sha, size) = backend.release();
    let target = installed_dir(base, backend).ok_or("this build pins no Strata runtime")?;
    if is_runtime(&target) {
        return Ok(target);
    }
    let holder = target.parent().ok_or("bad runtime directory")?;
    std::fs::create_dir_all(holder).map_err(|error| error.to_string())?;
    let archive = holder.join("runtime.part");
    let response = ureq::get(url)
        .call()
        .map_err(|error| format!("download failed: {error}"))?;
    let mut reader = response.into_reader().take(size + 1);
    let mut file = std::fs::File::create(&archive).map_err(|error| error.to_string())?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    let mut read_total = 0u64;
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|error| error.to_string())?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        std::io::Write::write_all(&mut file, &buffer[..read]).map_err(|error| error.to_string())?;
        read_total += read as u64;
        progress(read_total, size);
    }
    drop(file);
    let digest = format!("{:x}", hasher.finalize());
    if read_total != size || digest != sha {
        let _ = std::fs::remove_file(&archive);
        return Err("the downloaded runtime does not match the pinned size and SHA-256".into());
    }
    let unpacked = holder.join("unpacking");
    let _ = std::fs::remove_dir_all(&unpacked);
    std::fs::create_dir_all(&unpacked).map_err(|error| error.to_string())?;
    let file = std::fs::File::open(&archive).map_err(|error| error.to_string())?;
    let mut tar = tar::Archive::new(decompressor(file).map_err(|error| error.to_string())?);
    tar.set_preserve_permissions(true);
    for entry in tar.entries().map_err(|error| error.to_string())? {
        let mut entry = entry.map_err(|error| error.to_string())?;
        // `unpack_in` refuses paths that leave the directory.
        if !entry
            .unpack_in(&unpacked)
            .map_err(|error| error.to_string())?
        {
            return Err("the runtime archive has an unsafe path".into());
        }
    }
    let _ = std::fs::remove_file(&archive);
    let _ = std::fs::remove_dir_all(&target);
    std::fs::rename(unpacked.join("runtime"), &target).map_err(|error| error.to_string())?;
    let _ = std::fs::remove_dir_all(&unpacked);
    if is_runtime(&target) {
        Ok(target)
    } else {
        Err("the runtime archive is incomplete".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tar_with(name: &str, content: &[u8]) -> Vec<u8> {
        let mut builder = tar::Builder::new(Vec::new());
        let mut header = tar::Header::new_gnu();
        header.set_size(content.len() as u64);
        header.set_mode(0o755);
        header.set_cksum();
        builder.append_data(&mut header, name, content).unwrap();
        builder.into_inner().unwrap()
    }

    fn read_back(compressed: &[u8], label: &str) -> Vec<u8> {
        let path = std::env::temp_dir().join(format!(
            "pom-strata-decompressor-{}-{label}",
            std::process::id()
        ));
        std::fs::write(&path, compressed).unwrap();
        let mut tar = Vec::new();
        let result = decompressor(std::fs::File::open(&path).unwrap())
            .and_then(|mut reader| reader.read_to_end(&mut tar));
        let _ = std::fs::remove_file(&path);
        result.unwrap();
        tar
    }

    #[test]
    fn archives_unpack_from_gzip_and_from_zstd_with_the_long_window() {
        let tar = tar_with("runtime/RUNTIME.json", b"{}");
        let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        std::io::Write::write_all(&mut gzip, &tar).unwrap();
        assert_eq!(read_back(&gzip.finish().unwrap(), "gz"), tar);

        let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), 1).unwrap();
        encoder.window_log(ZSTD_WINDOW_LOG).unwrap();
        std::io::Write::write_all(&mut encoder, &tar).unwrap();
        assert_eq!(read_back(&encoder.finish().unwrap(), "zst"), tar);
    }
}
