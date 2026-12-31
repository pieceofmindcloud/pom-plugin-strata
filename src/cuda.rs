//! Which CUDA this node's NVIDIA driver runs.
//!
//! The CUDA 13 engine needs driver 580 or newer. Older drivers (528 and newer
//! on Windows, 525 on Linux; a rented machine's vGPU driver often cannot be
//! updated) run the CUDA 12 engine: every driver of the 12 line runs a program
//! built with any CUDA 12. The driver itself is asked, through its own library,
//! so nothing has to be started (`nvidia-smi` may not run inside the plugin's
//! sandbox).

/// The CUDA version the driver supports, as CUDA numbers it (13.0 is 13000),
/// or `None` without an NVIDIA driver.
pub fn driver_version() -> Option<i32> {
    #[cfg(not(target_os = "macos"))]
    unsafe {
        #[cfg(windows)]
        let library: libloading::Library = {
            use libloading::os::windows::{Library, LOAD_LIBRARY_SEARCH_SYSTEM32};
            Library::load_with_flags("nvcuda.dll", LOAD_LIBRARY_SEARCH_SYSTEM32)
                .ok()?
                .into()
        };
        #[cfg(unix)]
        let library = libloading::Library::new("libcuda.so.1").ok()?;
        let mut version = 0i32;
        let status = {
            // answers without cuInit, so no GPU context is made in this process
            let get: libloading::Symbol<unsafe extern "system" fn(*mut i32) -> i32> =
                library.get(b"cuDriverGetVersion\0").ok()?;
            get(&mut version)
        };
        // the driver keeps threads and exit handlers of its own: never unloaded
        std::mem::forget(library);
        (status == 0 && version > 0).then_some(version)
    }
    #[cfg(target_os = "macos")]
    None
}

/// The CUDA a load uses, from what the driver supports and the operator's
/// `STRATA_CUDA` (`12` or `13`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Choice {
    Cuda13,
    Cuda12,
    /// The driver is older than CUDA 12.
    TooOld,
}

pub fn choose(driver: Option<i32>, asked: Option<&str>) -> Choice {
    match (asked.map(str::trim), driver) {
        (Some("12"), _) => Choice::Cuda12,
        (Some("13"), _) => Choice::Cuda13,
        // no driver found: the engine's own message says what is wrong
        (_, None) => Choice::Cuda13,
        (_, Some(version)) if version >= 13000 => Choice::Cuda13,
        (_, Some(version)) if version >= 12000 => Choice::Cuda12,
        _ => Choice::TooOld,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_driver_decides_the_cuda_and_the_operator_may_override() {
        assert_eq!(choose(Some(13020), None), Choice::Cuda13);
        assert_eq!(choose(Some(13000), Some("")), Choice::Cuda13);
        assert_eq!(choose(Some(12040), None), Choice::Cuda12);
        assert_eq!(choose(Some(12000), None), Choice::Cuda12);
        assert_eq!(choose(Some(11080), None), Choice::TooOld);
        assert_eq!(choose(None, None), Choice::Cuda13);
        assert_eq!(choose(Some(13020), Some("12")), Choice::Cuda12);
        assert_eq!(choose(Some(12040), Some(" 13 ")), Choice::Cuda13);
    }

    #[test]
    fn asking_the_driver_never_fails() {
        if let Some(version) = driver_version() {
            assert!(version >= 1000, "{version}");
        }
    }
}
