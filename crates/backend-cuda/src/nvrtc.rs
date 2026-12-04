//! CUDA C++ to SASS through NVRTC, cached on disk. The 580 driver (CUDA
//! 13.0) cannot JIT the PTX NVRTC 13.4 writes, so only cubins are built,
//! cached and handed out: anything else is refused.
//! A cubin is kept under a key of its source and compile options, NVRTC's
//! version and the card's architecture, so a changed source, toolkit or card
//! builds again and an unchanged one never does.

use std::ffi::{CStr, CString, c_char, c_int};
use std::path::{Path, PathBuf};
use std::ptr::null;
use std::sync::atomic::{AtomicU64, Ordering};

use cudarc::nvrtc::sys;
use sha2::{Digest, Sha256};

/// A cubin is an ELF image; PTX is text.
pub const ELF: &[u8] = b"\x7fELF";

#[derive(Debug, thiserror::Error)]
pub enum NvrtcError {
    #[error("NVRTC {what}: {result:?}")]
    Call {
        what: &'static str,
        result: sys::nvrtcResult,
    },
    #[error("NVRTC could not compile {name} for {arch}:\n{log}")]
    Compile {
        name: String,
        arch: String,
        log: String,
    },
    #[error("{name} for {arch} is not a cubin; PTX is never loaded")]
    NotCubin { name: String, arch: String },
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
}

/// The architecture NVRTC compiles for, from a compute capability.
pub fn arch((major, minor): (i32, i32)) -> String {
    format!("sm_{major}{minor}")
}

/// The compute capabilities this NVRTC compiles for, lowest first.
#[allow(unsafe_code)]
pub fn supported() -> Result<Vec<(i32, i32)>, NvrtcError> {
    let mut n: c_int = 0;
    // SAFETY: NVRTC writes one int through a valid pointer.
    call(
        unsafe { sys::nvrtcGetNumSupportedArchs(&mut n) },
        "supported architectures",
    )?;
    let mut archs = vec![0 as c_int; usize::try_from(n).unwrap_or(0)];
    // SAFETY: the buffer is as long as the count NVRTC gave.
    call(
        unsafe { sys::nvrtcGetSupportedArchs(archs.as_mut_ptr()) },
        "supported architectures",
    )?;
    let mut caps: Vec<(i32, i32)> = archs.into_iter().map(|a| (a / 10, a % 10)).collect();
    caps.sort_unstable();
    Ok(caps)
}

pub trait Compiler {
    fn version(&self) -> Result<(i32, i32), NvrtcError>;
    /// What `compile` passes besides the architecture; part of the cache key.
    fn options(&self) -> Vec<String> {
        Vec::new()
    }
    fn compile(&self, src: &str, name: &str, arch: &str) -> Result<Vec<u8>, NvrtcError>;
}

/// NVRTC itself, loaded with the CUDA libraries.
pub struct Nvrtc {
    /// The CUDA headers the kernels include (cuda_fp16.h, cuda_fp8.h).
    pub include: PathBuf,
}

fn call(result: sys::nvrtcResult, what: &'static str) -> Result<(), NvrtcError> {
    if result == sys::nvrtcResult::NVRTC_SUCCESS {
        Ok(())
    } else {
        Err(NvrtcError::Call { what, result })
    }
}

#[allow(unsafe_code)]
impl Compiler for Nvrtc {
    fn version(&self) -> Result<(i32, i32), NvrtcError> {
        let (mut major, mut minor) = (0, 0);
        // SAFETY: NVRTC writes two ints through valid pointers.
        call(
            unsafe { sys::nvrtcVersion(&mut major, &mut minor) },
            "version",
        )?;
        Ok((major, minor))
    }

    fn options(&self) -> Vec<String> {
        vec![
            "--std=c++17".into(),
            format!("--include-path={}", self.include.display()),
            "-default-device".into(),
            // cuda_fp8.hpp's own use of the deprecated double4 (CUDA 13.4).
            "--diag-suppress=1444".into(),
        ]
    }

    fn compile(&self, src: &str, name: &str, arch: &str) -> Result<Vec<u8>, NvrtcError> {
        let text = |s: &str| CString::new(s).expect("no NUL in kernel sources or options");
        let (src_c, name_c) = (text(src), text(name));
        let opts: Vec<CString> = std::iter::once(format!("--gpu-architecture={arch}"))
            .chain(self.options())
            .map(|o| text(&o))
            .collect();
        let ptrs: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();
        let mut prog = std::ptr::null_mut();
        // SAFETY: every pointer is to a NUL-terminated string that outlives
        // the calls, the log and cubin buffers are as large as NVRTC said,
        // and the program is destroyed on every path after it is created.
        unsafe {
            call(
                sys::nvrtcCreateProgram(
                    &mut prog,
                    src_c.as_ptr(),
                    name_c.as_ptr(),
                    0,
                    null(),
                    null(),
                ),
                "create",
            )?;
            let compiled = sys::nvrtcCompileProgram(prog, ptrs.len() as c_int, ptrs.as_ptr());
            let mut n = 0usize;
            let log = (|| {
                call(sys::nvrtcGetProgramLogSize(prog, &mut n), "log size")?;
                let mut log = vec![0 as c_char; n.max(1)];
                call(sys::nvrtcGetProgramLog(prog, log.as_mut_ptr()), "log")?;
                Ok::<_, NvrtcError>(CStr::from_ptr(log.as_ptr()).to_string_lossy().into_owned())
            })();
            let cubin = (|| {
                let log = log?;
                if compiled != sys::nvrtcResult::NVRTC_SUCCESS {
                    return Err(NvrtcError::Compile {
                        name: name.to_owned(),
                        arch: arch.to_owned(),
                        log,
                    });
                }
                call(sys::nvrtcGetCUBINSize(prog, &mut n), "cubin size")?;
                let mut cubin = vec![0u8; n];
                call(sys::nvrtcGetCUBIN(prog, cubin.as_mut_ptr().cast()), "cubin")?;
                Ok(cubin)
            })();
            let destroyed = call(sys::nvrtcDestroyProgram(&mut prog), "destroy");
            let cubin = cubin?;
            destroyed?;
            Ok(cubin)
        }
    }
}

/// Cubins on disk, in the cache volume.
pub struct Cache {
    dir: PathBuf,
}

static TEMP: AtomicU64 = AtomicU64::new(0);

impl Cache {
    pub fn new(dir: impl AsRef<Path>) -> Self {
        Self {
            dir: dir.as_ref().to_path_buf(),
        }
    }

    /// `src` as a cubin for `arch`: the cached one for this source, options,
    /// NVRTC and architecture, or a new build, kept for next time.
    pub fn cubin(
        &self,
        nvrtc: &dyn Compiler,
        src: &str,
        name: &str,
        arch: &str,
    ) -> Result<Vec<u8>, NvrtcError> {
        let (major, minor) = nvrtc.version()?;
        let mut key = Sha256::new();
        for part in nvrtc.options().iter().map(String::as_str).chain([src]) {
            key.update((part.len() as u64).to_le_bytes());
            key.update(part.as_bytes());
        }
        let hex: String = key.finalize()[..8]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let stem = Path::new(name)
            .file_stem()
            .map_or("kernels".into(), |s| s.to_string_lossy());
        let path = self
            .dir
            .join(format!("{stem}-{arch}-nvrtc{major}.{minor}-{hex}.cubin"));
        let io = |path: &Path| {
            let path = path.to_path_buf();
            move |source| NvrtcError::Io { path, source }
        };
        match std::fs::read(&path) {
            // An entry that is not a cubin (a partial or foreign file) is built again.
            Ok(bytes) if bytes.starts_with(ELF) => return Ok(bytes),
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(io(&path)(e)),
        }
        let cubin = nvrtc.compile(src, name, arch)?;
        if !cubin.starts_with(ELF) {
            return Err(NvrtcError::NotCubin {
                name: name.to_owned(),
                arch: arch.to_owned(),
            });
        }
        std::fs::create_dir_all(&self.dir).map_err(io(&self.dir))?;
        // Written whole, then renamed, so a reader never sees half a cubin.
        let temp = self.dir.join(format!(
            ".{stem}-{}-{}.part",
            std::process::id(),
            TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&temp, &cubin).map_err(io(&temp))?;
        std::fs::rename(&temp, &path).map_err(io(&path))?;
        Ok(cubin)
    }
}

#[cfg(test)]
mod tests;
