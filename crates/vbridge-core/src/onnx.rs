//! ONNX Runtime yang dimuat saat berjalan (fitur `onnx`).

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::{Error, Result};

/// Path pustaka yang sudah dimuat; ONNX Runtime hanya dimuat sekali per proses.
static LOADED: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Muat pustaka ONNX Runtime sekali untuk seluruh proses.
///
/// `lib` adalah path `libonnxruntime.so` / `.dylib` / `onnxruntime.dll`;
/// tanpa itu dipakai variabel lingkungan `ORT_DYLIB_PATH`. Panggilan berikutnya
/// setelah berhasil tidak memuat ulang.
pub fn init_runtime(lib: Option<&Path>) -> Result<()> {
    let path = match lib {
        Some(p) => p.to_path_buf(),
        None => match std::env::var_os("ORT_DYLIB_PATH") {
            Some(v) if !v.is_empty() => PathBuf::from(v),
            _ => {
                return Err(Error::Model(
                    "pustaka ONNX Runtime belum ditentukan: isi --onnxruntime atau ORT_DYLIB_PATH"
                        .into(),
                ));
            }
        },
    };
    // Path yang salah selalu galat, juga bila runtime sudah dimuat sebelumnya.
    if !path.is_file() {
        return Err(Error::Model(format!(
            "pustaka ONNX Runtime tidak ditemukan: {}",
            path.display()
        )));
    }
    let mut loaded = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    if loaded.is_some() {
        return Ok(());
    }
    ort::init_from(&path)
        .map_err(|e| model_err(&format!("gagal memuat {}", path.display()), e))?
        .commit();
    *loaded = Some(path);
    Ok(())
}

/// Ubah galat `ort` menjadi [`Error::Model`].
pub(crate) fn model_err(context: &str, e: impl std::fmt::Display) -> Error {
    Error::Model(format!("{context}: {e}"))
}

/// Buka sesi model; galat menyebut path model.
pub(crate) fn open_session(model: &Path) -> Result<ort::session::Session> {
    if !model.is_file() {
        return Err(Error::Model(format!(
            "file model tidak ditemukan: {}",
            model.display()
        )));
    }
    if LOADED.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
        init_runtime(None)?;
    }
    let ctx = format!("gagal membuka model {}", model.display());
    ort::session::Session::builder()
        .map_err(|e| model_err(&ctx, e))?
        .commit_from_file(model)
        .map_err(|e| model_err(&ctx, e))
}
