//! ONNX Runtime yang dimuat saat berjalan (fitur `onnx`).

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::{Error, Result};

/// Path pustaka yang sudah dimuat; ONNX Runtime hanya dimuat sekali per proses.
static LOADED: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Perangkat untuk sesi yang dibuka sesudahnya.
static DEVICE: Mutex<crate::gpu::OnnxDevice> = Mutex::new(crate::gpu::OnnxDevice::Cpu);

/// Pilih perangkat untuk model ONNX yang dimuat sesudah ini. Execution
/// provider yang tidak tersedia dilewati diam-diam (jatuh ke CPU); lihat
/// [`device_report`].
pub fn set_device(device: crate::gpu::OnnxDevice) {
    *DEVICE.lock().unwrap_or_else(|e| e.into_inner()) = device;
}

pub fn device() -> crate::gpu::OnnxDevice {
    *DEVICE.lock().unwrap_or_else(|e| e.into_inner())
}

fn dispatch(name: &str) -> Option<ort::ep::ExecutionProviderDispatch> {
    use ort::ep::ExecutionProvider;
    let (ep, available): (ort::ep::ExecutionProviderDispatch, bool) = match name {
        "CUDA" => {
            let e = ort::ep::CUDA::default();
            let a = e.is_available().unwrap_or(false);
            (e.build(), a)
        }
        "TensorRT" => {
            let e = ort::ep::TensorRT::default();
            let a = e.is_available().unwrap_or(false);
            (e.build(), a)
        }
        "CoreML" => {
            let e = ort::ep::CoreML::default();
            let a = e.is_available().unwrap_or(false);
            (e.build(), a)
        }
        "DirectML" => {
            let e = ort::ep::DirectML::default();
            let a = e.is_available().unwrap_or(false);
            (e.build(), a)
        }
        _ => return None,
    };
    available.then(|| ep.fail_silently())
}

/// Execution provider yang dipakai untuk `device` dengan ONNX Runtime yang
/// sudah dimuat: yang pertama tersedia dari [`crate::gpu::OnnxDevice::providers`], atau `CPU`.
pub fn effective_provider(device: crate::gpu::OnnxDevice) -> &'static str {
    device
        .providers()
        .iter()
        .copied()
        .find(|p| dispatch(p).is_some())
        .unwrap_or("CPU")
}

/// Kalimat untuk pengguna: perangkat yang diminta dan yang dipakai.
pub fn device_report(device: crate::gpu::OnnxDevice) -> String {
    let used = effective_provider(device);
    match (device, used) {
        (crate::gpu::OnnxDevice::Cpu, _) => "ONNX di CPU".to_string(),
        (_, "CPU") => format!(
            "ONNX di CPU ({} tidak tersedia di ONNX Runtime ini)",
            device.providers().join(", ")
        ),
        (_, p) => format!("ONNX di {p} (CPU bila GPU atau drivernya tidak berfungsi)"),
    }
}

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
    let eps: Vec<_> = device()
        .providers()
        .iter()
        .filter_map(|p| dispatch(p))
        .collect();
    let mut builder = ort::session::Session::builder().map_err(|e| model_err(&ctx, e))?;
    if !eps.is_empty() {
        builder = builder
            .with_execution_providers(eps)
            .map_err(|e| model_err(&ctx, e))?;
    }
    builder
        .commit_from_file(model)
        .map_err(|e| model_err(&ctx, e))
}
