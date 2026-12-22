use std::path::PathBuf;

/// Semua kesalahan pustaka.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("program `{tool}` tidak ditemukan di PATH; pasang dulu (misalnya FFmpeg)")]
    ToolMissing { tool: String },
    #[error("perintah gagal (kode {code:?}): {cmd}\n{stderr}")]
    CommandFailed {
        cmd: String,
        code: Option<i32>,
        stderr: String,
    },
    #[error("gagal membaca hasil: {0}")]
    Parse(String),
    #[error("JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("opsi tidak valid: {0}")]
    InvalidOption(String),
    #[error("transkripsi gagal: {0}")]
    Transcription(String),
    #[error("tidak ada jalur video di {0}")]
    NoVideoStream(PathBuf),
    #[error("model ONNX: {0}")]
    Model(String),
    #[error("file tidak ditemukan: {0}")]
    NotFound(PathBuf),
    #[error("API model: {0}")]
    Api(String),
}

pub type Result<T> = std::result::Result<T, Error>;
