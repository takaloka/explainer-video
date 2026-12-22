//! Pustaka bridge video ke token: ubah satu file video menjadi timeline
//! (`timeline.json`), frame kunci terpilih, dan payload siap kirim untuk
//! Claude atau Gemini.
//!
//! Butuh `ffmpeg` dan `ffprobe` di `PATH`. Fitur opsional: `whisper`
//! (transkrip lokal; `whisper-cuda`, `whisper-metal`, `whisper-vulkan`,
//! `whisper-hipblas` untuk GPU), `onnx` (Silero VAD, wajah, CAM++, PP-OCR lewat
//! ONNX Runtime yang dimuat saat berjalan), `ocr` (ocrs).
//!
//! ```no_run
//! use std::path::Path;
//! use vbridge_core::cache::Cache;
//! use vbridge_core::pack::{PackOptions, Target, build_claude_request_budget, phase1_equivalent_budget};
//! use vbridge_core::pipeline::{AnalyzeOptions, Engines, analyze_with};
//!
//! # fn main() -> vbridge_core::Result<()> {
//! let cache = Cache::open(Path::new("cache"))?;
//! let opts = AnalyzeOptions { adaptive: true, ..AnalyzeOptions::default() };
//! let engines = Engines { cache: Some(&cache), ..Engines::default() };
//! let analysis = analyze_with(Path::new("video.mp4"), Path::new("hasil"), &opts, &engines)?;
//!
//! let pack = PackOptions {
//!     model: "<id-model>".into(),
//!     prompt: "Apa yang terjadi di menit pertama?".into(),
//!     target: Target::Claude,
//!     ..PackOptions::default()
//! };
//! let budget = phase1_equivalent_budget(&analysis.timeline, &pack);
//! let (body, stats) =
//!     build_claude_request_budget(&analysis.timeline, Path::new("hasil"), &pack, budget)?;
//! println!("{} gambar, badan {} byte", stats.images, body.to_string().len());
//! # Ok(())
//! # }
//! ```

mod adaptive;
pub mod answer;
pub mod audio;
pub mod budget;
pub mod cache;
pub mod camera;
pub mod cmd;
pub mod diarize;
pub mod error;
pub mod faces;
pub mod fbank;
pub mod frames;
pub mod gpu;
pub mod longform;
pub mod motion;
pub mod ocr;
#[cfg(feature = "ocr")]
pub mod ocrs_reader;
#[cfg(feature = "onnx")]
pub mod onnx;
pub mod pack;
pub mod pipeline;
pub mod ppocr;
pub mod probe;
pub mod profile;
pub mod sampler;
pub mod shots;
#[cfg(feature = "onnx")]
pub mod silero;
#[cfg(feature = "onnx")]
pub mod speaker_onnx;
pub mod timeline;
pub mod transcribe;
pub mod vad;
pub mod visual;
#[cfg(feature = "whisper")]
pub mod whisper;

pub use error::{Error, Result};
