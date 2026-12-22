//! Fase 1 bridge video ke token.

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
