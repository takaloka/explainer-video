//! Fase 1 bridge video ke token.

pub mod audio;
pub mod cmd;
pub mod error;
pub mod frames;
pub mod probe;
pub mod shots;
pub mod transcribe;
#[cfg(feature = "whisper")]
pub mod whisper;

pub use error::{Error, Result};
