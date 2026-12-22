//! Transkripsi lokal dengan whisper.cpp lewat whisper-rs (fitur `whisper`).

use std::path::Path;

use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use crate::transcribe::{Transcriber, TranscriptSegment, segment_from_centis};
use crate::{Error, Result};

/// Transcriber berbasis model ggml Whisper.
pub struct WhisperTranscriber {
    ctx: WhisperContext,
    language: Option<String>,
    id: crate::cache::ModelId,
}

fn err(e: impl std::fmt::Display) -> Error {
    Error::Transcription(e.to_string())
}

impl WhisperTranscriber {
    /// Muat model ggml dari `model_path`. `language` misalnya `"id"`, atau `None` untuk deteksi otomatis.
    pub fn new(model_path: &Path, language: Option<&str>) -> Result<Self> {
        Self::with_gpu(model_path, language, true)
    }

    /// Seperti [`Self::new`]; `use_gpu` `false` memaksa CPU pada build dengan
    /// fitur GPU (`whisper-cuda`, `whisper-metal`, `whisper-vulkan`, `whisper-hipblas`).
    /// Tanpa fitur GPU, Whisper selalu di CPU.
    pub fn with_gpu(model_path: &Path, language: Option<&str>, use_gpu: bool) -> Result<Self> {
        if !model_path.is_file() {
            return Err(Error::NotFound(model_path.to_path_buf()));
        }
        if let Some(lang) = language
            && (lang.is_empty() || lang.contains('\0') || whisper_rs::get_lang_id(lang).is_none())
        {
            return Err(Error::InvalidOption(format!(
                "bahasa Whisper tidak dikenal: {lang:?} (contoh: id, en)"
            )));
        }
        // Tanpa backend log, kait ini membungkam log whisper.cpp/GGML di stderr.
        whisper_rs::install_logging_hooks();
        let mut params = WhisperContextParameters::default();
        params.use_gpu(use_gpu && crate::gpu::whisper_gpu_backend().is_some());
        let ctx = WhisperContext::new_with_params(model_path, params).map_err(err)?;
        // Bahasa dan cara decoding ikut id cache: keduanya mengubah transkrip.
        let kind = format!("whisper:1:{}:beam{BEAM_SIZE}", language.unwrap_or("auto"));
        Ok(Self {
            ctx,
            language: language.map(str::to_string),
            id: crate::cache::ModelId::new(kind, &[model_path]),
        })
    }
}

/// Lebar beam decoding.
pub const BEAM_SIZE: i32 = 5;

/// Cara decoding: beam search [`BEAM_SIZE`] seperti bawaan CLI whisper.cpp.
/// Greedy pada rekaman rapat asli terjebak mengulang satu kalimat dengan cap
/// waktu tiap 1 s.
pub fn sampling_strategy() -> SamplingStrategy {
    SamplingStrategy::BeamSearch {
        beam_size: BEAM_SIZE,
        patience: -1.0,
    }
}

impl Transcriber for WhisperTranscriber {
    fn cache_id(&self) -> Option<String> {
        self.id.get()
    }

    fn transcribe(&self, pcm16k: &[f32]) -> Result<Vec<TranscriptSegment>> {
        let mut state = self.ctx.create_state().map_err(err)?;
        let mut params = FullParams::new(sampling_strategy());
        params.set_language(Some(self.language.as_deref().unwrap_or("auto")));
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        params.set_n_threads(threads.min(8) as i32);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_special(false);
        params.set_print_timestamps(false);
        params.set_suppress_blank(true);
        state.full(params, pcm16k).map_err(err)?;
        let mut out = Vec::new();
        for seg in state.as_iter() {
            let text = seg.to_str_lossy().map_err(err)?;
            out.extend(segment_from_centis(
                seg.start_timestamp(),
                seg.end_timestamp(),
                &text,
            ));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoding_is_beam_search_of_five() {
        // Greedy pada rekaman rapat asli mengulang satu kalimat 9 kali dengan
        // cap waktu tiap 1 s; beam 5 (bawaan CLI whisper.cpp) tidak.
        assert!(matches!(
            sampling_strategy(),
            SamplingStrategy::BeamSearch { beam_size: 5, .. }
        ));
    }

    #[test]
    fn missing_model_is_not_found() {
        let err = WhisperTranscriber::new(Path::new("/tidak/ada/ggml-base.bin"), Some("id"))
            .err()
            .unwrap();
        assert!(matches!(err, crate::Error::NotFound(_)), "{err:?}");
    }

    #[test]
    fn unknown_language_is_rejected_before_loading_the_model() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("palsu.bin");
        std::fs::write(&p, b"bukan model").unwrap();
        for bad in ["xx", "indonesia", "i\0d", ""] {
            let err = WhisperTranscriber::new(&p, Some(bad)).err().unwrap();
            assert!(
                matches!(err, crate::Error::InvalidOption(_)),
                "{bad:?}: {err:?}"
            );
        }
    }

    #[test]
    fn invalid_model_file_is_an_error_not_a_crash() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("palsu.bin");
        std::fs::write(&p, b"bukan model").unwrap();
        assert!(WhisperTranscriber::new(&p, None).is_err());
    }
}
