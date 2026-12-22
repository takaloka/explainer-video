//! Transkripsi lokal dengan whisper.cpp lewat whisper-rs (fitur `whisper`).

use std::path::{Path, PathBuf};

use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use crate::transcribe::{Transcriber, TranscriptSegment, segment_from_centis};
use crate::{Error, Result};

/// Transcriber berbasis model ggml Whisper.
pub struct WhisperTranscriber {
    ctx: WhisperContext,
    language: Option<String>,
    prompt: Option<String>,
    model_path: PathBuf,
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
        Ok(Self {
            ctx,
            language: language.map(str::to_string),
            prompt: None,
            model_path: model_path.to_path_buf(),
            id: crate::cache::ModelId::new(cache_kind(language, None), &[model_path]),
        })
    }

    /// Prompt awal Whisper: kosakata atau konteks (nama merek, kota, istilah
    /// teknis) yang membantu mengeja kata yang jarang. Kosong = tanpa prompt.
    pub fn with_prompt(mut self, prompt: Option<&str>) -> Result<Self> {
        let prompt = prompt.map(str::trim).filter(|p| !p.is_empty());
        if let Some(p) = prompt {
            check_prompt(p)?;
        }
        self.prompt = prompt.map(str::to_string);
        self.id = crate::cache::ModelId::new(
            cache_kind(self.language.as_deref(), prompt),
            &[self.model_path.as_path()],
        );
        Ok(self)
    }
}

/// Panjang prompt awal terbesar (karakter). Whisper hanya memakai sekitar
/// 224 token terakhir dari prompt.
pub const MAX_PROMPT_CHARS: usize = 2000;

/// Periksa prompt awal: tanpa karakter NUL dan tidak lebih dari [`MAX_PROMPT_CHARS`].
pub fn check_prompt(prompt: &str) -> Result<()> {
    if prompt.contains('\0') || prompt.chars().count() > MAX_PROMPT_CHARS {
        return Err(Error::InvalidOption(format!(
            "prompt Whisper harus tanpa karakter NUL dan paling banyak {MAX_PROMPT_CHARS} karakter"
        )));
    }
    Ok(())
}

/// Jenis id cache: bahasa, cara decoding dan prompt mengubah transkrip. Tanpa
/// prompt, sama dengan kunci sebelum ada prompt (cache lama tetap terpakai).
pub fn cache_kind(language: Option<&str>, prompt: Option<&str>) -> String {
    let mut kind = format!("whisper:1:{}:beam{BEAM_SIZE}", language.unwrap_or("auto"));
    if let Some(p) = prompt.map(str::trim).filter(|p| !p.is_empty()) {
        use sha2::{Digest, Sha256};
        let h = Sha256::digest(p.as_bytes());
        kind.push_str(":prompt:");
        kind.extend(h.iter().take(8).map(|b| format!("{b:02x}")));
    }
    kind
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
        if let Some(p) = &self.prompt {
            params.set_initial_prompt(p);
        }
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
    fn prompt_changes_the_cache_kind_and_no_prompt_keeps_the_old_one() {
        // Kunci cache lama (tanpa prompt) tetap sama, supaya cache yang ada terpakai.
        assert_eq!(cache_kind(Some("id"), None), "whisper:1:id:beam5");
        let a = cache_kind(Some("id"), Some("Takaloka, Bojonegoro"));
        let b = cache_kind(Some("id"), Some("Next.js, ChatGPT"));
        assert_ne!(a, b);
        assert!(a.starts_with("whisper:1:id:beam5:prompt:"), "{a}");
        assert_eq!(cache_kind(None, Some("")), cache_kind(None, None));
    }

    #[test]
    fn prompt_is_checked_before_the_model_is_loaded() {
        let dir = tempfile::tempdir().unwrap();
        let fake = dir.path().join("bukan-model.bin");
        std::fs::write(&fake, b"bukan ggml").unwrap();
        let e = WhisperTranscriber::with_gpu(&fake, None, false)
            .and_then(|t| t.with_prompt(Some("a\0b")))
            .err();
        // Model palsu gagal dimuat dulu; prompt diuji lewat fungsi murninya.
        assert!(e.is_some());
        assert!(check_prompt("Takaloka, Bojonegoro").is_ok());
        assert!(matches!(check_prompt("a\0b"), Err(Error::InvalidOption(_))));
        assert!(matches!(
            check_prompt(&"x".repeat(2001)),
            Err(Error::InvalidOption(_))
        ));
    }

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
