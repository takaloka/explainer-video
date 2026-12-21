//! Transkripsi di balik trait, supaya bisa diganti (Whisper, layanan lain, palsu untuk tes).

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::audio::{SILENCE_DBFS, peak_dbfs};

/// Satu potongan ucapan bercap waktu (detik dari awal file).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptSegment {
    #[serde(serialize_with = "crate::timeline::ser::r3")]
    pub start_s: f64,
    #[serde(serialize_with = "crate::timeline::ser::r3")]
    pub end_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
    pub text: String,
}

/// Mesin transkripsi. Masukan: PCM f32 16 kHz mono yang dimulai di detik 0 file.
pub trait Transcriber: Send + Sync {
    fn transcribe(&self, pcm16k: &[f32]) -> Result<Vec<TranscriptSegment>>;
}

/// Ubah satu segmen Whisper (cap waktu centidetik) menjadi [`TranscriptSegment`].
/// Teks kosong atau hanya spasi dibuang.
pub fn segment_from_centis(t0: i64, t1: i64, text: &str) -> Option<TranscriptSegment> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let start_s = t0 as f64 / 100.0;
    Some(TranscriptSegment {
        start_s,
        end_s: (t1 as f64 / 100.0).max(start_s),
        speaker: None,
        text: text.to_string(),
    })
}

/// Transkripsi hanya bila audio tidak hening, supaya Whisper tidak mengarang teks.
pub fn transcribe_if_audible(
    pcm16k: &[f32],
    transcriber: &dyn Transcriber,
) -> Result<Vec<TranscriptSegment>> {
    if peak_dbfs(pcm16k) < SILENCE_DBFS {
        return Ok(Vec::new());
    }
    transcriber.transcribe(pcm16k)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Counting(AtomicUsize);

    impl Transcriber for Counting {
        fn transcribe(&self, _pcm: &[f32]) -> Result<Vec<TranscriptSegment>> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(vec![TranscriptSegment {
                start_s: 0.0,
                end_s: 1.0,
                speaker: None,
                text: "halo".into(),
            }])
        }
    }

    #[test]
    fn silent_audio_skips_transcriber() {
        let t = Counting(AtomicUsize::new(0));
        let out = transcribe_if_audible(&[0.0001; 16_000], &t).unwrap();
        assert!(out.is_empty());
        assert_eq!(t.0.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn audible_audio_calls_transcriber_once() {
        let t = Counting(AtomicUsize::new(0));
        let out = transcribe_if_audible(&[0.3; 16_000], &t).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(t.0.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn centiseconds_become_seconds_and_text_is_trimmed() {
        let s = segment_from_centis(9650, 10320, "  Bojonegoro itu kota sungai. ").unwrap();
        assert_eq!((s.start_s, s.end_s), (96.5, 103.2));
        assert_eq!(s.text, "Bojonegoro itu kota sungai.");
        assert_eq!(s.speaker, None);
    }

    #[test]
    fn blank_segments_are_dropped() {
        assert!(segment_from_centis(0, 100, "   ").is_none());
    }

    #[test]
    fn end_before_start_is_clamped() {
        let s = segment_from_centis(500, 400, "x").unwrap();
        assert_eq!((s.start_s, s.end_s), (5.0, 5.0));
    }

    #[test]
    fn speaker_is_omitted_from_json_when_absent() {
        let s = TranscriptSegment {
            start_s: 1.0,
            end_s: 2.0,
            speaker: None,
            text: "a".into(),
        };
        assert!(!serde_json::to_string(&s).unwrap().contains("speaker"));
    }
}
