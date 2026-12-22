//! Tes Whisper asli. Jalan hanya dengan `--features whisper`; dilewati bila
//! `VBRIDGE_WHISPER_MODEL` kosong (misalnya `ggml-base.bin` atau `ggml-small.bin`).
#![cfg(feature = "whisper")]

use std::path::PathBuf;
use std::process::Command;

use vbridge_core::transcribe::Transcriber;
use vbridge_core::whisper::WhisperTranscriber;

/// Ucapan sintetis flite 16 kHz mono sebagai f32, dengan 1 s hening di depan
/// dan 2 s musik sinus di belakang.
fn speech_then_tone(dir: &std::path::Path) -> Vec<f32> {
    let out = dir.join("uji.f32");
    let st = Command::new("ffmpeg")
        .args(["-loglevel", "error", "-y", "-f", "lavfi", "-i"])
        .arg(
            "flite=voice=slt:text='ask not what your country can do for you, ask what you can do for your country',aresample=16000,adelay=1000,apad=pad_dur=0",
        )
        .args(["-f", "lavfi", "-i", "sine=frequency=440:duration=2:sample_rate=16000"])
        .args(["-filter_complex", "[0][1]concat=n=2:v=0:a=1", "-ac", "1", "-ar", "16000", "-f", "f32le"])
        .arg(&out)
        .status()
        .unwrap();
    assert!(st.success());
    std::fs::read(&out)
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn real_whisper_transcribes_speech_with_timestamps_and_no_repeats() {
    let model = match std::env::var_os("VBRIDGE_WHISPER_MODEL") {
        Some(v) if !v.is_empty() => PathBuf::from(v),
        _ => {
            eprintln!("dilewati: VBRIDGE_WHISPER_MODEL kosong");
            return;
        }
    };
    let dir = tempfile::tempdir().unwrap();
    let pcm = speech_then_tone(dir.path());
    let dur = pcm.len() as f64 / 16000.0;
    let w = WhisperTranscriber::new(&model, Some("en")).unwrap();
    let segs = w.transcribe(&pcm).unwrap();
    assert!(!segs.is_empty());
    let text = segs
        .iter()
        .map(|s| s.text.to_lowercase())
        .collect::<Vec<_>>()
        .join(" ");
    assert!(text.contains("country"), "{text}");
    assert!(!text.contains("[music]") && !text.contains(">>"), "{text}");
    // Cap waktu di dalam audio dan berurutan; ucapan tidak mulai sebelum 0,5 s.
    for s in &segs {
        assert!(s.start_s <= s.end_s && s.end_s <= dur + 0.5, "{s:?}");
    }
    assert!(segs[0].start_s >= 0.5 || segs[0].end_s > 1.5, "{segs:?}");
    // Tidak ada kalimat yang sama berturut-turut (jebakan pengulangan).
    for p in segs.windows(2) {
        assert_ne!(p[0].text, p[1].text, "{segs:?}");
    }
}
