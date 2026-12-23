//! Cache per modul (Fase 4) dari ujung ke ujung.

#[macro_use]
mod common;

use std::sync::atomic::{AtomicUsize, Ordering};

use common::fixture;
use vbridge_core::Result;
use vbridge_core::cache::Cache;
use vbridge_core::faces::{FaceBox, FaceDetector};
use vbridge_core::ocr::{OcrLine, TextReader};
use vbridge_core::pipeline::{Analysis, AnalyzeOptions, Engines, TranscriptStatus, analyze_with};
use vbridge_core::transcribe::{Transcriber, TranscriptSegment};

fn adaptive() -> AnalyzeOptions {
    AnalyzeOptions {
        adaptive: true,
        diarize: true,
        ..AnalyzeOptions::default()
    }
}

/// Transcriber penghitung; `id` = `cache_id`.
struct Counting {
    calls: AtomicUsize,
    id: Option<&'static str>,
}

impl Counting {
    fn new(id: Option<&'static str>) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            id,
        }
    }
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl Transcriber for Counting {
    fn transcribe(&self, _pcm: &[f32]) -> Result<Vec<TranscriptSegment>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        // Cap waktu dengan lebih dari tiga desimal: cache harus menyimpannya utuh.
        Ok(vec![TranscriptSegment {
            start_s: 0.123_456_7,
            end_s: 1.999_95,
            speaker: None,
            text: "halo".into(),
        }])
    }
    fn cache_id(&self) -> Option<String> {
        self.id.map(str::to_string)
    }
}

struct OneFace(AtomicUsize);

impl FaceDetector for OneFace {
    fn detect(&self, _rgb: &[u8], _w: u32, _h: u32) -> Result<Vec<FaceBox>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(vec![FaceBox {
            x1: 0.3,
            y1: 0.2,
            x2: 0.6,
            y2: 0.7,
            score: 0.9,
        }])
    }
    fn cache_id(&self) -> Option<String> {
        Some("one-face:1".into())
    }
}

struct Ocr(AtomicUsize);

impl TextReader for Ocr {
    fn read(&self, rgb: &image::RgbImage) -> Result<Vec<OcrLine>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        let (w, h) = rgb.dimensions();
        Ok(vec![OcrLine {
            text: "Diskon 50%".into(),
            bbox: [1, 2, w / 2, h / 3],
        }])
    }
    fn cache_id(&self) -> Option<String> {
        Some("ocr-palsu:1".into())
    }
}

fn run(name: &str, opts: &AnalyzeOptions, engines: &Engines) -> (Analysis, tempfile::TempDir) {
    let out = tempfile::tempdir().unwrap();
    let a = analyze_with(&fixture(name), out.path(), opts, engines).unwrap();
    (a, out)
}

fn json(a: &Analysis) -> serde_json::Value {
    serde_json::to_value(&a.timeline).unwrap()
}

#[test]
fn second_analysis_reads_everything_from_cache_and_is_identical() {
    skip_without_fixtures!("speech.mp4");
    let dir = tempfile::tempdir().unwrap();
    let cache = Cache::open(dir.path()).unwrap();
    let t = Counting::new(Some("counting:1"));
    let faces = OneFace(AtomicUsize::new(0));
    let ocr = Ocr(AtomicUsize::new(0));
    let engines = Engines {
        transcriber: Some(&t),
        faces: Some(&faces),
        ocr: Some(&ocr),
        cache: Some(&cache),
        ..Engines::default()
    };
    let (plain, _o) = run(
        "speech.mp4",
        &adaptive(),
        &Engines {
            cache: None,
            ..engines
        },
    );
    let (first, _o1) = run("speech.mp4", &adaptive(), &engines);
    let calls = (
        t.calls(),
        faces.0.load(Ordering::SeqCst),
        ocr.0.load(Ordering::SeqCst),
    );
    let misses = cache.misses();
    assert!(misses > 0);
    let (second, _o2) = run("speech.mp4", &adaptive(), &engines);
    assert_eq!(
        (
            t.calls(),
            faces.0.load(Ordering::SeqCst),
            ocr.0.load(Ordering::SeqCst)
        ),
        calls,
        "run kedua tidak boleh memanggil mesin lagi"
    );
    assert_eq!(cache.misses(), misses, "run kedua tidak boleh miss");
    assert_eq!(json(&first), json(&plain));
    assert_eq!(json(&second), json(&plain));
    assert_eq!(second.transcript, TranscriptStatus::Done(1));
}

#[test]
fn changing_scene_threshold_does_not_repeat_transcription() {
    let dir = tempfile::tempdir().unwrap();
    let cache = Cache::open(dir.path()).unwrap();
    let t = Counting::new(Some("counting:1"));
    let engines = Engines {
        transcriber: Some(&t),
        cache: Some(&cache),
        ..Engines::default()
    };
    run("three_scenes.mp4", &adaptive(), &engines);
    let other = AnalyzeOptions {
        scene_threshold: 30.0,
        ..adaptive()
    };
    let (b, _o) = run("three_scenes.mp4", &other, &engines);
    assert_eq!(t.calls(), 1);
    assert_eq!(b.transcript, TranscriptStatus::Done(1));
    // Transkrip yang sama, dari cache.
    let seg = b
        .timeline
        .segments
        .iter()
        .flat_map(|s| &s.transcript)
        .next()
        .unwrap();
    assert_eq!(seg.text, "halo");
}

#[test]
fn other_model_id_misses() {
    let dir = tempfile::tempdir().unwrap();
    let cache = Cache::open(dir.path()).unwrap();
    let a = Counting::new(Some("model:a"));
    let b = Counting::new(Some("model:b"));
    for t in [&a, &b] {
        run(
            "three_scenes.mp4",
            &adaptive(),
            &Engines {
                transcriber: Some(t),
                cache: Some(&cache),
                ..Engines::default()
            },
        );
    }
    assert_eq!((a.calls(), b.calls()), (1, 1));
}

#[test]
fn engine_without_cache_id_is_never_cached() {
    let dir = tempfile::tempdir().unwrap();
    let cache = Cache::open(dir.path()).unwrap();
    let t = Counting::new(None);
    let engines = Engines {
        transcriber: Some(&t),
        cache: Some(&cache),
        ..Engines::default()
    };
    run("three_scenes.mp4", &adaptive(), &engines);
    run("three_scenes.mp4", &adaptive(), &engines);
    assert_eq!(t.calls(), 2);
}

#[test]
fn fixed_mode_uses_the_cache_too() {
    let dir = tempfile::tempdir().unwrap();
    let cache = Cache::open(dir.path()).unwrap();
    let t = Counting::new(Some("counting:1"));
    let engines = Engines {
        transcriber: Some(&t),
        cache: Some(&cache),
        ..Engines::default()
    };
    let opts = AnalyzeOptions::default();
    let (a, _o) = run("three_scenes.mp4", &opts, &engines);
    let (b, _o) = run("three_scenes.mp4", &opts, &engines);
    assert_eq!(t.calls(), 1);
    assert_eq!(json(&a), json(&b));
}
