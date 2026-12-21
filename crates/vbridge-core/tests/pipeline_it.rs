mod common;

use std::sync::atomic::{AtomicUsize, Ordering};

use common::fixture;
use vbridge_core::Result;
use vbridge_core::pipeline::{AnalyzeOptions, TranscriptStatus, analyze};
use vbridge_core::timeline::Timeline;
use vbridge_core::transcribe::{Transcriber, TranscriptSegment};

/// Transcriber palsu: satu ucapan di 2,5 sampai 3,5 s, menghitung panggilan.
struct Fake(AtomicUsize);

impl Fake {
    fn new() -> Self {
        Fake(AtomicUsize::new(0))
    }
    fn calls(&self) -> usize {
        self.0.load(Ordering::SeqCst)
    }
}

impl Transcriber for Fake {
    fn transcribe(&self, pcm: &[f32]) -> Result<Vec<TranscriptSegment>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        assert!(!pcm.is_empty());
        Ok(vec![TranscriptSegment {
            start_s: 2.5,
            end_s: 3.5,
            speaker: None,
            text: "halo dari adegan merah".into(),
        }])
    }
}

fn read_timeline(dir: &std::path::Path) -> Timeline {
    serde_json::from_str(&std::fs::read_to_string(dir.join("timeline.json")).unwrap()).unwrap()
}

#[test]
fn three_scenes_end_to_end() {
    let out = tempfile::tempdir().unwrap();
    let fake = Fake::new();
    let a = analyze(
        &fixture("three_scenes.mp4"),
        out.path(),
        &AnalyzeOptions::default(),
        Some(&fake),
    )
    .unwrap();
    assert_eq!(a.transcript, TranscriptStatus::Done(1));
    assert_eq!(fake.calls(), 1);

    let tl = &a.timeline;
    assert_eq!(tl.version, "0.1");
    assert_eq!(tl.media.file, "three_scenes.mp4");
    assert_eq!(tl.media.sha256.len(), 64);
    assert_eq!((tl.media.width, tl.media.height), (320, 240));
    assert_eq!(tl.segments.len(), 3);
    for (i, seg) in tl.segments.iter().enumerate() {
        assert!((seg.start_s - 2.0 * i as f64).abs() <= 0.1, "{seg:?}");
        assert!((seg.end_s - 2.0 * (i + 1) as f64).abs() <= 0.1, "{seg:?}");
        assert_eq!(seg.frames.len(), 1);
        let f = &seg.frames[0];
        assert!(out.path().join(&f.path).is_file(), "{}", f.path);
        assert_eq!((f.w, f.h), (320, 240));
        assert!(f.t_s > seg.start_s && f.t_s < seg.end_s);
    }
    assert!(tl.segments[0].transcript.is_empty());
    assert_eq!(tl.segments[1].transcript[0].text, "halo dari adegan merah");
    assert!(tl.segments[2].transcript.is_empty());

    // File di disk sama dengan yang dikembalikan (setelah pembulatan 3 desimal).
    let on_disk = read_timeline(out.path());
    assert_eq!(on_disk.segments.len(), 3);
    assert_eq!(on_disk.segments[1].transcript, tl.segments[1].transcript);
}

#[test]
fn video_without_audio_skips_transcription() {
    let out = tempfile::tempdir().unwrap();
    let fake = Fake::new();
    let a = analyze(
        &fixture("no_audio.mp4"),
        out.path(),
        &AnalyzeOptions::default(),
        Some(&fake),
    )
    .unwrap();
    assert_eq!(a.transcript, TranscriptStatus::NoAudio);
    assert_eq!(fake.calls(), 0);
    assert_eq!(a.timeline.segments.len(), 1);
}

#[test]
fn silent_audio_never_reaches_the_transcriber() {
    let out = tempfile::tempdir().unwrap();
    let fake = Fake::new();
    let a = analyze(
        &fixture("silent_audio.mp4"),
        out.path(),
        &AnalyzeOptions::default(),
        Some(&fake),
    )
    .unwrap();
    assert_eq!(a.transcript, TranscriptStatus::Silent);
    assert_eq!(fake.calls(), 0);
}

#[test]
fn without_transcriber_status_is_not_requested() {
    let out = tempfile::tempdir().unwrap();
    let a = analyze(
        &fixture("three_scenes.mp4"),
        out.path(),
        &AnalyzeOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(a.transcript, TranscriptStatus::NotRequested);
    assert!(a.timeline.segments.iter().all(|s| s.transcript.is_empty()));
}

#[test]
fn long_shot_becomes_three_segments_with_a_frame_each() {
    let out = tempfile::tempdir().unwrap();
    let a = analyze(
        &fixture("long_shot.mp4"),
        out.path(),
        &AnalyzeOptions::default(),
        None,
    )
    .unwrap();
    let segs = &a.timeline.segments;
    assert_eq!(segs.len(), 3);
    assert!(segs.iter().all(|s| s.shot_id == 0 && s.frames.len() == 1));
    assert!(segs.iter().all(|s| s.end_s - s.start_s <= 30.0));
    assert!((segs[2].end_s - 65.0).abs() < 0.2);
}

#[test]
fn rotated_video_reports_display_size() {
    let out = tempfile::tempdir().unwrap();
    let a = analyze(
        &fixture("rotated.mp4"),
        out.path(),
        &AnalyzeOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(
        (a.timeline.media.width, a.timeline.media.height),
        (240, 320)
    );
    let f = &a.timeline.segments[0].frames[0];
    assert_eq!((f.w, f.h), (240, 320));
}

#[test]
fn rerun_removes_stale_frames_but_keeps_other_files() {
    let out = tempfile::tempdir().unwrap();
    let frames = out.path().join("frames");
    std::fs::create_dir_all(&frames).unwrap();
    std::fs::write(frames.join("000099.jpg"), b"lama").unwrap();
    std::fs::write(frames.join("catatan.txt"), b"punya pengguna").unwrap();
    analyze(
        &fixture("no_audio.mp4"),
        out.path(),
        &AnalyzeOptions::default(),
        None,
    )
    .unwrap();
    assert!(!frames.join("000099.jpg").exists());
    assert!(frames.join("catatan.txt").exists());
    assert!(frames.join("000000.jpg").exists());
}

#[test]
fn missing_input_fails_before_writing_anything() {
    let out = tempfile::tempdir().unwrap();
    let err = analyze(
        std::path::Path::new("/tidak/ada.mp4"),
        out.path(),
        &AnalyzeOptions::default(),
        None,
    )
    .unwrap_err();
    assert!(matches!(err, vbridge_core::Error::NotFound(_)));
    assert!(!out.path().join("timeline.json").exists());
}

#[test]
fn audio_longer_than_video_keeps_full_timeline_and_uses_last_frame() {
    let out = tempfile::tempdir().unwrap();
    let a = analyze(
        &fixture("short_video.mp4"),
        out.path(),
        &AnalyzeOptions::default(),
        None,
    )
    .unwrap();
    let segs = &a.timeline.segments;
    assert!((segs.last().unwrap().end_s - 6.0).abs() < 0.1, "{segs:?}");
    for s in segs {
        let f = &s.frames[0];
        assert!(out.path().join(&f.path).is_file());
        assert!(f.t_s <= 2.0, "{f:?}");
    }
    assert!(
        segs.iter().any(|s| s.frames[0].reason == "akhir_video"),
        "{segs:?}"
    );
}

#[test]
fn live_webm_without_duration_is_analysed() {
    let out = tempfile::tempdir().unwrap();
    let a = analyze(
        &fixture("live.webm"),
        out.path(),
        &AnalyzeOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(a.timeline.segments.len(), 1);
    assert!((a.timeline.media.duration_s - 3.0).abs() < 0.1);
}

#[test]
fn anamorphic_video_reports_display_size() {
    let out = tempfile::tempdir().unwrap();
    let a = analyze(
        &fixture("anamorphic.mp4"),
        out.path(),
        &AnalyzeOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(
        (a.timeline.media.width, a.timeline.media.height),
        (1024, 576)
    );
    let f = &a.timeline.segments[0].frames[0];
    assert_eq!((f.w, f.h), (768, 432));
}

#[test]
fn transport_stream_and_late_audio_line_up_in_the_timeline() {
    let out = tempfile::tempdir().unwrap();
    let a = analyze(
        &fixture("offset.ts"),
        out.path(),
        &AnalyzeOptions::default(),
        None,
    )
    .unwrap();
    let segs = &a.timeline.segments;
    assert_eq!(segs.len(), 3);
    assert!((segs[1].start_s - 2.0).abs() <= 0.1 && (segs[1].end_s - 4.0).abs() <= 0.1);
}

/// Transcriber yang selalu gagal.
struct Broken;

impl Transcriber for Broken {
    fn transcribe(&self, _pcm: &[f32]) -> Result<Vec<TranscriptSegment>> {
        Err(vbridge_core::Error::Transcription("rusak".into()))
    }
}

#[test]
fn failed_rerun_removes_old_timeline() {
    let out = tempfile::tempdir().unwrap();
    analyze(
        &fixture("three_scenes.mp4"),
        out.path(),
        &AnalyzeOptions::default(),
        None,
    )
    .unwrap();
    assert!(out.path().join("timeline.json").exists());
    let err = analyze(
        &fixture("three_scenes.mp4"),
        out.path(),
        &AnalyzeOptions::default(),
        Some(&Broken),
    );
    assert!(err.is_err());
    assert!(
        !out.path().join("timeline.json").exists(),
        "timeline lama tertinggal"
    );
}

#[test]
fn invalid_segment_length_is_rejected() {
    let out = tempfile::tempdir().unwrap();
    for bad in [0.0, 0.5, f64::NAN, f64::INFINITY] {
        let opts = AnalyzeOptions {
            max_segment_s: bad,
            ..AnalyzeOptions::default()
        };
        let err = analyze(&fixture("no_audio.mp4"), out.path(), &opts, None).unwrap_err();
        assert!(
            matches!(err, vbridge_core::Error::InvalidOption(_)),
            "{bad}: {err:?}"
        );
    }
}
