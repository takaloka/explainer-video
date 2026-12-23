//! Mode adaptive (Fase 2) dari ujung ke ujung.

#[macro_use]
mod common;

use std::sync::atomic::{AtomicUsize, Ordering};

use common::fixture;
use vbridge_core::Result;
use vbridge_core::faces::{FaceBox, FaceDetector};
use vbridge_core::pipeline::{Analysis, AnalyzeOptions, Engines, TranscriptStatus, analyze_with};
use vbridge_core::profile::Profile;
use vbridge_core::timeline::Timeline;
use vbridge_core::transcribe::{Transcriber, TranscriptSegment};
use vbridge_core::vad::{SpeechSpan, VoiceDetector};

fn adaptive() -> AnalyzeOptions {
    AnalyzeOptions {
        adaptive: true,
        ..AnalyzeOptions::default()
    }
}

fn run(name: &str, engines: &Engines) -> (Analysis, tempfile::TempDir) {
    let out = tempfile::tempdir().unwrap();
    let a = analyze_with(&fixture(name), out.path(), &adaptive(), engines).unwrap();
    (a, out)
}

fn profiles(tl: &Timeline) -> Vec<Profile> {
    tl.segments.iter().map(|s| s.profile.unwrap()).collect()
}

/// Detektor palsu yang selalu melihat `n` wajah seluas 0,1 frame.
struct Faces(usize);

impl FaceDetector for Faces {
    fn detect(&self, _rgb: &[u8], _w: u32, _h: u32) -> Result<Vec<FaceBox>> {
        Ok((0..self.0)
            .map(|i| {
                let x = 0.05 + 0.4 * i as f32;
                FaceBox {
                    x1: x,
                    y1: 0.2,
                    x2: x + 0.25,
                    y2: 0.6,
                    score: 0.99,
                }
            })
            .collect())
    }
}

struct Counting(AtomicUsize);

impl Transcriber for Counting {
    fn transcribe(&self, _pcm: &[f32]) -> Result<Vec<TranscriptSegment>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(vec![TranscriptSegment {
            start_s: 1.5,
            end_s: 3.0,
            speaker: None,
            text: "halo".into(),
        }])
    }
}

#[test]
fn fixed_mode_is_unchanged() {
    let out = tempfile::tempdir().unwrap();
    let a = analyze_with(
        &fixture("three_scenes.mp4"),
        out.path(),
        &AnalyzeOptions::default(),
        &Engines::default(),
    )
    .unwrap();
    assert_eq!(a.timeline.version, "0.1");
    assert!(a.timeline.media.dominant_profile.is_none());
    assert!(
        a.timeline
            .segments
            .iter()
            .all(|s| s.profile.is_none() && s.features.is_none())
    );
    assert_eq!(a.timeline.segments[0].frames[0].path, "frames/000000.jpg");
}

#[test]
fn adaptive_three_scenes_are_music_with_one_frame_each() {
    let (a, out) = run("three_scenes.mp4", &Engines::default());
    let tl = &a.timeline;
    assert_eq!(tl.version, "0.3");
    assert_eq!(tl.segments.len(), 3);
    // Sinus 440 Hz stabil tanpa ucapan dan gambar tanpa teks yang berubah: musik.
    assert_eq!(profiles(tl), vec![Profile::Music; 3]);
    assert_eq!(tl.media.dominant_profile, Some(Profile::Music));
    for seg in &tl.segments {
        assert_eq!(seg.frames.len(), 1, "{seg:?}");
        assert_eq!(seg.frames[0].reason, "tengah_shot");
        let f = seg.features.unwrap();
        assert_eq!(f.speech_ratio, Some(0.0));
        assert_eq!(f.faces, None);
        assert!(out.path().join(&seg.frames[0].path).is_file());
    }
    assert_eq!(tl.segments[1].frames[0].path, "frames/000001_00.jpg");
    let json = std::fs::read_to_string(out.path().join("timeline.json")).unwrap();
    assert!(json.contains("\"dominant_profile\": \"music\""), "{json}");
    assert!(!json.contains("null"));
}

#[test]
fn text_page_is_screen_recording_with_frames_at_each_change() {
    skip_without_fixtures!("text_page.mp4");
    let (a, _out) = run("text_page.mp4", &Engines::default());
    let tl = &a.timeline;
    assert!(
        profiles(tl).iter().all(|p| *p == Profile::ScreenRecording),
        "{tl:?}"
    );
    let ts: Vec<f64> = tl
        .segments
        .iter()
        .flat_map(|s| s.frames.iter().map(|f| f.t_s))
        .collect();
    for change in [3.0, 6.0] {
        assert!(
            ts.iter().any(|t| (change..change + 0.6).contains(t)),
            "{change}: {ts:?}"
        );
    }
    // Profil rekaman layar memakai 1280 px, tetapi video 320 px tidak diperbesar.
    assert!(
        tl.segments
            .iter()
            .flat_map(|s| &s.frames)
            .all(|f| (f.w, f.h) == (320, 240))
    );
}

#[test]
fn pan_is_action_with_a_frame_every_second() {
    let (a, _out) = run("pan.mp4", &Engines::default());
    let tl = &a.timeline;
    assert_eq!(profiles(tl), vec![Profile::Action]);
    let reasons: Vec<&str> = tl.segments[0]
        .frames
        .iter()
        .map(|f| f.reason.as_str())
        .collect();
    assert_eq!(
        reasons.iter().filter(|r| **r == "interval_1s").count(),
        3,
        "{reasons:?}"
    );
    assert_eq!(reasons[0], "awal_shot");
}

#[test]
fn talking_head_needs_one_large_face() {
    skip_without_fixtures!("speech.mp4");
    let one = Faces(1);
    let (a, _o) = run(
        "speech.mp4",
        &Engines {
            faces: Some(&one),
            ..Engines::default()
        },
    );
    assert_eq!(profiles(&a.timeline), vec![Profile::TalkingHead]);
    let f = a.timeline.segments[0].features.unwrap();
    assert_eq!(f.faces, Some(1));
    assert!(f.speech_ratio.unwrap() > 0.6, "{f:?}");
    assert_eq!(a.timeline.segments[0].frames[0].w, 320);

    let two = Faces(2);
    let (b, _o) = run(
        "speech.mp4",
        &Engines {
            faces: Some(&two),
            ..Engines::default()
        },
    );
    assert_eq!(profiles(&b.timeline), vec![Profile::Cinematic]);
}

#[test]
fn every_window_gets_a_frame() {
    let (a, _o) = run("long_shot.mp4", &Engines::default());
    assert_eq!(a.timeline.segments.len(), 3);
    assert!(
        a.timeline.segments.iter().all(|s| !s.frames.is_empty()),
        "{:?}",
        a.timeline
    );
}

#[test]
fn picks_stay_inside_the_video_when_audio_is_longer() {
    let (a, _o) = run("short_video.mp4", &Engines::default());
    let tl = &a.timeline;
    assert!((tl.segments.last().unwrap().end_s - 6.0).abs() < 0.1);
    assert!(tl.segments.iter().all(|s| !s.frames.is_empty()));
    assert!(
        tl.segments
            .iter()
            .flat_map(|s| &s.frames)
            .all(|f| f.t_s < 2.0),
        "{tl:?}"
    );
}

#[test]
fn no_audio_has_no_speech_ratio() {
    let (a, _o) = run("no_audio.mp4", &Engines::default());
    let f = a.timeline.segments[0].features.unwrap();
    assert_eq!(f.speech_ratio, None);
    assert_eq!(a.transcript, TranscriptStatus::NoAudio);
}

/// VAD palsu yang tidak pernah mendengar ucapan.
struct Deaf;

impl VoiceDetector for Deaf {
    fn detect(&self, _pcm: &[f32]) -> Result<Vec<SpeechSpan>> {
        Ok(Vec::new())
    }
}

#[test]
fn model_vad_without_speech_skips_whisper() {
    skip_without_fixtures!("speech.mp4");
    let t = Counting(AtomicUsize::new(0));
    let engines = Engines {
        transcriber: Some(&t),
        vad: Some(&Deaf),
        ..Engines::default()
    };
    let (a, _o) = run("speech.mp4", &engines);
    assert_eq!(a.transcript, TranscriptStatus::NoSpeech);
    assert_eq!(t.0.load(Ordering::SeqCst), 0);
}

#[test]
fn energy_vad_alone_never_skips_whisper() {
    skip_without_fixtures!("speech.mp4");
    // VAD energi bisa keliru pada ucapan di atas musik, jadi Whisper tetap jalan.
    let t = Counting(AtomicUsize::new(0));
    let engines = Engines {
        transcriber: Some(&t),
        ..Engines::default()
    };
    let (a, _o) = run("chord.mp4", &engines);
    assert_eq!(a.transcript, TranscriptStatus::Done(1));
    let (b, _o) = run("speech.mp4", &engines);
    assert_eq!(b.transcript, TranscriptStatus::Done(1));
    assert_eq!(t.0.load(Ordering::SeqCst), 2);
    assert_eq!(b.timeline.segments[0].transcript[0].text, "halo");
}

#[test]
fn silent_audio_has_no_speech_ratio() {
    let (a, _o) = run("silent_audio.mp4", &Engines::default());
    let f = a.timeline.segments[0].features.unwrap();
    assert_eq!(f.speech_ratio, None);
}

#[test]
fn face_sampling_near_a_low_fps_ending_does_not_abort() {
    let one = Faces(1);
    let (a, _o) = run(
        "one_fps.mp4",
        &Engines {
            faces: Some(&one),
            ..Engines::default()
        },
    );
    assert!(
        a.timeline
            .segments
            .iter()
            .all(|s| s.features.unwrap().faces == Some(1))
    );
}

#[test]
fn rerun_cleans_old_frames_of_both_modes() {
    let out = tempfile::tempdir().unwrap();
    let frames = out.path().join("frames");
    std::fs::create_dir_all(&frames).unwrap();
    std::fs::write(frames.join("catatan.txt"), "milik pengguna").unwrap();
    std::fs::write(frames.join("000099.jpg"), "lama").unwrap();
    analyze_with(
        &fixture("pan.mp4"),
        out.path(),
        &adaptive(),
        &Engines::default(),
    )
    .unwrap();
    let a = analyze_with(
        &fixture("no_audio.mp4"),
        out.path(),
        &adaptive(),
        &Engines::default(),
    )
    .unwrap();
    let mut on_disk: Vec<String> = std::fs::read_dir(&frames)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    on_disk.sort();
    let mut want: Vec<String> = a
        .timeline
        .segments
        .iter()
        .flat_map(|s| {
            s.frames
                .iter()
                .map(|f| f.path.trim_start_matches("frames/").to_string())
        })
        .collect();
    want.push("catatan.txt".into());
    want.sort();
    assert_eq!(on_disk, want);
}

#[test]
fn fixed_long_side_overrides_profile_sizes() {
    let out = tempfile::tempdir().unwrap();
    let opts = AnalyzeOptions {
        adaptive: true,
        fixed_long_side: true,
        long_side: 160,
        ..AnalyzeOptions::default()
    };
    let a = analyze_with(&fixture("pan.mp4"), out.path(), &opts, &Engines::default()).unwrap();
    assert!(
        a.timeline
            .segments
            .iter()
            .flat_map(|s| &s.frames)
            .all(|f| (f.w, f.h) == (160, 120))
    );
}

fn cameras(tl: &Timeline) -> Vec<Option<String>> {
    tl.segments.iter().map(|s| s.camera.clone()).collect()
}

#[test]
fn static_video_says_static() {
    let (a, _o) = run("static_texture.mp4", &Engines::default());
    assert_eq!(cameras(&a.timeline), vec![Some("statis".to_string())]);
    assert_eq!(a.timeline.segments[0].objects_motion, None);
}

#[test]
fn pan_video_says_pan_right() {
    let (a, _o) = run("pan_right.mp4", &Engines::default());
    assert_eq!(
        cameras(&a.timeline),
        vec![Some("geser ke kanan".to_string())]
    );
    assert_eq!(a.timeline.segments[0].objects_motion, None);
}

#[test]
fn fast_testsrc_pan_says_fast_pan_right() {
    let (a, _o) = run("pan.mp4", &Engines::default());
    let cam = a.timeline.segments[0].camera.clone().unwrap_or_default();
    assert!(cam.starts_with("geser ke kanan cepat"), "{cam}");
}

#[test]
fn zoom_video_says_zoom_in() {
    let (a, _o) = run("zoom_in.mp4", &Engines::default());
    assert_eq!(cameras(&a.timeline), vec![Some("zoom in".to_string())]);
    assert_eq!(a.timeline.segments[0].objects_motion, None);
}

/// Pembaca OCR palsu: dua baris tetap, kotak seluas gambar yang diterima.
struct FakeOcr {
    calls: std::sync::atomic::AtomicUsize,
}

impl vbridge_core::ocr::TextReader for FakeOcr {
    fn read(&self, rgb: &image::RgbImage) -> Result<Vec<vbridge_core::ocr::OcrLine>> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let (w, h) = rgb.dimensions();
        Ok(vec![
            vbridge_core::ocr::OcrLine {
                text: "Diskon 50%".into(),
                bbox: [0, 0, w, h],
            },
            vbridge_core::ocr::OcrLine {
                text: "|".into(),
                bbox: [0, 0, 1, 1],
            },
        ])
    }
}

#[test]
fn ocr_text_is_deduplicated_and_scaled_to_video_pixels() {
    skip_without_fixtures!("promo.mp4");
    let ocr = FakeOcr {
        calls: Default::default(),
    };
    let (a, _o) = run(
        "promo.mp4",
        &Engines {
            ocr: Some(&ocr),
            ..Engines::default()
        },
    );
    let tl = &a.timeline;
    let frames: usize = tl.segments.iter().map(|s| s.frames.len()).sum();
    assert!(frames > 1, "promo harus punya beberapa frame");
    // Semua frame promo bertepi tajam, jadi semuanya dibaca.
    assert_eq!(ocr.calls.load(std::sync::atomic::Ordering::SeqCst), frames);
    let all: Vec<&vbridge_core::timeline::ScreenText> =
        tl.segments.iter().flat_map(|s| &s.on_screen_text).collect();
    assert_eq!(all.len(), 1, "{all:?}");
    assert_eq!(all[0].text, "Diskon 50%");
    assert_eq!(all[0].bbox, [0, 0, 320, 240]);
    assert_eq!(all[0].t_s, tl.segments[0].frames[0].t_s);
}

/// Pembaca OCR palsu: judul dua baris bertumpuk di tengah gambar.
struct TitleOcr;

impl vbridge_core::ocr::TextReader for TitleOcr {
    fn read(&self, rgb: &image::RgbImage) -> Result<Vec<vbridge_core::ocr::OcrLine>> {
        let (w, h) = rgb.dimensions();
        let line = |text: &str, x0: u32, x1: u32, y0: u32| vbridge_core::ocr::OcrLine {
            text: text.into(),
            bbox: [
                x0 * w / 100,
                y0 * h / 100,
                x1 * w / 100,
                (y0 + 10) * h / 100,
            ],
        };
        Ok(vec![
            line("Diskon 50%", 35, 65, 40),
            line("hari ini saja", 30, 70, 51),
        ])
    }
}

#[test]
fn stacked_title_lines_are_read_as_one_line() {
    skip_without_fixtures!("promo.mp4");
    let (a, _o) = run(
        "promo.mp4",
        &Engines {
            ocr: Some(&TitleOcr),
            ..Engines::default()
        },
    );
    let all: Vec<&str> = a
        .timeline
        .segments
        .iter()
        .flat_map(|s| &s.on_screen_text)
        .map(|t| t.text.as_str())
        .collect();
    assert_eq!(all, ["Diskon 50% hari ini saja"]);
}

#[test]
fn flat_frames_are_not_read() {
    let ocr = FakeOcr {
        calls: Default::default(),
    };
    // three_scenes: adegan merah polos tidak dibaca OCR.
    let (a, _o) = run(
        "three_scenes.mp4",
        &Engines {
            ocr: Some(&ocr),
            ..Engines::default()
        },
    );
    let frames: usize = a.timeline.segments.iter().map(|s| s.frames.len()).sum();
    let calls = ocr.calls.load(std::sync::atomic::Ordering::SeqCst);
    assert!(calls >= 1 && calls < frames, "{calls} dari {frames}");
}

#[test]
fn no_reader_means_no_on_screen_text() {
    skip_without_fixtures!("promo.mp4");
    let (a, _o) = run("promo.mp4", &Engines::default());
    assert!(
        a.timeline
            .segments
            .iter()
            .all(|s| s.on_screen_text.is_empty())
    );
    assert!(a.timeline.media.persistent_text.is_empty());
}

/// Transkrip tetap untuk two_voices: satu kalimat di tiap blok suara.
struct Blocks;

impl Transcriber for Blocks {
    fn transcribe(&self, _pcm: &[f32]) -> Result<Vec<TranscriptSegment>> {
        Ok([(0.2, 2.4), (3.2, 5.4), (6.2, 8.4), (9.2, 11.4)]
            .iter()
            .map(|&(a, b)| TranscriptSegment {
                start_s: a,
                end_s: b,
                speaker: None,
                text: "kalimat".into(),
            })
            .collect())
    }
}

fn run_with(name: &str, opts: &AnalyzeOptions, engines: &Engines) -> Analysis {
    let out = tempfile::tempdir().unwrap();
    analyze_with(&fixture(name), out.path(), opts, engines).unwrap()
}

fn diarizing() -> AnalyzeOptions {
    AnalyzeOptions {
        diarize: true,
        ..adaptive()
    }
}

#[test]
fn diarize_labels_two_voices() {
    skip_without_fixtures!("two_voices.mp4");
    let a = run_with(
        "two_voices.mp4",
        &diarizing(),
        &Engines {
            transcriber: Some(&Blocks),
            ..Engines::default()
        },
    );
    let tl = &a.timeline;
    let ids: Vec<&str> = tl.speakers.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, vec!["S1", "S2"]);
    for s in &tl.speakers {
        // Suara flite sedikit berbeda antar-build FFmpeg: di Windows satu
        // pembicara terhitung 3,9 s, di Linux di atas 4 s.
        assert!((3.5..=6.5).contains(&s.speech_s), "{s:?}");
    }
    let labels: Vec<Option<&str>> = tl
        .segments
        .iter()
        .flat_map(|s| &s.transcript)
        .map(|t| t.speaker.as_deref())
        .collect();
    assert_eq!(labels, vec![Some("S1"), Some("S2"), Some("S1"), Some("S2")]);
    let seg_speakers: Vec<&String> = tl.segments.iter().flat_map(|s| &s.speakers).collect();
    assert!(seg_speakers.iter().any(|s| *s == "S1") && seg_speakers.iter().any(|s| *s == "S2"));
}

#[test]
fn one_voice_gets_no_labels() {
    skip_without_fixtures!("one_voice.mp4");
    let a = run_with(
        "one_voice.mp4",
        &diarizing(),
        &Engines {
            transcriber: Some(&Blocks),
            ..Engines::default()
        },
    );
    let tl = &a.timeline;
    assert_eq!(tl.speakers.len(), 1, "{:?}", tl.speakers);
    assert!(tl.segments.iter().all(|s| s.speakers.is_empty()));
    assert!(
        tl.segments
            .iter()
            .flat_map(|s| &s.transcript)
            .all(|t| t.speaker.is_none())
    );
}

#[test]
fn diarize_is_off_by_default() {
    skip_without_fixtures!("two_voices.mp4");
    let a = run_with("two_voices.mp4", &adaptive(), &Engines::default());
    assert!(a.timeline.speakers.is_empty());
    assert!(a.timeline.segments.iter().all(|s| s.speakers.is_empty()));
}

#[test]
fn zero_speakers_is_rejected() {
    skip_without_fixtures!("two_voices.mp4");
    let out = tempfile::tempdir().unwrap();
    let err = analyze_with(
        &fixture("two_voices.mp4"),
        out.path(),
        &AnalyzeOptions {
            num_speakers: Some(0),
            ..diarizing()
        },
        &Engines::default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("pembicara"), "{err}");
}

#[test]
fn motion_graphics_has_no_camera_sentence() {
    skip_without_fixtures!("promo.mp4");
    // Teks promo yang bergerak bukan gerak kamera.
    let (a, _o) = run("promo.mp4", &Engines::default());
    assert_eq!(profiles(&a.timeline), vec![Profile::MotionGraphics]);
    assert_eq!(a.timeline.segments[0].camera, None);
}
