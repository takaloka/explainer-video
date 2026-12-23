#[macro_use]
mod common;

use common::fixture;
use vbridge_core::Error;
use vbridge_core::probe::probe;

#[test]
fn probes_three_scenes() {
    let m = probe(&fixture("three_scenes.mp4")).unwrap();
    assert!((m.duration_s - 6.0).abs() < 0.1, "durasi {}", m.duration_s);
    assert_eq!((m.width, m.height), (320, 240));
    assert_eq!(m.fps, Some(25.0));
    assert!(!m.vfr);
    assert_eq!(m.audio_tracks, 1);
    assert_eq!(m.video_codec, "h264");
    assert_eq!(m.rotation, 0);
}

#[test]
fn probes_phone_rotation() {
    let m = probe(&fixture("rotated.mp4")).unwrap();
    assert_eq!(m.rotation % 180, 90, "rotasi {}", m.rotation);
    assert_eq!(m.display_dims(), (240, 320));
}

#[test]
fn probes_video_without_audio() {
    let m = probe(&fixture("no_audio.mp4")).unwrap();
    assert_eq!(m.audio_tracks, 0);
}

#[test]
fn probes_transport_stream_start_time() {
    let m = probe(&fixture("offset.ts")).unwrap();
    assert!(m.start_time_s > 1.0, "start_time {}", m.start_time_s);
    assert!((m.duration_s - 6.0).abs() < 0.2, "durasi {}", m.duration_s);
}

#[test]
fn probes_variable_frame_rate() {
    skip_without_fixtures!("vfr.mkv");
    let m = probe(&fixture("vfr.mkv")).unwrap();
    assert!(m.vfr, "{m:?}");
}

#[test]
fn missing_file_is_not_found() {
    let err = probe(std::path::Path::new("/tidak/ada/video.mp4")).unwrap_err();
    assert!(matches!(err, Error::NotFound(_)), "{err:?}");
}

#[test]
fn non_media_file_reports_ffprobe_error() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("catatan.mp4");
    std::fs::write(&p, "ini bukan video").unwrap();
    let err = probe(&p).unwrap_err();
    assert!(matches!(err, Error::CommandFailed { .. }), "{err:?}");
}

#[test]
fn probes_live_webm_without_recorded_duration() {
    let m = probe(&fixture("live.webm")).unwrap();
    assert!((m.duration_s - 3.0).abs() < 0.1, "durasi {}", m.duration_s);
    assert!(
        (m.video_end_s - 3.0).abs() < 0.1,
        "akhir video {}",
        m.video_end_s
    );
}

#[test]
fn probes_short_video_with_long_audio() {
    let m = probe(&fixture("short_video.mp4")).unwrap();
    assert!((m.duration_s - 6.0).abs() < 0.1, "durasi {}", m.duration_s);
    assert!(
        (m.video_end_s - 2.0).abs() < 0.1,
        "akhir video {}",
        m.video_end_s
    );
}

#[test]
fn probes_anamorphic_display_size() {
    let m = probe(&fixture("anamorphic.mp4")).unwrap();
    assert_eq!((m.width, m.height), (720, 576));
    assert_eq!(m.display_dims(), (1024, 576));
}

#[test]
fn file_name_with_colon_is_read_as_a_file() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("klip:1.mp4");
    std::fs::copy(fixture("no_audio.mp4"), &p).unwrap();
    let m = probe(&p).unwrap();
    assert_eq!(m.audio_tracks, 0);
}
