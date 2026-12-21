//! Video uji yang dibuat dengan ffmpeg lavfi saat tes berjalan.
//!
//! Setiap fixture dibuat sekali per folder target lalu dipakai ulang.
#![allow(dead_code)]

use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;

static LOCK: Mutex<()> = Mutex::new(());

const X264: &[&str] = &[
    "-c:v",
    "libx264",
    "-pix_fmt",
    "yuv420p",
    "-preset",
    "ultrafast",
];

fn recipe(name: &str) -> Vec<&'static str> {
    let mut a: Vec<&'static str> = match name {
        // 3 adegan x 2 s: testsrc, merah, smptebars; sinus 440 Hz 6 s.
        "three_scenes.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x240:rate=25:duration=2",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:size=320x240:rate=25:duration=2",
            "-f",
            "lavfi",
            "-i",
            "smptebars=size=320x240:rate=25:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=6",
            "-filter_complex",
            "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
            "-map",
            "[v]",
            "-map",
            "3:a",
            "-c:a",
            "aac",
        ],
        "no_audio.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=25:duration=3",
        ],
        "silent_audio.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=25:duration=3",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=mono",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:a",
            "aac",
            "-t",
            "3",
        ],
        // Audio baru mulai sekitar 1 s setelah video.
        "late_audio.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=25:duration=3",
            "-itsoffset",
            "1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:a",
            "aac",
        ],
        // Video hanya 2 s, audio 6 s (misalnya podcast dengan gambar diam singkat).
        "short_video.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=25:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=6",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:a",
            "aac",
        ],
        // Piksel tidak persegi: 720x576 tampil sebagai 16:9.
        "anamorphic.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "smptebars=size=720x576:rate=25:duration=2,setsar=64/45",
        ],
        // Satu adegan panjang 65 s, kecil supaya cepat.
        "long_shot.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x48:rate=10:duration=65",
        ],
        "vfr.mkv" => vec![
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=30:duration=1",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=10:duration=1",
            "-filter_complex",
            "[0:v]settb=1/1000[a];[1:v]settb=1/1000[b];[a][b]concat=n=2:v=1[v]",
            "-map",
            "[v]",
            "-fps_mode",
            "passthrough",
        ],
        other => panic!("fixture tidak dikenal: {other}"),
    };
    a.extend_from_slice(X264);
    a
}

fn ffmpeg(args: &[&str]) {
    let status = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(args)
        .status()
        .expect("ffmpeg harus terpasang untuk tes");
    assert!(status.success(), "ffmpeg gagal: {args:?}");
}

fn dir() -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("fixtures");
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Path video uji `name`, dibuat bila belum ada.
pub fn fixture(name: &str) -> PathBuf {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let out = dir().join(name);
    if out.exists() {
        return out;
    }
    let tmp = dir().join(format!("tmp-{name}"));
    let tmp_s = tmp.to_str().unwrap();
    match name {
        // Turunan: salin stream dengan metadata rotasi ponsel.
        "rotated.mp4" => {
            let src = fixture_unlocked("three_scenes.mp4");
            ffmpeg(&[
                "-display_rotation",
                "90",
                "-i",
                src.to_str().unwrap(),
                "-c",
                "copy",
                "-f",
                "mp4",
                tmp_s,
            ]);
        }
        // Turunan: MPEG-TS, cap waktunya mulai sekitar 1,4 s.
        "offset.ts" => {
            let src = fixture_unlocked("three_scenes.mp4");
            ffmpeg(&[
                "-i",
                src.to_str().unwrap(),
                "-c:v",
                "mpeg2video",
                "-q:v",
                "4",
                "-c:a",
                "mp2",
                "-f",
                "mpegts",
                tmp_s,
            ]);
        }
        // Turunan: WebM gaya rekaman langsung, tanpa durasi tercatat.
        "live.webm" => {
            let src = fixture_unlocked("no_audio.mp4");
            ffmpeg(&[
                "-i",
                src.to_str().unwrap(),
                "-c:v",
                "libvpx",
                "-b:v",
                "200k",
                "-f",
                "webm",
                "-live",
                "1",
                tmp_s,
            ]);
        }
        _ => {
            let mut args = recipe(name);
            let fmt = if name.ends_with(".mkv") {
                "matroska"
            } else {
                "mp4"
            };
            args.extend_from_slice(&["-f", fmt]);
            args.push(tmp_s);
            ffmpeg(&args);
        }
    }
    std::fs::rename(&tmp, &out).unwrap();
    out
}

fn fixture_unlocked(name: &str) -> PathBuf {
    let out = dir().join(name);
    if out.exists() {
        return out;
    }
    let tmp = dir().join(format!("tmp-{name}"));
    let mut args = recipe(name);
    args.extend_from_slice(&["-f", "mp4"]);
    args.push(tmp.to_str().unwrap());
    ffmpeg(&args);
    std::fs::rename(&tmp, &out).unwrap();
    out
}
