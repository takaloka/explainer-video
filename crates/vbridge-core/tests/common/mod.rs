//! Video uji yang dibuat dengan ffmpeg lavfi saat tes berjalan.
//!
//! Setiap fixture dibuat sekali per folder target lalu dipakai ulang.
#![allow(dead_code)]

use std::path::PathBuf;
use std::process::Command;
use std::sync::{Mutex, OnceLock};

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
        // Fase 2: ucapan sintetis (flite) mulai 1 s, video abu-abu diam 10 s.
        "speech.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:size=320x240:rate=25:duration=10",
            "-f",
            "lavfi",
            "-i",
            "flite=text='Bojonegoro is a city that grew from the river. The Bengawan Solo became its economic route, and people still trade along its banks every single day.':voice=slt",
            "-filter_complex",
            "[1:a]aresample=48000,adelay=1000,apad,atrim=0:10[a]",
            "-map",
            "0:v",
            "-map",
            "[a]",
            "-c:a",
            "aac",
            "-t",
            "10",
        ],
        // Fase 2: akor tiga sinus yang stabil (seperti musik tanpa ucapan).
        "chord.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=25:duration=6",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.2*sin(2*PI*220*t)+0.2*sin(2*PI*277*t)+0.2*sin(2*PI*330*t):s=48000:d=6",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:a",
            "aac",
        ],
        // Fase 2: derau putih stabil.
        "noise_audio.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=25:duration=6",
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=a=0.3:c=white:r=48000:d=6",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:a",
            "aac",
        ],
        // Fase 2: halaman teks diam yang berganti isi di 3 s dan 6 s (rekaman layar).
        "text_page.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "color=c=white:size=320x240:rate=25:duration=9,drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=6:text='def main()\\: print(hello)':enable='between(t,0,3)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=29:text='for i in range(10)\\: x += i':enable='between(t,0,3)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=52:text='import os, sys, json':enable='between(t,0,3)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=75:text='return total * 2 + offset':enable='between(t,0,3)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=98:text='class Bridge(object)\\: pass':enable='between(t,0,3)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=121:text='with open(path) as f\\: data = f.read()':enable='between(t,0,3)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=144:text='if frame.t_s > end_s\\: break':enable='between(t,0,3)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=167:text='result.append(score / count)':enable='between(t,0,3)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=190:text='log.info(analisis selesai)':enable='between(t,0,3)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=213:text='except ValueError as err\\: raise':enable='between(t,0,3)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=6:text='SELECT name FROM shots':enable='between(t,3,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=29:text='WHERE profile = screen':enable='between(t,3,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=52:text='ORDER BY start_s DESC':enable='between(t,3,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=75:text='LIMIT 20 OFFSET 40':enable='between(t,3,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=98:text='INSERT INTO frames VALUES (1, 2)':enable='between(t,3,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=121:text='UPDATE segments SET profile = action':enable='between(t,3,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=144:text='DELETE FROM cache WHERE stale = 1':enable='between(t,3,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=167:text='CREATE INDEX idx ON shots(start_s)':enable='between(t,3,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=190:text='GROUP BY profile HAVING n > 3':enable='between(t,3,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=213:text='JOIN media USING (sha256)':enable='between(t,3,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=6:text='let mut v = Vec new()':enable='gte(t,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=29:text='v.push(frame.t_s)':enable='gte(t,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=52:text='println!(jumlah frame)':enable='gte(t,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=75:text='cargo test --workspace':enable='gte(t,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=98:text='fn main() -> Result<()> {':enable='gte(t,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=121:text='let info = probe(path)?;':enable='gte(t,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=144:text='for shot in shots.iter() {':enable='gte(t,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=167:text='match profile { _ => {} }':enable='gte(t,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=190:text='git commit -m perbaikan':enable='gte(t,6)',drawtext=font=Sans:fontsize=12:fontcolor=black:x=6:y=213:text='cargo clippy -- -D warnings':enable='gte(t,6)'",
        ],
        // Fase 2: dua adegan 1 fps (frame terakhir mulai di 5 s dari 6 s).
        "one_fps.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x240:rate=1:duration=3",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:size=320x240:rate=1:duration=3",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-r",
            "1",
        ],
        // Fase 2: kamera menggeser pola uji 200 px per detik (gerak tinggi).
        "pan.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=1280x240:rate=25:duration=4,crop=320:240:x=t*200:y=0",
        ],
        // Fase 2: teks promo besar yang bergerak dan angkanya berganti 3 kali per detik.
        "promo.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:size=320x240:rate=25:duration=4,drawtext=font=Sans:fontsize=40:fontcolor=yellow:x=20+40*sin(t*6):y=60:text='PROMO %{eif\\:floor(t*3)\\:d}',drawtext=font=Sans:fontsize=24:fontcolor=white:x=10:y=160+20*sin(t*5):text='Diskon besar hari ini'",
        ],
        // Fase 3: tekstur acak tetap (hash X,Y), jendela 480x270 diam.
        "static_texture.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:size=960x540:rate=25:duration=4,geq=lum='mod(X*X*31+Y*Y*17+X*Y*7\\,255)':cb=128:cr=128,boxblur=2,crop=480:270:x=240:y=135",
        ],
        // Fase 3: jendela bergerak ke kanan 60 px/s (0,125 lebar/s) di atas tekstur tetap.
        "pan_right.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:size=960x540:rate=25:duration=4,geq=lum='mod(X*X*31+Y*Y*17+X*Y*7\\,255)':cb=128:cr=128,boxblur=2,crop=480:270:x='100+60*t':y=135",
        ],
        // Fase 3: zoom in ke pusat, skala 1 + 0,08·t (ln ≈ 0,07/s).
        "zoom_in.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:size=960x540:rate=25:duration=4,geq=lum='mod(X*X*31+Y*Y*17+X*Y*7\\,255)':cb=128:cr=128,boxblur=2,zoompan=z='1+0.08*on/25':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s=480x270:fps=25",
        ],
        // Fase 3: teks bawah layar dan watermark di atas latar statis 1280x720.
        "lower_third.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "color=c=0x334455:size=1280x720:rate=25:duration=5,drawtext=font=Sans:text='Narasumber\\: Ketua Komunitas':fontsize=40:fontcolor=white:x=60:y=600:box=1:boxcolor=black@0.6,drawtext=font=Sans:text='takaloka.in':fontsize=24:fontcolor=white:x=1100:y=30",
        ],
        // Fase 3: dua suara flite bergantian tiap 3 s (ucapan 0-2,6 s di tiap blok): kal, slt, kal, slt.
        "two_voices.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:size=160x120:rate=25:duration=12",
            "-f",
            "lavfi",
            "-i",
            "flite=voice=kal:text='Bojonegoro adalah kota yang tumbuh dari sungai besar',aresample=16000,atrim=0:2.6,apad=whole_dur=3",
            "-f",
            "lavfi",
            "-i",
            "flite=voice=slt:text='Hari ini kita membahas jalur ekonomi di tepi sungai',aresample=16000,atrim=0:2.6,apad=whole_dur=3",
            "-f",
            "lavfi",
            "-i",
            "flite=voice=kal:text='Komunitas muda berkumpul setiap sore di alun alun',aresample=16000,atrim=0:2.6,apad=whole_dur=3",
            "-f",
            "lavfi",
            "-i",
            "flite=voice=slt:text='Kita mulai dari sejarah pelabuhan kecil di sini',aresample=16000,atrim=0:2.6,apad=whole_dur=3",
            "-filter_complex",
            "[1:a][2:a][3:a][4:a]concat=n=4:v=0:a=1[a]",
            "-map",
            "0:v",
            "-map",
            "[a]",
            "-c:a",
            "aac",
        ],
        // Fase 3: satu suara flite (kal), empat ucapan.
        "one_voice.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:size=160x120:rate=25:duration=12",
            "-f",
            "lavfi",
            "-i",
            "flite=voice=kal:text='Bojonegoro adalah kota yang tumbuh dari sungai besar',aresample=16000,atrim=0:2.6,apad=whole_dur=3",
            "-f",
            "lavfi",
            "-i",
            "flite=voice=kal:text='Hari ini kita membahas jalur ekonomi di tepi sungai',aresample=16000,atrim=0:2.6,apad=whole_dur=3",
            "-f",
            "lavfi",
            "-i",
            "flite=voice=kal:text='Komunitas muda berkumpul setiap sore di alun alun',aresample=16000,atrim=0:2.6,apad=whole_dur=3",
            "-f",
            "lavfi",
            "-i",
            "flite=voice=kal:text='Kita mulai dari sejarah pelabuhan kecil di sini',aresample=16000,atrim=0:2.6,apad=whole_dur=3",
            "-filter_complex",
            "[1:a][2:a][3:a][4:a]concat=n=4:v=0:a=1[a]",
            "-map",
            "0:v",
            "-map",
            "[a]",
            "-c:a",
            "aac",
        ],
        // Fase 3: dua suara pria flite bergantian: awb, rms, awb, rms.
        "two_male_voices.mp4" => vec![
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:size=160x120:rate=25:duration=12",
            "-f",
            "lavfi",
            "-i",
            "flite=voice=awb:text='Bojonegoro adalah kota yang tumbuh dari sungai besar',aresample=16000,atrim=0:2.6,apad=whole_dur=3",
            "-f",
            "lavfi",
            "-i",
            "flite=voice=rms:text='Hari ini kita membahas jalur ekonomi di tepi sungai',aresample=16000,atrim=0:2.6,apad=whole_dur=3",
            "-f",
            "lavfi",
            "-i",
            "flite=voice=awb:text='Komunitas muda berkumpul setiap sore di alun alun',aresample=16000,atrim=0:2.6,apad=whole_dur=3",
            "-f",
            "lavfi",
            "-i",
            "flite=voice=rms:text='Kita mulai dari sejarah pelabuhan kecil di sini',aresample=16000,atrim=0:2.6,apad=whole_dur=3",
            "-filter_complex",
            "[1:a][2:a][3:a][4:a]concat=n=4:v=0:a=1[a]",
            "-map",
            "0:v",
            "-map",
            "[a]",
            "-c:a",
            "aac",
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

/// Kemampuan FFmpeg yang dibutuhkan sebagian video uji: suara sintetis
/// (filter `flite`) dan font untuk `drawtext`. Build FFmpeg Homebrew tidak
/// punya `flite`, dan FFmpeg di Windows sering tidak menemukan font `Sans`.
fn needs(name: &str) -> Vec<&'static str> {
    if matches!(name, "rotated.mp4" | "offset.ts" | "live.webm") {
        return Vec::new(); // turunan three_scenes.mp4 atau no_audio.mp4
    }
    let r = recipe(name);
    let mut caps = Vec::new();
    if r.iter().any(|a| a.contains("flite")) {
        caps.push("flite");
    }
    if r.iter().any(|a| a.contains("drawtext")) {
        caps.push("drawtext");
    }
    caps
}

fn has_flite() -> bool {
    static FLITE: OnceLock<bool> = OnceLock::new();
    *FLITE.get_or_init(|| {
        Command::new("ffmpeg")
            .args(["-hide_banner", "-filters"])
            .output()
            .is_ok_and(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .any(|l| l.split_whitespace().nth(1) == Some("flite"))
            })
    })
}

fn has_drawtext_font() -> bool {
    static FONT: OnceLock<bool> = OnceLock::new();
    *FONT.get_or_init(|| {
        Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i"])
            .arg("color=size=64x64:duration=0.04,drawtext=font=Sans:text=a")
            .args(["-frames:v", "1", "-f", "null", "-"])
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    })
}

/// `true` (dan pesan di stderr) bila FFmpeg di mesin ini tidak bisa membuat
/// salah satu video uji `names`; tes memanggil ini lewat
/// `skip_without_fixtures!` lalu berhenti tanpa gagal.
pub fn missing_capability(names: &[&str]) -> bool {
    for name in names {
        for cap in needs(name) {
            let ok = match cap {
                "flite" => has_flite(),
                _ => has_drawtext_font(),
            };
            if !ok {
                let what = if cap == "flite" {
                    "filter flite (suara sintetis)"
                } else {
                    "font Sans untuk drawtext"
                };
                eprintln!(
                    "dilewati: FFmpeg di mesin ini tidak punya {what} untuk video uji {name}"
                );
                return true;
            }
        }
    }
    false
}

/// Lewati tes ini (keluar lebih awal, dihitung lolos) bila FFmpeg tidak bisa
/// membuat salah satu video uji yang disebut.
#[allow(unused_macros)]
macro_rules! skip_without_fixtures {
    ($($name:expr),+ $(,)?) => {
        if crate::common::missing_capability(&[$($name),+]) {
            return;
        }
    };
}
