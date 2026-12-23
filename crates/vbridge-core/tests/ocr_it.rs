//! Tes OCR asli dengan ocrs. Jalan hanya dengan `--features ocr`; tes yang
//! butuh file model dilewati bila `VBRIDGE_OCR_DET` atau `VBRIDGE_OCR_REC`
//! kosong (model `text-detection.onnx` dan `text-recognition.onnx` ocrs).
#![cfg(feature = "ocr")]

#[macro_use]
mod common;

use std::path::PathBuf;
use std::process::Command;

use vbridge_core::ocr::TextReader;
use vbridge_core::ocrs_reader::OcrsReader;

fn env_path(var: &str) -> Option<PathBuf> {
    match std::env::var_os(var) {
        Some(v) if !v.is_empty() => Some(PathBuf::from(v)),
        _ => {
            eprintln!("dilewati: {var} kosong");
            None
        }
    }
}

fn lower_third_png() -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("fixtures");
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("lower_third.png");
    if !out.exists() {
        let ok = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i"])
            .arg("color=c=0x334455:s=1280x720")
            .args(["-frames:v", "1", "-vf"])
            .arg(
                "drawtext=font=Sans:text='Narasumber\\: Ketua Komunitas':fontsize=40:fontcolor=white:x=60:y=600:box=1:boxcolor=black@0.6,\
                 drawtext=font=Sans:text='takaloka.in':fontsize=24:fontcolor=white:x=1100:y=30",
            )
            .arg(&out)
            .status()
            .unwrap();
        assert!(ok.success());
    }
    out
}

#[test]
fn missing_model_is_reported() {
    let err = OcrsReader::new(
        std::path::Path::new("/tidak/ada/det.onnx"),
        std::path::Path::new("/tidak/ada/rec.onnx"),
    )
    .err()
    .expect("harus gagal");
    assert!(err.to_string().contains("/tidak/ada/det.onnx"), "{err}");
}

#[test]
fn reads_lower_third() {
    let (Some(det), Some(rec)) = (env_path("VBRIDGE_OCR_DET"), env_path("VBRIDGE_OCR_REC")) else {
        return;
    };
    let reader = OcrsReader::new(&det, &rec).unwrap();
    let img = image::open(lower_third_png()).unwrap().into_rgb8();
    let lines = reader.read(&img).unwrap();
    let texts: Vec<&str> = lines.iter().map(|l| l.text.as_str()).collect();
    assert!(texts.contains(&"Narasumber: Ketua Komunitas"), "{texts:?}");
    assert!(texts.contains(&"takaloka.in"), "{texts:?}");
    let lt = lines
        .iter()
        .find(|l| l.text.starts_with("Narasumber"))
        .unwrap();
    // Kotak [x0, y0, x1, y1] dalam piksel gambar: teks di x=60, y=600.
    let [x0, y0, x1, y1] = lt.bbox;
    assert!(
        (50..=75).contains(&x0) && (590..=615).contains(&y0),
        "{:?}",
        lt.bbox
    );
    assert!(x1 > 500 && x1 < 700 && y1 > y0 && y1 < 660, "{:?}", lt.bbox);
}

#[test]
fn pipeline_reads_lower_third_video() {
    skip_without_fixtures!("lower_third.mp4");
    let (Some(det), Some(rec)) = (env_path("VBRIDGE_OCR_DET"), env_path("VBRIDGE_OCR_REC")) else {
        return;
    };
    let reader = OcrsReader::new(&det, &rec).unwrap();
    let out = tempfile::tempdir().unwrap();
    let a = vbridge_core::pipeline::analyze_with(
        &common::fixture("lower_third.mp4"),
        out.path(),
        &vbridge_core::pipeline::AnalyzeOptions {
            adaptive: true,
            ..Default::default()
        },
        &vbridge_core::pipeline::Engines {
            ocr: Some(&reader),
            ..Default::default()
        },
    )
    .unwrap();
    let all: Vec<&vbridge_core::timeline::ScreenText> = a
        .timeline
        .segments
        .iter()
        .flat_map(|s| &s.on_screen_text)
        .collect();
    let lt = all
        .iter()
        .find(|t| t.text == "Narasumber: Ketua Komunitas")
        .unwrap_or_else(|| panic!("{all:?}"));
    let [x0, y0, ..] = lt.bbox;
    assert!(
        (45..=80).contains(&x0) && (585..=620).contains(&y0),
        "{:?}",
        lt.bbox
    );
    assert!(all.iter().any(|t| t.text == "takaloka.in"), "{all:?}");
    // Tiap teks hanya sekali.
    assert_eq!(all.len(), 2, "{all:?}");
    // Berkas sementara OCR tidak tertinggal.
    let leftovers: Vec<_> = std::fs::read_dir(out.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with(".ocr-"))
        .collect();
    assert!(leftovers.is_empty());
}
