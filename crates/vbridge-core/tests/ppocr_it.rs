//! Tes PP-OCR asli. Jalan hanya dengan `--features onnx`; dilewati bila
//! `VBRIDGE_ORT_LIB`, `VBRIDGE_PPOCR_DET` atau `VBRIDGE_PPOCR_REC` kosong
//! (`ch_PP-OCRv3_det_infer.onnx`, `ch_PP-OCRv3_rec_infer.onnx`).
#![cfg(feature = "onnx")]

use std::path::PathBuf;
use std::process::Command;

use vbridge_core::ocr::TextReader;
use vbridge_core::ppocr::PpOcrReader;

fn env_path(var: &str) -> Option<PathBuf> {
    match std::env::var_os(var) {
        Some(v) if !v.is_empty() => Some(PathBuf::from(v)),
        _ => {
            eprintln!("dilewati: {var} kosong");
            None
        }
    }
}

#[test]
fn ppocr_reads_a_lower_third_and_a_big_bold_title() {
    let (Some(lib), Some(det), Some(rec)) = (
        env_path("VBRIDGE_ORT_LIB"),
        env_path("VBRIDGE_PPOCR_DET"),
        env_path("VBRIDGE_PPOCR_REC"),
    ) else {
        return;
    };
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("fixtures");
    std::fs::create_dir_all(&dir).unwrap();
    let png = dir.join("ppocr_title.png");
    let ok = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i"])
        .arg("color=c=0x334455:s=1280x720")
        .args(["-frames:v", "1", "-vf"])
        .arg(
            "drawtext=font=Sans:text='Narasumber\\: Ketua Komunitas':fontsize=40:fontcolor=white:x=60:y=600,\
             drawtext=font=Sans Bold:text='PROMO HARI INI':fontsize=110:fontcolor=yellow:borderw=6:bordercolor=black:x=120:y=200",
        )
        .arg(&png)
        .status()
        .unwrap();
    assert!(ok.success());
    vbridge_core::onnx::init_runtime(Some(&lib)).unwrap();
    let r = PpOcrReader::new(&det, &rec).unwrap();
    let img = image::open(&png).unwrap().to_rgb8();
    let lines = r.read(&img).unwrap();
    let all: Vec<String> = lines.iter().map(|l| l.text.to_lowercase()).collect();
    let joined = all.join(" | ");
    assert!(joined.contains("narasumber"), "{joined}");
    assert!(joined.contains("promo"), "{joined}");
    // Urutan baca atas ke bawah dan kotak di dalam gambar.
    let promo = all.iter().position(|t| t.contains("promo")).unwrap();
    let nara = all.iter().position(|t| t.contains("narasumber")).unwrap();
    assert!(promo < nara, "{joined}");
    assert!(lines.iter().all(|l| l.bbox[2] <= 1280 && l.bbox[3] <= 720));
}
