#[path = "../../vbridge-core/tests/common/mod.rs"]
#[macro_use]
mod common;

use assert_cmd::Command;
use common::fixture;

fn vbridge() -> Command {
    Command::cargo_bin("vbridge").unwrap()
}

#[test]
fn analyze_then_pack() {
    let out = tempfile::tempdir().unwrap();
    let video = fixture("three_scenes.mp4");
    let a = vbridge()
        .args(["analyze"])
        .arg(&video)
        .arg("-o")
        .arg(out.path())
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&a.get_output().stdout).to_string();
    assert!(stdout.contains("3 segmen"), "{stdout}");
    assert!(out.path().join("timeline.json").is_file());

    let payload = out.path().join("payload.json");
    let p = vbridge()
        .arg("pack")
        .arg(out.path())
        .args(["--model", "model-uji", "--max-images", "2", "-o"])
        .arg(&payload)
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&p.get_output().stdout).to_string();
    assert!(stdout.contains("2 gambar"), "{stdout}");
    let body: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&payload).unwrap()).unwrap();
    assert_eq!(body["model"], "model-uji");
    let images = body["messages"][0]["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|b| b["type"] == "image")
        .count();
    assert_eq!(images, 2);
}

#[test]
fn analyze_missing_video_fails_with_path_in_message() {
    let out = tempfile::tempdir().unwrap();
    let a = vbridge()
        .args(["analyze", "/tidak/ada/video.mp4", "-o"])
        .arg(out.path())
        .assert()
        .failure();
    let stderr = String::from_utf8_lossy(&a.get_output().stderr).to_string();
    assert!(stderr.contains("/tidak/ada/video.mp4"), "{stderr}");
}

#[test]
fn missing_video_is_reported_before_the_whisper_model_is_touched() {
    let out = tempfile::tempdir().unwrap();
    let a = vbridge()
        .args([
            "analyze",
            "/tidak/ada/video.mp4",
            "--whisper-model",
            "/x/ggml.bin",
            "-o",
        ])
        .arg(out.path())
        .assert()
        .failure();
    let stderr = String::from_utf8_lossy(&a.get_output().stderr).to_string();
    assert!(stderr.contains("/tidak/ada/video.mp4"), "{stderr}");
}

#[test]
fn whisper_prompt_needs_a_whisper_model() {
    let out = tempfile::tempdir().unwrap();
    let a = vbridge()
        .args(["analyze"])
        .arg(fixture("three_scenes.mp4"))
        .args(["--whisper-prompt", "Takaloka, Bojonegoro", "-o"])
        .arg(out.path())
        .assert()
        .failure();
    let stderr = String::from_utf8_lossy(&a.get_output().stderr).to_string();
    assert!(stderr.contains("--whisper-prompt"), "{stderr}");
    assert!(stderr.contains("--whisper-model"), "{stderr}");
}

#[test]
fn pack_requires_model() {
    let out = tempfile::tempdir().unwrap();
    vbridge()
        .arg("pack")
        .arg(out.path())
        .args(["-o", "x.json"])
        .assert()
        .failure();
}

#[test]
fn pack_without_timeline_explains_what_to_run_first() {
    let out = tempfile::tempdir().unwrap();
    let a = vbridge()
        .arg("pack")
        .arg(out.path())
        .args(["--model", "m", "-o"])
        .arg(out.path().join("p.json"))
        .assert()
        .failure();
    let stderr = String::from_utf8_lossy(&a.get_output().stderr).to_string();
    assert!(stderr.contains("vbridge analyze"), "{stderr}");
}

#[cfg(not(feature = "whisper"))]
#[test]
fn whisper_model_without_feature_says_how_to_build() {
    let out = tempfile::tempdir().unwrap();
    let a = vbridge()
        .arg("analyze")
        .arg(fixture("three_scenes.mp4"))
        .arg("-o")
        .arg(out.path())
        .args(["--whisper-model", "/x/ggml-base.bin"])
        .assert()
        .failure();
    let stderr = String::from_utf8_lossy(&a.get_output().stderr).to_string();
    assert!(stderr.contains("--features whisper"), "{stderr}");
}

#[cfg(feature = "whisper")]
#[test]
fn whisper_model_path_must_exist() {
    let out = tempfile::tempdir().unwrap();
    let a = vbridge()
        .arg("analyze")
        .arg(fixture("three_scenes.mp4"))
        .arg("-o")
        .arg(out.path())
        .args(["--whisper-model", "/x/ggml-base.bin"])
        .assert()
        .failure();
    let stderr = String::from_utf8_lossy(&a.get_output().stderr).to_string();
    assert!(stderr.contains("/x/ggml-base.bin"), "{stderr}");
}

fn timeline(dir: &std::path::Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(dir.join("timeline.json")).unwrap()).unwrap()
}

#[test]
fn adaptive_is_the_default_and_budget_pack_reports_tokens() {
    let out = tempfile::tempdir().unwrap();
    let a = vbridge()
        .arg("analyze")
        .arg(fixture("pan.mp4"))
        .arg("-o")
        .arg(out.path())
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&a.get_output().stdout).to_string();
    assert!(stdout.contains("profil dominan action"), "{stdout}");
    let tl = timeline(out.path());
    assert_eq!(tl["version"], "0.3");
    assert_eq!(tl["segments"][0]["profile"], "action");

    let payload = out.path().join("payload.json");
    let p = vbridge()
        .arg("pack")
        .arg(out.path())
        .args(["--model", "model-uji", "--budget", "1500", "-o"])
        .arg(&payload)
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&p.get_output().stdout).to_string();
    assert!(stdout.contains("anggaran 1500"), "{stdout}");
    assert!(stdout.contains("token per menit"), "{stdout}");
    assert!(payload.is_file());
}

#[test]
fn fixed_sampler_matches_phase1() {
    let out = tempfile::tempdir().unwrap();
    vbridge()
        .arg("analyze")
        .arg(fixture("three_scenes.mp4"))
        .arg("-o")
        .arg(out.path())
        .args(["--sampler", "fixed"])
        .assert()
        .success();
    let tl = timeline(out.path());
    assert_eq!(tl["version"], "0.1");
    assert_eq!(tl["segments"][0]["frames"][0]["path"], "frames/000000.jpg");
    assert_eq!(tl["segments"][0]["frames"][0]["w"], 320);
}

#[test]
fn budget_too_small_explains_the_minimum() {
    let out = tempfile::tempdir().unwrap();
    vbridge()
        .arg("analyze")
        .arg(fixture("three_scenes.mp4"))
        .arg("-o")
        .arg(out.path())
        .assert()
        .success();
    let p = vbridge()
        .arg("pack")
        .arg(out.path())
        .args(["--model", "m", "--budget", "5", "-o"])
        .arg(out.path().join("p.json"))
        .assert()
        .failure();
    let stderr = String::from_utf8_lossy(&p.get_output().stderr).to_string();
    assert!(stderr.contains("terlalu kecil"), "{stderr}");
}

#[cfg(not(feature = "onnx"))]
#[test]
fn onnx_models_without_feature_say_how_to_build() {
    for flag in ["--vad-model", "--face-model"] {
        let out = tempfile::tempdir().unwrap();
        let a = vbridge()
            .arg("analyze")
            .arg(fixture("three_scenes.mp4"))
            .arg("-o")
            .arg(out.path())
            .args([flag, "/x/model.onnx"])
            .assert()
            .failure();
        let stderr = String::from_utf8_lossy(&a.get_output().stderr).to_string();
        assert!(stderr.contains("--features onnx"), "{flag}: {stderr}");
    }
}

#[cfg(feature = "onnx")]
#[test]
fn onnx_model_path_must_exist() {
    let out = tempfile::tempdir().unwrap();
    let a = vbridge()
        .arg("analyze")
        .arg(fixture("three_scenes.mp4"))
        .arg("-o")
        .arg(out.path())
        .args(["--face-model", "/x/wajah.onnx"])
        .assert()
        .failure();
    let stderr = String::from_utf8_lossy(&a.get_output().stderr).to_string();
    assert!(stderr.contains("/x/wajah.onnx"), "{stderr}");
}

#[test]
fn detectors_need_adaptive_sampler() {
    let out = tempfile::tempdir().unwrap();
    let a = vbridge()
        .arg("analyze")
        .arg(fixture("three_scenes.mp4"))
        .arg("-o")
        .arg(out.path())
        .args(["--sampler", "fixed", "--face-model", "/x/wajah.onnx"])
        .assert()
        .failure();
    let stderr = String::from_utf8_lossy(&a.get_output().stderr).to_string();
    assert!(stderr.contains("--sampler adaptive"), "{stderr}");
}

#[test]
fn onnxruntime_without_a_model_is_rejected() {
    let out = tempfile::tempdir().unwrap();
    let a = vbridge()
        .arg("analyze")
        .arg(fixture("three_scenes.mp4"))
        .arg("-o")
        .arg(out.path())
        .args(["--onnxruntime", "/x/libonnxruntime.so"])
        .assert()
        .failure();
    let stderr = String::from_utf8_lossy(&a.get_output().stderr).to_string();
    assert!(stderr.contains("--vad-model"), "{stderr}");
}

fn tokens_per_min(stdout: &str) -> f64 {
    let before = stdout.split(" token per menit").next().unwrap();
    before
        .rsplit(' ')
        .next()
        .unwrap()
        .replace(',', "")
        .parse()
        .unwrap()
}

fn analyze_and_pack(video: &str, sampler: &str, pack_args: &[&str]) -> String {
    let out = tempfile::tempdir().unwrap();
    vbridge()
        .arg("analyze")
        .arg(fixture(video))
        .arg("-o")
        .arg(out.path())
        .args(["--sampler", sampler])
        .assert()
        .success();
    let p = vbridge()
        .arg("pack")
        .arg(out.path())
        .args(["--model", "m", "-o"])
        .arg(out.path().join("p.json"))
        .args(pack_args)
        .assert()
        .success();
    String::from_utf8_lossy(&p.get_output().stdout).to_string()
}

#[test]
fn adaptive_pack_defaults_to_phase1_cost() {
    let adaptive = analyze_and_pack("pan.mp4", "adaptive", &[]);
    let fixed = analyze_and_pack("pan.mp4", "fixed", &[]);
    assert!(adaptive.contains("setara Fase 1"), "{adaptive}");
    assert!(!fixed.contains("anggaran"), "{fixed}");
    assert!(
        tokens_per_min(&adaptive) <= tokens_per_min(&fixed),
        "{adaptive}\n{fixed}"
    );
}

#[test]
fn no_budget_flag_turns_the_default_off() {
    let s = analyze_and_pack("pan.mp4", "adaptive", &["--no-budget"]);
    assert!(!s.contains("anggaran"), "{s}");
    assert!(s.contains("(0 dibuang)"), "{s}");
}

fn analyze_fails(args: &[&str]) -> String {
    let out = tempfile::tempdir().unwrap();
    let a = vbridge()
        .arg("analyze")
        .arg(fixture("three_scenes.mp4"))
        .arg("-o")
        .arg(out.path())
        .args(args)
        .assert()
        .failure();
    String::from_utf8_lossy(&a.get_output().stderr).to_string()
}

#[test]
fn ocr_models_come_as_a_pair() {
    let e = analyze_fails(&["--ocr-det-model", "/x/det.onnx"]);
    assert!(e.contains("--ocr-rec-model"), "{e}");
    let e = analyze_fails(&["--ocr-rec-model", "/x/rec.onnx"]);
    assert!(e.contains("--ocr-det-model"), "{e}");
}

#[test]
fn ocr_needs_adaptive_sampler() {
    let e = analyze_fails(&[
        "--sampler",
        "fixed",
        "--ocr-det-model",
        "/x/det.onnx",
        "--ocr-rec-model",
        "/x/rec.onnx",
    ]);
    assert!(e.contains("--sampler adaptive"), "{e}");
}

#[test]
fn unknown_ocr_engine_is_rejected() {
    let e = analyze_fails(&["--ocr-engine", "tesseract"]);
    assert!(e.contains("ppocr") && e.contains("ocrs"), "{e}");
}

#[cfg(not(feature = "onnx"))]
#[test]
fn ppocr_without_onnx_feature_says_how_to_build() {
    let e = analyze_fails(&[
        "--ocr-engine",
        "ppocr",
        "--ocr-det-model",
        "/x/det.onnx",
        "--ocr-rec-model",
        "/x/rec.onnx",
    ]);
    assert!(e.contains("--features onnx"), "{e}");
}

#[cfg(feature = "onnx")]
#[test]
fn ppocr_model_path_must_exist() {
    let e = analyze_fails(&[
        "--ocr-engine",
        "ppocr",
        "--ocr-det-model",
        "/x/det.onnx",
        "--ocr-rec-model",
        "/x/rec.onnx",
    ]);
    assert!(e.contains("/x/det.onnx"), "{e}");
}

#[cfg(not(feature = "ocr"))]
#[test]
fn ocr_models_without_feature_say_how_to_build() {
    let e = analyze_fails(&[
        "--ocr-det-model",
        "/x/det.onnx",
        "--ocr-rec-model",
        "/x/rec.onnx",
    ]);
    assert!(e.contains("--features ocr"), "{e}");
}

#[cfg(feature = "ocr")]
#[test]
fn ocr_model_path_must_exist() {
    let e = analyze_fails(&[
        "--ocr-det-model",
        "/x/det.onnx",
        "--ocr-rec-model",
        "/x/rec.onnx",
    ]);
    assert!(e.contains("/x/det.onnx"), "{e}");
}

#[cfg(feature = "ocr")]
#[test]
fn ocr_reads_screen_text_end_to_end() {
    skip_without_fixtures!("lower_third.mp4");
    let (Some(det), Some(rec)) = (
        std::env::var_os("VBRIDGE_OCR_DET"),
        std::env::var_os("VBRIDGE_OCR_REC"),
    ) else {
        eprintln!("dilewati: VBRIDGE_OCR_DET/VBRIDGE_OCR_REC kosong");
        return;
    };
    let out = tempfile::tempdir().unwrap();
    let a = vbridge()
        .arg("analyze")
        .arg(fixture("lower_third.mp4"))
        .arg("-o")
        .arg(out.path())
        .arg("--ocr-det-model")
        .arg(det)
        .arg("--ocr-rec-model")
        .arg(rec)
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&a.get_output().stdout).to_string();
    assert!(stdout.contains("2 teks layar"), "{stdout}");
    let tl = timeline(out.path());
    let texts: Vec<&str> = tl["segments"][0]["on_screen_text"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["text"].as_str().unwrap())
        .collect();
    assert!(texts.contains(&"Narasumber: Ketua Komunitas"), "{texts:?}");
}

#[test]
fn diarize_flag_finds_two_speakers() {
    skip_without_fixtures!("two_voices.mp4");
    let out = tempfile::tempdir().unwrap();
    let a = vbridge()
        .arg("analyze")
        .arg(fixture("two_voices.mp4"))
        .arg("-o")
        .arg(out.path())
        .arg("--diarize")
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&a.get_output().stdout).to_string();
    assert!(stdout.contains("2 pembicara"), "{stdout}");
    let tl = timeline(out.path());
    assert_eq!(tl["speakers"].as_array().unwrap().len(), 2);
}

#[test]
fn diarize_needs_adaptive_sampler() {
    let e = analyze_fails(&["--sampler", "fixed", "--diarize"]);
    assert!(e.contains("--sampler adaptive"), "{e}");
}

#[test]
fn num_speakers_must_be_positive() {
    let e = analyze_fails(&["--num-speakers", "0"]);
    assert!(
        e.contains("--num-speakers") && !e.contains("unexpected argument"),
        "{e}"
    );
}

#[cfg(not(feature = "onnx"))]
#[test]
fn speaker_model_without_feature_says_how_to_build() {
    let e = analyze_fails(&["--speaker-model", "/x/cam.onnx"]);
    assert!(e.contains("--features onnx"), "{e}");
}

#[cfg(feature = "onnx")]
#[test]
fn speaker_model_path_must_exist() {
    let e = analyze_fails(&["--speaker-model", "/x/cam.onnx"]);
    assert!(e.contains("/x/cam.onnx"), "{e}");
}

fn analyze_stdout(
    video: &str,
    out: &std::path::Path,
    extra: &[&str],
    env: &[(&str, &std::path::Path)],
) -> String {
    let mut cmd = vbridge();
    cmd.arg("analyze")
        .arg(fixture(video))
        .arg("-o")
        .arg(out)
        .args(extra);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let a = cmd.assert().success();
    String::from_utf8_lossy(&a.get_output().stdout).to_string()
}

#[test]
fn second_analyze_reuses_the_cache() {
    let cache = tempfile::tempdir().unwrap();
    let dir = cache.path().to_str().unwrap();
    let (o1, o2) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let first = analyze_stdout("three_scenes.mp4", o1.path(), &["--cache-dir", dir], &[]);
    assert!(first.contains("Cache: 0 hasil dipakai ulang"), "{first}");
    let second = analyze_stdout("three_scenes.mp4", o2.path(), &["--cache-dir", dir], &[]);
    assert!(second.contains(", 0 dihitung"), "{second}");
    assert_eq!(timeline(o1.path()), timeline(o2.path()));
}

#[cfg(target_os = "linux")]
#[test]
fn default_cache_lives_under_xdg_cache_home_and_no_cache_writes_nothing() {
    let home = tempfile::tempdir().unwrap();
    let out = tempfile::tempdir().unwrap();
    let env = [("XDG_CACHE_HOME", home.path())];
    let s = analyze_stdout("three_scenes.mp4", out.path(), &["--no-cache"], &env);
    assert!(!s.contains("Cache:"), "{s}");
    assert!(!home.path().join("vbridge").exists());
    analyze_stdout("three_scenes.mp4", out.path(), &[], &env);
    assert!(home.path().join("vbridge").join("scdet").is_dir());
}

#[test]
fn cache_dir_and_no_cache_conflict() {
    let out = tempfile::tempdir().unwrap();
    vbridge()
        .arg("analyze")
        .arg(fixture("three_scenes.mp4"))
        .arg("-o")
        .arg(out.path())
        .args(["--no-cache", "--cache-dir", "/tmp/x"])
        .assert()
        .failure();
}

#[test]
fn gpu_flag_reports_devices_and_falls_back_to_cpu() {
    let out = tempfile::tempdir().unwrap();
    let s = analyze_stdout(
        "three_scenes.mp4",
        out.path(),
        &["--gpu", "--no-cache"],
        &[],
    );
    assert!(s.contains("Perangkat: decode auto"), "{s}");
    let out2 = tempfile::tempdir().unwrap();
    let video = fixture("three_scenes.mp4");
    let info = vbridge_core::probe::probe(&video).unwrap();
    if !vbridge_core::gpu::works(&video, info.video_stream, vbridge_core::gpu::Hwaccel::Cuda) {
        let s = analyze_stdout(
            "three_scenes.mp4",
            out2.path(),
            &["--hwaccel", "cuda", "--no-cache"],
            &[],
        );
        assert!(s.contains("Perangkat: decode CPU"), "{s}");
    }
    assert!(s.contains("Whisper "), "{s}");
}

#[test]
fn missing_hwaccel_is_a_note_not_a_failure() {
    let video = fixture("three_scenes.mp4");
    let info = vbridge_core::probe::probe(&video).unwrap();
    if vbridge_core::gpu::works(&video, info.video_stream, vbridge_core::gpu::Hwaccel::Cuda) {
        return;
    }
    let out = tempfile::tempdir().unwrap();
    let s = analyze_stdout(
        "three_scenes.mp4",
        out.path(),
        &["--hwaccel", "cuda", "--no-cache"],
        &[],
    );
    assert!(
        s.contains("Catatan: decode GPU (cuda) tidak bisa dipakai"),
        "{s}"
    );
    assert!(s.contains("3 segmen"), "{s}");
}

#[test]
fn unknown_hwaccel_and_onnx_device_are_rejected() {
    let out = tempfile::tempdir().unwrap();
    for args in [["--hwaccel", "nvenc"], ["--onnx-device", "npu"]] {
        let a = vbridge()
            .arg("analyze")
            .arg(fixture("three_scenes.mp4"))
            .arg("-o")
            .arg(out.path())
            .args(args)
            .assert()
            .failure();
        let e = String::from_utf8_lossy(&a.get_output().stderr).to_string();
        assert!(e.contains(args[1]), "{e}");
    }
}

/// Server HTTP palsu: menjawab `responses` berurutan (status, badan JSON),
/// satu per koneksi, dan mengembalikan permintaan yang diterima (baris awal,
/// header huruf kecil, badan).
/// Permintaan yang diterima: baris awal, header (nama huruf kecil), badan.
pub type Request = (String, Vec<(String, String)>, Vec<u8>);

pub struct FakeApi {
    pub url: String,
    handle: std::thread::JoinHandle<Vec<Request>>,
}

impl FakeApi {
    pub fn start(responses: Vec<(u16, String)>) -> Self {
        use std::io::{BufRead, BufReader, Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let mut got = Vec::new();
            for (status, body) in responses {
                let (stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut first = String::new();
                reader.read_line(&mut first).unwrap();
                let mut headers = Vec::new();
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    let line = line.trim_end();
                    if line.is_empty() {
                        break;
                    }
                    let (k, v) = line.split_once(':').unwrap();
                    headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
                }
                let len: usize = headers
                    .iter()
                    .find(|(k, _)| k == "content-length")
                    .map(|(_, v)| v.parse().unwrap())
                    .unwrap_or(0);
                let mut buf = vec![0u8; len];
                reader.read_exact(&mut buf).unwrap();
                let mut stream = stream;
                write!(
                    stream,
                    "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
                got.push((first.trim_end().to_string(), headers, buf));
            }
            got
        });
        Self { url, handle }
    }

    pub fn requests(self) -> Vec<Request> {
        self.handle.join().unwrap()
    }
}

fn header<'a>(h: &'a [(String, String)], k: &str) -> Option<&'a str> {
    h.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str())
}

fn no_proxy(cmd: &mut Command) -> &mut Command {
    for k in [
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "ALL_PROXY",
        "all_proxy",
    ] {
        cmd.env_remove(k);
    }
    cmd
}

#[test]
fn pack_for_gemini_writes_generate_content_body() {
    let out = tempfile::tempdir().unwrap();
    analyze_stdout("three_scenes.mp4", out.path(), &["--no-cache"], &[]);
    let payload = out.path().join("gemini.json");
    let p = vbridge()
        .arg("pack")
        .arg(out.path())
        .args(["--target", "gemini", "--model", "gemini-uji", "-o"])
        .arg(&payload)
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&p.get_output().stdout).to_string();
    assert!(
        stdout.contains("models/gemini-uji:generateContent"),
        "{stdout}"
    );
    let body: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&payload).unwrap()).unwrap();
    assert!(
        body["contents"][0]["parts"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p.get("inline_data").is_some())
    );

    // Video langsung: file_data, tanpa gambar.
    let p = vbridge()
        .arg("pack")
        .arg(out.path())
        .args([
            "--target",
            "gemini",
            "--model",
            "g",
            "--video-uri",
            "https://contoh/files/1",
            "--low-res",
            "-o",
        ])
        .arg(&payload)
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&p.get_output().stdout).to_string();
    assert!(stdout.contains("0 gambar"), "{stdout}");
    let body: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&payload).unwrap()).unwrap();
    assert_eq!(
        body["contents"][0]["parts"][0]["file_data"]["file_uri"],
        "https://contoh/files/1"
    );
    assert_eq!(
        body["contents"][0]["parts"][0]["file_data"]["mime_type"],
        "video/mp4"
    );
    assert_eq!(
        body["generationConfig"]["mediaResolution"],
        "MEDIA_RESOLUTION_LOW"
    );
}

#[test]
fn video_uri_needs_gemini_target() {
    let out = tempfile::tempdir().unwrap();
    analyze_stdout("three_scenes.mp4", out.path(), &["--no-cache"], &[]);
    vbridge()
        .arg("pack")
        .arg(out.path())
        .args(["--model", "m", "--video-uri", "https://x/1", "-o"])
        .arg(out.path().join("p.json"))
        .assert()
        .failure();
}

#[test]
fn send_posts_claude_payload_and_prints_the_answer() {
    let dir = tempfile::tempdir().unwrap();
    let payload = dir.path().join("p.json");
    std::fs::write(&payload, r#"{"model":"m","max_tokens":10,"messages":[]}"#).unwrap();
    let api = FakeApi::start(vec![(
        200,
        r#"{"type":"message","content":[{"type":"text","text":"Jawaban uji"}],"stop_reason":"end_turn","usage":{"input_tokens":7,"output_tokens":2}}"#.into(),
    )]);
    let answer = dir.path().join("a.json");
    let a = no_proxy(&mut vbridge())
        .env("ANTHROPIC_API_KEY", "kunci-uji")
        .arg("send")
        .arg(&payload)
        .args(["--endpoint", &api.url, "--out"])
        .arg(&answer)
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&a.get_output().stdout).to_string();
    assert_eq!(stdout.trim(), "Jawaban uji");
    let stderr = String::from_utf8_lossy(&a.get_output().stderr).to_string();
    assert!(stderr.contains("7 token masuk"), "{stderr}");
    let reqs = api.requests();
    let (first, headers, body) = &reqs[0];
    assert_eq!(first, "POST /v1/messages HTTP/1.1");
    assert_eq!(header(headers, "x-api-key"), Some("kunci-uji"));
    assert_eq!(header(headers, "anthropic-version"), Some("2023-06-01"));
    assert_eq!(body.as_slice(), std::fs::read(&payload).unwrap().as_slice());
    assert!(
        std::fs::read_to_string(&answer)
            .unwrap()
            .contains("Jawaban uji")
    );
}

#[test]
fn send_gemini_uses_model_in_the_url_and_reports_api_errors() {
    let dir = tempfile::tempdir().unwrap();
    let payload = dir.path().join("p.json");
    std::fs::write(&payload, r#"{"contents":[]}"#).unwrap();
    let api = FakeApi::start(vec![(
        400,
        r#"{"error":{"code":400,"message":"Request payload size exceeds the limit","status":"INVALID_ARGUMENT"}}"#.into(),
    )]);
    let a = no_proxy(&mut vbridge())
        .env("GEMINI_API_KEY", "g-kunci")
        .arg("send")
        .arg(&payload)
        .args([
            "--target",
            "gemini",
            "--model",
            "gemini-uji",
            "--endpoint",
            &api.url,
        ])
        .assert()
        .failure();
    let stderr = String::from_utf8_lossy(&a.get_output().stderr).to_string();
    assert!(
        stderr.contains("INVALID_ARGUMENT") && stderr.contains("payload size"),
        "{stderr}"
    );
    let reqs = api.requests();
    assert_eq!(
        reqs[0].0,
        "POST /v1beta/models/gemini-uji:generateContent HTTP/1.1"
    );
    assert_eq!(header(&reqs[0].1, "x-goog-api-key"), Some("g-kunci"));
}

#[test]
fn send_without_api_key_says_which_variable() {
    let dir = tempfile::tempdir().unwrap();
    let payload = dir.path().join("p.json");
    std::fs::write(&payload, "{}").unwrap();
    let a = vbridge()
        .env_remove("ANTHROPIC_API_KEY")
        .arg("send")
        .arg(&payload)
        .args(["--endpoint", "http://127.0.0.1:9"])
        .assert()
        .failure();
    let stderr = String::from_utf8_lossy(&a.get_output().stderr).to_string();
    assert!(stderr.contains("ANTHROPIC_API_KEY"), "{stderr}");
}

/// Timeline sintetis video `duration` detik, segmen 30 s, satu frame 640x360 per segmen.
fn synthetic_long(dir: &std::path::Path, duration: f64) {
    use vbridge_core::timeline::{FrameRef, MediaSection, Segment, Timeline};
    use vbridge_core::transcribe::TranscriptSegment;
    std::fs::create_dir_all(dir.join("frames")).unwrap();
    let img = image::RgbImage::from_pixel(640, 360, image::Rgb([30, 60, 200]));
    let n = (duration / 30.0).ceil() as u32;
    let segments = (0..n)
        .map(|i| {
            let rel = format!("frames/{i:06}_00.jpg");
            img.save(dir.join(&rel)).unwrap();
            let start = i as f64 * 30.0;
            Segment {
                id: i,
                shot_id: i,
                start_s: start,
                end_s: (start + 30.0).min(duration),
                profile: Some(vbridge_core::profile::Profile::Cinematic),
                frames: vec![FrameRef {
                    t_s: start + 1.0,
                    path: rel,
                    w: 640,
                    h: 360,
                    reason: "awal_shot".into(),
                }],
                transcript: vec![TranscriptSegment {
                    start_s: start + 2.0,
                    end_s: start + 4.0,
                    speaker: None,
                    text: format!("kalimat nomor {i}"),
                }],
                ..Default::default()
            }
        })
        .collect();
    let tl = Timeline {
        version: "0.3".into(),
        media: MediaSection {
            file: "panjang.mp4".into(),
            duration_s: duration,
            width: 1280,
            height: 720,
            audio_tracks: 1,
            ..Default::default()
        },
        speakers: Vec::new(),
        segments,
    };
    std::fs::write(dir.join("timeline.json"), serde_json::to_vec(&tl).unwrap()).unwrap();
}

fn claude_answer(text: &str) -> String {
    serde_json::json!({"type": "message", "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn", "usage": {"input_tokens": 10, "output_tokens": 5}})
    .to_string()
}

#[test]
fn pack_overview_and_detail_stages() {
    let dir = tempfile::tempdir().unwrap();
    synthetic_long(dir.path(), 1500.0);
    let p1 = dir.path().join("p1.json");
    vbridge()
        .arg("pack")
        .arg(dir.path())
        .args([
            "--model",
            "m",
            "--stage",
            "overview",
            "--prompt",
            "Kapan kalimat 21?",
            "-o",
        ])
        .arg(&p1)
        .assert()
        .success();
    let body = std::fs::read_to_string(&p1).unwrap();
    assert!(
        body.contains("=== Potongan 5: 1200 s sampai 1500 s ==="),
        "potongan"
    );
    assert!(body.contains("\\\"rentang\\\""));

    // Jawaban tahap 1 yang disimpan `send --out`, dibaca --ranges-from.
    let answer = dir.path().join("a1.json");
    std::fs::write(
        &answer,
        claude_answer("Mungkin di sini.\n{\"rentang\": [[630, 650]]}"),
    )
    .unwrap();
    let p2 = dir.path().join("p2.json");
    let a = vbridge()
        .arg("pack")
        .arg(dir.path())
        .args([
            "--model",
            "m",
            "--stage",
            "detail",
            "--prompt",
            "Kapan kalimat 21?",
            "--ranges-from",
        ])
        .arg(&answer)
        .arg("-o")
        .arg(&p2)
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&a.get_output().stdout).to_string();
    assert!(stdout.contains("2 gambar"), "{stdout}");
    let body = std::fs::read_to_string(&p2).unwrap();
    assert!(body.contains("kalimat nomor 21") && body.contains("kalimat nomor 20"));
    assert!(!body.contains("kalimat nomor 3\"") && !body.contains("kalimat nomor 22"));

    // --ranges langsung, dan detail tanpa rentang ditolak.
    vbridge()
        .arg("pack")
        .arg(dir.path())
        .args([
            "--model",
            "m",
            "--stage",
            "detail",
            "--ranges",
            "10:00-10:30",
            "-o",
        ])
        .arg(&p2)
        .assert()
        .success();
    vbridge()
        .arg("pack")
        .arg(dir.path())
        .args(["--model", "m", "--stage", "detail", "-o"])
        .arg(&p2)
        .assert()
        .failure();
}

#[test]
fn ask_runs_two_stages_for_a_long_video() {
    let dir = tempfile::tempdir().unwrap();
    synthetic_long(dir.path(), 1500.0);
    let api = FakeApi::start(vec![
        (
            200,
            claude_answer("Bagian penting di menit 10.\n{\"rentang\": [[600, 660]]}"),
        ),
        (200, claude_answer("Kalimat 21 di detik 632.")),
    ]);
    let a = no_proxy(&mut vbridge())
        .env("ANTHROPIC_API_KEY", "k")
        .arg("ask")
        .arg(dir.path())
        .args([
            "--model",
            "m",
            "--prompt",
            "Kapan kalimat 21?",
            "--endpoint",
            &api.url,
        ])
        .assert()
        .success();
    let stdout = String::from_utf8_lossy(&a.get_output().stdout).to_string();
    let stderr = String::from_utf8_lossy(&a.get_output().stderr).to_string();
    assert_eq!(stdout.trim(), "Kalimat 21 di detik 632.");
    assert!(
        stderr.contains("Tahap 1") && stderr.contains("600.0 s sampai 660.0 s"),
        "{stderr}"
    );
    let reqs = api.requests();
    let first = String::from_utf8_lossy(&reqs[0].2).to_string();
    let second = String::from_utf8_lossy(&reqs[1].2).to_string();
    assert!(first.contains("Potongan 1") && first.contains("kalimat nomor 0"));
    assert!(second.contains("tahap 2") && second.contains("kalimat nomor 20"));
    assert!(!second.contains("kalimat nomor 0\""));
}

#[test]
fn ask_short_video_is_one_request() {
    let dir = tempfile::tempdir().unwrap();
    synthetic_long(dir.path(), 300.0);
    let api = FakeApi::start(vec![(200, claude_answer("Satu tahap."))]);
    let a = no_proxy(&mut vbridge())
        .env("ANTHROPIC_API_KEY", "k")
        .arg("ask")
        .arg(dir.path())
        .args([
            "--model",
            "m",
            "--prompt",
            "Apa isinya?",
            "--endpoint",
            &api.url,
        ])
        .assert()
        .success();
    assert_eq!(
        String::from_utf8_lossy(&a.get_output().stdout).trim(),
        "Satu tahap."
    );
    assert_eq!(api.requests().len(), 1);
}

/// Server `vbridge serve` di port acak; dihentikan saat dibuang.
struct Served {
    child: std::process::Child,
    base: String,
}

impl Drop for Served {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn serve(data: &std::path::Path, extra: &[&str]) -> Served {
    use std::io::BufRead;
    let mut child = std::process::Command::new(assert_cmd::cargo::cargo_bin("vbridge"))
        .args(["serve", "--addr", "127.0.0.1:0", "--no-cache", "--data-dir"])
        .arg(data)
        .args(extra)
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    std::io::BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    let base = line.trim().rsplit(' ').next().unwrap().to_string();
    assert!(base.starts_with("http://127.0.0.1:"), "{line}");
    Served { child, base }
}

/// Permintaan HTTP/1.1 sederhana; kembalikan status dan badan.
fn http(method: &str, url: &str, headers: &[(&str, &str)], body: &[u8]) -> (u16, Vec<u8>) {
    use std::io::{Read, Write};
    let rest = url.strip_prefix("http://").unwrap();
    let (host, path) = rest
        .split_once('/')
        .map(|(h, p)| (h, format!("/{p}")))
        .unwrap();
    let mut s = std::net::TcpStream::connect(host).unwrap();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n");
    let has_len = headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("content-length"));
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if !has_len {
        req.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    req.push_str("\r\n");
    s.write_all(req.as_bytes()).unwrap();
    let _ = s.write_all(body);
    let mut buf = Vec::new();
    let _ = s.read_to_end(&mut buf);
    let split = buf.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let head = String::from_utf8_lossy(&buf[..split]).to_string();
    let status: u16 = head.split(' ').nth(1).unwrap().parse().unwrap();
    let mut body = buf[split + 4..].to_vec();
    if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        body = dechunk(&body);
    }
    (status, body)
}

fn dechunk(mut b: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let nl = b.windows(2).position(|w| w == b"\r\n").unwrap();
        let n = usize::from_str_radix(std::str::from_utf8(&b[..nl]).unwrap().trim(), 16).unwrap();
        if n == 0 {
            return out;
        }
        out.extend_from_slice(&b[nl + 2..nl + 2 + n]);
        b = &b[nl + 4 + n..];
    }
}

fn json_of(b: &[u8]) -> serde_json::Value {
    serde_json::from_slice(b).unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(b)))
}

fn wait_done(base: &str, id: &str, auth: &[(&str, &str)]) -> serde_json::Value {
    for _ in 0..600 {
        let (_, b) = http("GET", &format!("{base}/v1/jobs/{id}"), auth, b"");
        let v = json_of(&b);
        if v["status"] == "done" || v["status"] == "failed" {
            return v;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    panic!("job {id} tidak selesai");
}

#[test]
fn http_server_upload_analyze_and_pack() {
    let data = tempfile::tempdir().unwrap();
    let srv = serve(data.path(), &["--token", "rahasia"]);
    let auth = [("Authorization", "Bearer rahasia")];
    let base = &srv.base;

    let (st, _) = http("GET", &format!("{base}/health"), &[], b"");
    assert_eq!(st, 200);
    let video = std::fs::read(fixture("three_scenes.mp4")).unwrap();
    let (st, _) = http("POST", &format!("{base}/v1/jobs?name=a.mp4"), &[], &video);
    assert_eq!(st, 401);
    let (st, _) = http(
        "POST",
        &format!("{base}/v1/jobs"),
        &[("Authorization", "Bearer salah")],
        &video,
    );
    assert_eq!(st, 401);

    let (st, b) = http(
        "POST",
        &format!("{base}/v1/jobs?name=tiga%20adegan.mp4"),
        &auth,
        &video,
    );
    assert_eq!(st, 202, "{}", String::from_utf8_lossy(&b));
    let id = json_of(&b)["id"].as_str().unwrap().to_string();
    let job = wait_done(base, &id, &auth);
    assert_eq!(job["status"], "done", "{job}");
    assert_eq!(job["name"], "tiga adegan.mp4");
    assert_eq!(job["summary"]["segments"], 3);

    let (st, b) = http("GET", &format!("{base}/v1/jobs/{id}/timeline"), &auth, b"");
    assert_eq!(st, 200);
    let tl = json_of(&b);
    let frame = tl["segments"][0]["frames"][0]["path"].as_str().unwrap();
    let name = frame.strip_prefix("frames/").unwrap();
    let (st, b) = http(
        "GET",
        &format!("{base}/v1/jobs/{id}/frames/{name}"),
        &auth,
        b"",
    );
    assert_eq!(st, 200);
    assert!(b.starts_with(&[0xFF, 0xD8, 0xFF]));
    for bad in ["..%2Ftimeline.json", "../timeline.json", "timeline.json"] {
        let (st, _) = http(
            "GET",
            &format!("{base}/v1/jobs/{id}/frames/{bad}"),
            &auth,
            b"",
        );
        assert_eq!(st, 404, "{bad}");
    }

    let (st, b) = http(
        "POST",
        &format!("{base}/v1/jobs/{id}/pack"),
        &auth,
        br#"{"model": "m", "prompt": "Apa isinya?"}"#,
    );
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&b));
    assert_eq!(json_of(&b)["model"], "m");
    let (st, b) = http(
        "POST",
        &format!("{base}/v1/jobs/{id}/pack"),
        &auth,
        br#"{"model": "g", "target": "gemini"}"#,
    );
    assert_eq!(st, 200);
    assert!(json_of(&b)["contents"].is_array());
    let (st, b) = http(
        "POST",
        &format!("{base}/v1/jobs/{id}/pack"),
        &auth,
        br#"{"prompt": "x"}"#,
    );
    assert_eq!(st, 400);
    assert!(String::from_utf8_lossy(&b).contains("model"));

    let (st, b) = http("GET", &format!("{base}/v1/jobs"), &auth, b"");
    assert_eq!(st, 200);
    assert_eq!(json_of(&b)["jobs"].as_array().unwrap().len(), 1);
    let (st, _) = http("DELETE", &format!("{base}/v1/jobs/{id}"), &auth, b"");
    assert_eq!(st, 200);
    let (st, _) = http("GET", &format!("{base}/v1/jobs/{id}"), &auth, b"");
    assert_eq!(st, 404);
    assert!(!data.path().join("jobs").join(&id).exists());
}

#[test]
fn http_server_rejects_big_empty_and_broken_uploads() {
    let data = tempfile::tempdir().unwrap();
    let srv = serve(data.path(), &["--max-upload-mb", "1"]);
    let base = &srv.base;
    let (st, _) = http(
        "POST",
        &format!("{base}/v1/jobs"),
        &[("Content-Length", "5000000")],
        b"",
    );
    assert_eq!(st, 413);
    let (st, _) = http("POST", &format!("{base}/v1/jobs"), &[], b"");
    assert_eq!(st, 400);
    let (st, b) = http(
        "POST",
        &format!("{base}/v1/jobs?name=x.mp4"),
        &[],
        b"bukan video sama sekali",
    );
    assert_eq!(st, 202);
    let id = json_of(&b)["id"].as_str().unwrap().to_string();
    let job = wait_done(base, &id, &[]);
    assert_eq!(job["status"], "failed");
    assert!(job["error"].as_str().unwrap().len() > 3, "{job}");
    let (st, _) = http("GET", &format!("{base}/v1/jobs/{id}/timeline"), &[], b"");
    assert_eq!(st, 409);
    let (st, _) = http("GET", &format!("{base}/v1/jobs/zzz"), &[], b"");
    assert_eq!(st, 404);
}
