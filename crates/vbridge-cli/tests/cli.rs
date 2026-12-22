#[path = "../../vbridge-core/tests/common/mod.rs"]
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
