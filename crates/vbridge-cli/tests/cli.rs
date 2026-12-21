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
