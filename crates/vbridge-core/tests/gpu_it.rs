//! Decode GPU (Fase 4): hwaccel yang diminta tetapi tidak ada jatuh ke CPU.

mod common;

use common::fixture;
use vbridge_core::gpu::{Hwaccel, works};
use vbridge_core::pipeline::{AnalyzeOptions, Engines, analyze_with};
use vbridge_core::probe::probe;
use vbridge_core::visual::{proxy_stats, proxy_stats_with};

fn timeline(hw: Hwaccel, adaptive: bool) -> (serde_json::Value, Vec<String>) {
    let out = tempfile::tempdir().unwrap();
    let opts = AnalyzeOptions {
        adaptive,
        hwaccel: hw,
        ..AnalyzeOptions::default()
    };
    let a = analyze_with(
        &fixture("three_scenes.mp4"),
        out.path(),
        &opts,
        &Engines::default(),
    )
    .unwrap();
    (serde_json::to_value(&a.timeline).unwrap(), a.notes)
}

#[test]
fn missing_cuda_falls_back_to_cpu_with_a_note() {
    let video = fixture("three_scenes.mp4");
    if works(&video, probe(&video).unwrap().video_stream, Hwaccel::Cuda) {
        eprintln!("mesin ini punya CUDA; tes cadangan CPU dilewati");
        return;
    }
    for adaptive in [true, false] {
        let (cpu, cpu_notes) = timeline(Hwaccel::None, adaptive);
        let (gpu, notes) = timeline(Hwaccel::Cuda, adaptive);
        assert!(cpu_notes.is_empty());
        assert_eq!(gpu, cpu);
        assert_eq!(notes.len(), 1, "{notes:?}");
        assert!(
            notes[0].contains("cuda") && notes[0].contains("CPU"),
            "{notes:?}"
        );
    }
}

#[test]
fn auto_decode_gives_the_same_proxy_as_cpu() {
    let video = fixture("pan.mp4");
    let info = probe(&video).unwrap();
    assert!(works(&video, info.video_stream, Hwaccel::Auto));
    let cpu = proxy_stats(&video, &info).unwrap();
    let auto = proxy_stats_with(&video, &info, Hwaccel::Auto).unwrap();
    assert_eq!(cpu, auto);
}
