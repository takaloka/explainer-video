//! Contoh pemakaian pustaka: analisis satu video dengan cache, lalu susun
//! payload Claude atau Gemini dengan anggaran setara Fase 1.
//! Pakai: cargo run --release --example analyze -- video.mp4 hasil/ <id-model> [claude|gemini]
use std::path::Path;

use vbridge_core::cache::{Cache, default_dir};
use vbridge_core::pack::{
    PackOptions, Target, build_claude_request_budget, phase1_equivalent_budget,
};
use vbridge_core::pipeline::{AnalyzeOptions, Engines, analyze_with};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("pakai: analyze <video> <folder-hasil> <id-model> [claude|gemini]");
        std::process::exit(2);
    }
    let (video, out) = (Path::new(&a[1]), Path::new(&a[2]));
    let target: Target = a.get(4).map_or("claude", String::as_str).parse()?;
    let cache = default_dir().map(|d| Cache::open(&d)).transpose()?;
    let opts = AnalyzeOptions {
        adaptive: true,
        ..AnalyzeOptions::default()
    };
    let engines = Engines {
        cache: cache.as_ref(),
        ..Engines::default()
    };
    let analysis = analyze_with(video, out, &opts, &engines)?;
    let pack = PackOptions {
        model: a[3].clone(),
        target,
        ..PackOptions::default()
    };
    let budget = phase1_equivalent_budget(&analysis.timeline, &pack);
    let (body, stats) = build_claude_request_budget(&analysis.timeline, out, &pack, budget)?;
    std::fs::write(out.join("payload.json"), serde_json::to_vec(&body)?)?;
    println!(
        "{} segmen, {} gambar, sekitar {} token: {}",
        analysis.timeline.segments.len(),
        stats.images,
        stats.image_tokens_est + stats.text_tokens_est,
        out.join("payload.json").display()
    );
    Ok(())
}
