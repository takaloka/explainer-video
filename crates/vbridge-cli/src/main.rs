//! CLI `vbridge`: ubah video menjadi timeline.json dan payload model.

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use vbridge_core::pack::{DEFAULT_MAX_IMAGES, PackOptions, build_claude_request};
use vbridge_core::pipeline::{AnalyzeOptions, TranscriptStatus, analyze};
use vbridge_core::timeline::Timeline;
use vbridge_core::transcribe::Transcriber;

#[derive(Parser)]
#[command(name = "vbridge", version, about = "Bridge video ke token (Fase 1)")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Analisis video: tulis <OUT>/timeline.json dan <OUT>/frames/.
    Analyze {
        /// File video (MP4, MOV, MKV, WebM, TS, ...).
        video: PathBuf,
        /// Folder keluaran.
        #[arg(short, long)]
        out: PathBuf,
        /// Model Whisper format ggml (butuh build dengan --features whisper).
        #[arg(long)]
        whisper_model: Option<PathBuf>,
        /// Kode bahasa untuk Whisper, misalnya `id`. Kosong = deteksi otomatis.
        #[arg(long)]
        language: Option<String>,
        /// Sisi panjang frame dalam piksel.
        #[arg(long, default_value_t = vbridge_core::frames::DEFAULT_LONG_SIDE)]
        long_side: u32,
        /// Ambang scdet 0 sampai 100; makin kecil makin peka.
        #[arg(long, default_value_t = vbridge_core::shots::DEFAULT_THRESHOLD)]
        scene_threshold: f64,
        /// Panjang maksimal satu segmen dalam detik.
        #[arg(long, default_value_t = vbridge_core::timeline::DEFAULT_MAX_SEGMENT_S)]
        max_segment: f64,
    },
    /// Susun badan permintaan Claude Messages API dari folder hasil `analyze`.
    Pack {
        /// Folder yang berisi timeline.json.
        dir: PathBuf,
        /// ID model tujuan (wajib).
        #[arg(long)]
        model: String,
        /// Pertanyaan atau instruksi untuk model.
        #[arg(
            long,
            default_value = "Ringkas isi video ini secara berurutan dan sebut waktu (detik) tiap kejadian."
        )]
        prompt: String,
        /// Jumlah gambar maksimal; sisanya dibuang merata.
        #[arg(long, default_value_t = DEFAULT_MAX_IMAGES)]
        max_images: usize,
        /// Nilai max_tokens di permintaan.
        #[arg(long, default_value_t = 4096)]
        max_tokens: u32,
        /// File JSON keluaran.
        #[arg(short, long)]
        out: PathBuf,
    },
}

fn load_transcriber(
    model: Option<&PathBuf>,
    language: Option<&str>,
) -> Result<Option<Box<dyn Transcriber>>> {
    let Some(model) = model else {
        return Ok(None);
    };
    #[cfg(feature = "whisper")]
    {
        let t = vbridge_core::whisper::WhisperTranscriber::new(model, language)
            .with_context(|| format!("gagal memuat model Whisper {}", model.display()))?;
        Ok(Some(Box::new(t)))
    }
    #[cfg(not(feature = "whisper"))]
    {
        let _ = language;
        bail!(
            "--whisper-model {} diberikan, tetapi vbridge dibangun tanpa Whisper. \
             Bangun ulang dengan: cargo build --release --features whisper",
            model.display()
        )
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Analyze {
            video,
            out,
            whisper_model,
            language,
            long_side,
            scene_threshold,
            max_segment,
        } => {
            // Cek video dulu, supaya model Whisper yang besar tidak dimuat percuma.
            if !video.is_file() {
                bail!("file video tidak ditemukan: {}", video.display());
            }
            let transcriber = load_transcriber(whisper_model.as_ref(), language.as_deref())?;
            let opts = AnalyzeOptions {
                long_side,
                scene_threshold,
                max_segment_s: max_segment,
                ..AnalyzeOptions::default()
            };
            let a = analyze(&video, &out, &opts, transcriber.as_deref())
                .with_context(|| format!("gagal menganalisis {}", video.display()))?;
            let status = match a.transcript {
                TranscriptStatus::NotRequested => {
                    "transkrip dilewati (tanpa --whisper-model)".to_string()
                }
                TranscriptStatus::NoAudio => "tidak ada audio".to_string(),
                TranscriptStatus::Silent => "audio hening, Whisper dilewati".to_string(),
                TranscriptStatus::NoSpeech => "tidak ada ucapan, Whisper dilewati".to_string(),
                TranscriptStatus::Done(n) => format!("{n} potongan ucapan"),
            };
            println!(
                "{} segmen, {} frame, {status}. Hasil: {}",
                a.timeline.segments.len(),
                a.timeline
                    .segments
                    .iter()
                    .map(|s| s.frames.len())
                    .sum::<usize>(),
                out.join("timeline.json").display()
            );
        }
        Command::Pack {
            dir,
            model,
            prompt,
            max_images,
            max_tokens,
            out,
        } => {
            let path = dir.join("timeline.json");
            if !path.is_file() {
                bail!(
                    "{} tidak ada. Jalankan dulu: vbridge analyze <video> -o {}",
                    path.display(),
                    dir.display()
                );
            }
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("gagal membaca {}", path.display()))?;
            let timeline: Timeline = serde_json::from_str(&text)
                .with_context(|| format!("{} bukan timeline yang valid", path.display()))?;
            let opts = PackOptions {
                model,
                prompt,
                max_tokens,
                max_images,
            };
            let (body, stats) = build_claude_request(&timeline, &dir, &opts)?;
            let bytes = serde_json::to_vec(&body)?;
            std::fs::write(&out, &bytes)
                .with_context(|| format!("gagal menulis {}", out.display()))?;
            println!(
                "{} gambar ({} dibuang), perkiraan token: gambar {}, teks {}. Ukuran {:.1} MB: {}",
                stats.images,
                stats.images_dropped,
                stats.image_tokens_est,
                stats.text_tokens_est,
                bytes.len() as f64 / 1_000_000.0,
                out.display()
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("galat: {e:#}");
            ExitCode::FAILURE
        }
    }
}
