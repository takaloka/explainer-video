//! CLI `vbridge`: ubah video menjadi timeline.json dan payload model.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

mod client;
mod server;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use vbridge_core::diarize::SpeakerEmbedder;
use vbridge_core::faces::FaceDetector;
use vbridge_core::pack::{
    DEFAULT_MAX_IMAGES, PackOptions, build_claude_request, build_claude_request_budget,
};
use vbridge_core::pipeline::{AnalyzeOptions, Engines, TranscriptStatus, analyze_with};
use vbridge_core::timeline::Timeline;
use vbridge_core::transcribe::Transcriber;
use vbridge_core::vad::VoiceDetector;

#[derive(Parser)]
#[command(
    name = "vbridge",
    version,
    about = "Bridge video ke token (Fase 3: adaptif, gerak, teks layar, pembicara)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

/// Cara memilih frame.
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Sampler {
    /// Profil per shot dan frame sesuai jenis isi (Fase 2), plus gerak kamera,
    /// teks layar dan pembicara (Fase 3).
    Adaptive,
    /// Satu frame di tengah tiap segmen (Fase 1).
    Fixed,
}

/// Tahap pengemasan.
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Stage {
    /// Seluruh video sekaligus.
    Full,
    /// Tahap 1 video panjang.
    Overview,
    /// Tahap 2 video panjang.
    Detail,
}

/// Kapan `ask` memakai dua tahap.
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum TwoStage {
    /// Bila video lebih dari 20 menit.
    Auto,
    Always,
    Never,
}

/// Mesin OCR teks layar.
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum OcrEngine {
    /// ocrs (fitur `ocr`, murni Rust): `text-detection.onnx`, `text-recognition.onnx`.
    Ocrs,
    /// PP-OCRv3 lewat ONNX Runtime (fitur `onnx`): `ch_PP-OCRv3_det_infer.onnx`,
    /// `ch_PP-OCRv3_rec_infer.onnx`. Lebih baik untuk judul bergaya, dengan skor keyakinan.
    Ppocr,
}

/// Opsi analisis, dipakai `analyze` dan `serve`.
#[derive(clap::Args, Clone)]
struct AnalyzeArgs {
    /// Model Whisper format ggml (butuh build dengan --features whisper).
    #[arg(long)]
    pub whisper_model: Option<PathBuf>,
    /// Kode bahasa untuk Whisper, misalnya `id`. Kosong = deteksi otomatis.
    #[arg(long)]
    pub language: Option<String>,
    /// Prompt awal Whisper: kosakata yang sering salah dengar, misalnya nama
    /// merek, kota dan istilah teknis ("Takaloka, Bojonegoro, Next.js").
    #[arg(long)]
    pub whisper_prompt: Option<String>,
    /// Cara memilih frame.
    #[arg(long, value_enum, default_value_t = Sampler::Adaptive)]
    pub sampler: Sampler,
    /// Sisi panjang frame dalam piksel. Tanpa ini: per profil (adaptive)
    /// atau 768 (fixed).
    #[arg(long)]
    pub long_side: Option<u32>,
    /// Model Silero VAD (`silero_vad.onnx`, butuh build --features onnx).
    /// Tanpa ini dipakai VAD energi.
    #[arg(long)]
    pub vad_model: Option<PathBuf>,
    /// Model wajah UltraFace (`version-RFB-320.onnx`, butuh build --features onnx).
    #[arg(long)]
    pub face_model: Option<PathBuf>,
    /// Bedakan pembicara (label S1, S2, ... di transkrip). Tanpa
    /// --speaker-model dipakai MFCC tanpa model.
    #[arg(long)]
    pub diarize: bool,
    /// Model embedding pembicara CAM++ WeSpeaker
    /// (`wespeaker_en_voxceleb_CAM++.onnx`, butuh build --features onnx).
    /// Menyalakan --diarize.
    #[arg(long)]
    pub speaker_model: Option<PathBuf>,
    /// Paksa jumlah pembicara. Menyalakan --diarize.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub num_speakers: Option<u32>,
    /// Pustaka ONNX Runtime (libonnxruntime.so/.dylib/onnxruntime.dll).
    /// Tanpa ini dipakai variabel lingkungan ORT_DYLIB_PATH.
    #[arg(long)]
    pub onnxruntime: Option<PathBuf>,
    /// Model deteksi teks ocrs (`text-detection.onnx`, butuh build --features ocr).
    /// Bersama --ocr-rec-model menyalakan OCR teks layar.
    #[arg(long, requires = "ocr_rec_model")]
    pub ocr_det_model: Option<PathBuf>,
    /// Model pengenalan teks ocrs (`text-recognition.onnx`).
    #[arg(long, requires = "ocr_det_model")]
    pub ocr_rec_model: Option<PathBuf>,
    /// Mesin OCR untuk --ocr-det-model dan --ocr-rec-model.
    #[arg(long, value_enum, default_value_t = OcrEngine::Ocrs)]
    pub ocr_engine: OcrEngine,
    /// Ambang scdet 0 sampai 100; makin kecil makin peka.
    #[arg(long, default_value_t = vbridge_core::shots::DEFAULT_THRESHOLD)]
    pub scene_threshold: f64,
    /// Panjang maksimal satu segmen dalam detik.
    #[arg(long, default_value_t = vbridge_core::timeline::DEFAULT_MAX_SEGMENT_S)]
    pub max_segment: f64,
    /// Folder cache per modul (transkrip, VAD, shot, proxy, wajah, OCR).
    /// Bawaan: folder cache sistem (`~/.cache/vbridge`, `~/Library/Caches/vbridge`,
    /// `%LOCALAPPDATA%\vbridge\cache`).
    #[arg(long, conflicts_with = "no_cache")]
    pub cache_dir: Option<PathBuf>,
    /// Jangan baca atau tulis cache.
    #[arg(long)]
    pub no_cache: bool,
    /// Pakai GPU bila ada: sama dengan --hwaccel auto --onnx-device auto.
    /// Whisper memakai GPU bila vbridge dibangun dengan fitur whisper-cuda,
    /// whisper-metal, whisper-vulkan atau whisper-hipblas.
    #[arg(long)]
    pub gpu: bool,
    /// Decode video dengan GPU: none, auto, cuda, videotoolbox, d3d11va,
    /// vaapi, qsv. Yang tidak bisa dipakai jatuh ke CPU dengan catatan.
    #[arg(long)]
    pub hwaccel: Option<vbridge_core::gpu::Hwaccel>,
    /// Perangkat model ONNX: cpu, auto, cuda, tensorrt, coreml, directml.
    /// Yang tidak tersedia di ONNX Runtime jatuh ke CPU.
    #[arg(long)]
    pub onnx_device: Option<vbridge_core::gpu::OnnxDevice>,
    /// Paksa Whisper di CPU walaupun dibangun dengan fitur GPU.
    #[arg(long)]
    pub whisper_cpu: bool,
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
        #[command(flatten)]
        args: AnalyzeArgs,
    },
    /// Kirim payload hasil `pack` ke API model dengan kunci Anda sendiri
    /// (ANTHROPIC_API_KEY, atau GEMINI_API_KEY untuk gemini) dan cetak jawabannya.
    Send {
        /// File payload JSON.
        payload: PathBuf,
        /// claude atau gemini.
        #[arg(long, default_value_t = vbridge_core::pack::Target::Claude)]
        target: vbridge_core::pack::Target,
        /// Model (wajib untuk gemini; untuk claude diambil dari payload).
        #[arg(long)]
        model: Option<String>,
        /// Alamat API lain (misalnya proxy perusahaan atau server uji).
        #[arg(long)]
        endpoint: Option<String>,
        /// Batas waktu dalam detik.
        #[arg(long, default_value_t = 600)]
        timeout: u64,
        /// Simpan jawaban mentah (JSON) ke file ini.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Server HTTP: POST /v1/jobs (unggah video), GET /v1/jobs/<id>,
    /// /timeline, /frames/<nama>, POST /v1/jobs/<id>/pack, DELETE /v1/jobs/<id>.
    Serve {
        /// Alamat dengar. Bawaan hanya komputer ini.
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
        /// Folder unggahan dan hasil analisis.
        #[arg(long)]
        data_dir: PathBuf,
        /// Token wajib di header `Authorization: Bearer <token>` untuk /v1/.
        /// Tanpa ini dipakai variabel VBRIDGE_TOKEN bila ada.
        #[arg(long)]
        token: Option<String>,
        /// Ukuran unggahan paling besar dalam MB.
        #[arg(long, default_value_t = 2048)]
        max_upload_mb: u64,
        #[command(flatten)]
        args: AnalyzeArgs,
    },
    /// Tanya model tentang video yang sudah dianalisis: susun payload, kirim,
    /// cetak jawaban. Video lebih dari 20 menit memakai dua tahap (ringkasan per
    /// 5 menit, lalu hanya rentang yang relevan pada resolusi penuh).
    Ask {
        /// Folder yang berisi timeline.json.
        dir: PathBuf,
        /// Pertanyaan.
        #[arg(long)]
        prompt: String,
        /// ID model tujuan (wajib).
        #[arg(long)]
        model: String,
        #[arg(long, default_value_t = vbridge_core::pack::Target::Claude)]
        target: vbridge_core::pack::Target,
        #[arg(long)]
        endpoint: Option<String>,
        #[arg(long, value_enum, default_value_t = TwoStage::Auto)]
        two_stage: TwoStage,
        /// Anggaran token permintaan akhir (bawaan seperti `pack`).
        #[arg(long)]
        budget: Option<u64>,
        #[arg(long, default_value_t = DEFAULT_MAX_IMAGES)]
        max_images: usize,
        #[arg(long, default_value_t = 4096)]
        max_tokens: u32,
        #[arg(long, default_value_t = 600)]
        timeout: u64,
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
        /// Anggaran token: teks dulu, lalu frame menurut prioritas; resolusi
        /// diturunkan sebelum frame dibuang. Bawaan untuk timeline adaptive:
        /// setara biaya Fase 1 (teks Fase 1 + satu frame 768 px per segmen);
        /// teks Fase 3 masuk dari anggaran ini dan dipangkas bila perlu.
        #[arg(long, conflicts_with = "no_budget")]
        budget: Option<u64>,
        /// Matikan anggaran bawaan; gambar di atas --max-images dibuang merata (Fase 1).
        #[arg(long)]
        no_budget: bool,
        /// Model tujuan: claude (Messages API) atau gemini (generateContent).
        #[arg(long, default_value_t = vbridge_core::pack::Target::Claude)]
        target: vbridge_core::pack::Target,
        /// Gemini saja: kirim video langsung lewat URI ini (misalnya hasil
        /// unggah Files API) ditambah teks timeline, tanpa frame.
        #[arg(long)]
        video_uri: Option<String>,
        /// Jenis file untuk --video-uri.
        #[arg(long, default_value = "video/mp4", requires = "video_uri")]
        video_mime: String,
        /// Gemini dengan --video-uri: resolusi video rendah (sekitar 66 token per detik).
        #[arg(long, requires = "video_uri")]
        low_res: bool,
        /// Video panjang: `overview` (tahap 1, potongan 5 menit, frame 512 px,
        /// anggaran bawaan 60000) atau `detail` (tahap 2, hanya --ranges).
        #[arg(long, value_enum, default_value_t = Stage::Full)]
        stage: Stage,
        /// Tahap detail: rentang waktu, misalnya `600-660,12:30-14:05`.
        #[arg(long, conflicts_with = "ranges_from")]
        ranges: Option<String>,
        /// Tahap detail: file jawaban tahap 1 (JSON dari `send --out`, atau teks).
        #[arg(long)]
        ranges_from: Option<PathBuf>,
        /// File JSON keluaran.
        #[arg(short, long)]
        out: PathBuf,
    },
}

/// Model, cache dan opsi analisis yang sudah dimuat.
struct Prepared {
    opts: AnalyzeOptions,
    transcriber: Option<Box<dyn Transcriber>>,
    vad: Option<Box<dyn VoiceDetector>>,
    faces: Option<Box<dyn FaceDetector>>,
    speaker: Option<Box<dyn SpeakerEmbedder>>,
    ocr: Option<Box<dyn vbridge_core::ocr::TextReader>>,
    cache: Option<vbridge_core::cache::Cache>,
    onnx_device: vbridge_core::gpu::OnnxDevice,
}

impl Prepared {
    fn engines(&self) -> Engines<'_> {
        Engines {
            transcriber: self.transcriber.as_deref(),
            vad: self.vad.as_deref(),
            faces: self.faces.as_deref(),
            speaker: self.speaker.as_deref(),
            ocr: self.ocr.as_deref(),
            cache: self.cache.as_ref(),
        }
    }
}

/// Periksa opsi dan muat model.
fn prepare(args: &AnalyzeArgs) -> Result<Prepared> {
    use vbridge_core::gpu::{Hwaccel, OnnxDevice};
    let a = args.clone();
    let hwaccel = a
        .hwaccel
        .unwrap_or(if a.gpu { Hwaccel::Auto } else { Hwaccel::None });
    let onnx_device = a.onnx_device.unwrap_or(if a.gpu {
        OnnxDevice::Auto
    } else {
        OnnxDevice::Cpu
    });
    let adaptive = a.sampler == Sampler::Adaptive;
    if !adaptive && (a.vad_model.is_some() || a.face_model.is_some()) {
        bail!("--vad-model dan --face-model hanya dipakai dengan --sampler adaptive");
    }
    let diarize = a.diarize || a.speaker_model.is_some() || a.num_speakers.is_some();
    if !adaptive && diarize {
        bail!(
            "--diarize, --speaker-model dan --num-speakers hanya dipakai dengan --sampler adaptive"
        );
    }
    if !adaptive && a.ocr_det_model.is_some() {
        bail!("--ocr-det-model dan --ocr-rec-model hanya dipakai dengan --sampler adaptive");
    }
    if a.whisper_prompt.is_some() && a.whisper_model.is_none() {
        bail!("--whisper-prompt hanya dipakai bersama --whisper-model");
    }
    let transcriber = load_transcriber(
        a.whisper_model.as_ref(),
        a.language.as_deref(),
        a.whisper_prompt.as_deref(),
        !a.whisper_cpu,
    )?;
    #[cfg(feature = "onnx")]
    vbridge_core::onnx::set_device(onnx_device);
    let (vad, faces, speaker) = load_detectors(
        a.vad_model.as_ref(),
        a.face_model.as_ref(),
        a.speaker_model.as_ref(),
        a.onnxruntime.as_ref(),
    )?;
    let ocr = load_ocr(
        a.ocr_engine,
        a.ocr_det_model.as_ref(),
        a.ocr_rec_model.as_ref(),
        a.onnxruntime.as_ref(),
    )?;
    let cache = open_cache(a.cache_dir, a.no_cache)?;
    let opts = AnalyzeOptions {
        long_side: a
            .long_side
            .unwrap_or(vbridge_core::frames::DEFAULT_LONG_SIDE),
        scene_threshold: a.scene_threshold,
        max_segment_s: a.max_segment,
        adaptive,
        fixed_long_side: a.long_side.is_some(),
        diarize,
        num_speakers: a.num_speakers.map(|n| n as usize),
        hwaccel,
    };
    Ok(Prepared {
        opts,
        transcriber,
        vad,
        faces,
        speaker,
        ocr,
        cache,
        onnx_device,
    })
}

/// Batas kasar permintaan inline Gemini (byte).
const GEMINI_INLINE_LIMIT: usize = 20_000_000;

/// Payload yang sudah disusun.
struct Built {
    body: serde_json::Value,
    stats: vbridge_core::pack::PackStats,
    /// Keterangan anggaran bawaan untuk ringkasan.
    default_note: &'static str,
}

fn load_timeline(dir: &Path) -> Result<Timeline> {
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
    serde_json::from_str(&text)
        .with_context(|| format!("{} bukan timeline yang valid", path.display()))
}

/// Seluruh video. Timeline adaptive (ada profil) mendapat anggaran bawaan
/// setara Fase 1; timeline Fase 1 tetap dikemas seperti dulu.
fn build_full(
    timeline: &Timeline,
    dir: &Path,
    opts: &PackOptions,
    budget: Option<u64>,
    no_budget: bool,
) -> Result<Built> {
    let adaptive = timeline.segments.iter().any(|s| s.profile.is_some());
    let (budget, default_note) = match budget {
        Some(b) => (Some(b), ""),
        None if adaptive && !no_budget => (
            Some(vbridge_core::pack::phase1_equivalent_budget(timeline, opts)),
            " setara Fase 1",
        ),
        None => (None, ""),
    };
    let (body, stats) = match budget {
        Some(b) => build_claude_request_budget(timeline, dir, opts, b)?,
        None => build_claude_request(timeline, dir, opts)?,
    };
    Ok(Built {
        body,
        stats,
        default_note,
    })
}

/// Tahap 1 video panjang.
fn build_overview(
    timeline: &Timeline,
    dir: &Path,
    opts: &PackOptions,
    budget: Option<u64>,
) -> Result<Built> {
    use vbridge_core::longform::{OVERVIEW_BUDGET, overview_options};
    let (body, stats) = build_claude_request_budget(
        timeline,
        dir,
        &overview_options(opts),
        budget.unwrap_or(OVERVIEW_BUDGET),
    )?;
    Ok(Built {
        body,
        stats,
        default_note: if budget.is_none() {
            " bawaan tahap 1"
        } else {
            ""
        },
    })
}

/// Tahap 2 video panjang: hanya segmen di `ranges`.
fn build_detail(
    timeline: &Timeline,
    dir: &Path,
    opts: &PackOptions,
    budget: Option<u64>,
    no_budget: bool,
    ranges: &[(f64, f64)],
) -> Result<Built> {
    use vbridge_core::longform::{DETAIL_PAD_S, detail_prompt, restrict};
    let part = restrict(timeline, ranges, DETAIL_PAD_S)?;
    let opts = PackOptions {
        prompt: detail_prompt(&opts.prompt, ranges),
        ..opts.clone()
    };
    build_full(&part, dir, &opts, budget, no_budget)
}

/// Rentang dari jawaban tahap 1 yang disimpan: badan JSON API, atau teks biasa.
fn ranges_from_file(
    file: &Path,
    target: vbridge_core::pack::Target,
    duration_s: f64,
) -> Result<Vec<(f64, f64)>> {
    let text = std::fs::read_to_string(file)
        .with_context(|| format!("gagal membaca {}", file.display()))?;
    let answer = serde_json::from_str::<serde_json::Value>(&text)
        .ok()
        .and_then(|v| {
            vbridge_core::answer::parse(target, &v)
                .or_else(|_| {
                    let other = match target {
                        vbridge_core::pack::Target::Claude => vbridge_core::pack::Target::Gemini,
                        vbridge_core::pack::Target::Gemini => vbridge_core::pack::Target::Claude,
                    };
                    vbridge_core::answer::parse(other, &v)
                })
                .ok()
        })
        .map(|a| a.text)
        .unwrap_or(text);
    Ok(vbridge_core::longform::parse_ranges(&answer, duration_s)?)
}

fn pack_summary(b: &Built, bytes: usize, out: &Path) -> String {
    let stats = &b.stats;
    let budget_note = stats
        .budget_tokens
        .map(|budget| {
            let lines = if stats.text_lines_dropped > 0 {
                format!(
                    ", {} catatan atau baris teks layar dibuang",
                    stats.text_lines_dropped
                )
            } else {
                String::new()
            };
            format!(
                ", anggaran {budget} token{}, {} gambar dikecilkan{lines}",
                b.default_note, stats.images_downscaled
            )
        })
        .unwrap_or_default();
    format!(
        "{} gambar ({} dibuang{budget_note}), perkiraan token: gambar {}, teks {}, \
         {:.0} token per menit video. Ukuran {:.1} MB: {}",
        stats.images,
        stats.images_dropped,
        stats.image_tokens_est,
        stats.text_tokens_est,
        stats.tokens_per_min,
        bytes as f64 / 1_000_000.0,
        out.display()
    )
}

/// Perangkat ONNX untuk baris "Perangkat:".
fn onnx_report(used: bool, device: vbridge_core::gpu::OnnxDevice) -> String {
    if !used {
        return "ONNX tidak dipakai".to_string();
    }
    #[cfg(feature = "onnx")]
    {
        vbridge_core::onnx::device_report(device)
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = device;
        "ONNX tidak dipakai".to_string()
    }
}

fn load_transcriber(
    model: Option<&PathBuf>,
    language: Option<&str>,
    prompt: Option<&str>,
    use_gpu: bool,
) -> Result<Option<Box<dyn Transcriber>>> {
    let Some(model) = model else {
        return Ok(None);
    };
    #[cfg(feature = "whisper")]
    {
        let t = vbridge_core::whisper::WhisperTranscriber::with_gpu(model, language, use_gpu)
            .with_context(|| format!("gagal memuat model Whisper {}", model.display()))?
            .with_prompt(prompt)?;
        Ok(Some(Box::new(t)))
    }
    #[cfg(not(feature = "whisper"))]
    {
        let _ = (language, prompt, use_gpu);
        bail!(
            "--whisper-model {} diberikan, tetapi vbridge dibangun tanpa Whisper. \
             Bangun ulang dengan: cargo build --release --features whisper",
            model.display()
        )
    }
}

/// Model ONNX yang diminta lewat opsi.
type Detectors = (
    Option<Box<dyn VoiceDetector>>,
    Option<Box<dyn FaceDetector>>,
    Option<Box<dyn SpeakerEmbedder>>,
);

fn load_detectors(
    vad_model: Option<&PathBuf>,
    face_model: Option<&PathBuf>,
    speaker_model: Option<&PathBuf>,
    onnxruntime: Option<&PathBuf>,
) -> Result<Detectors> {
    if vad_model.is_none() && face_model.is_none() && speaker_model.is_none() {
        if let Some(lib) = onnxruntime {
            bail!(
                "--onnxruntime {} hanya dipakai bersama --vad-model, --face-model atau --speaker-model",
                lib.display()
            );
        }
        return Ok((None, None, None));
    }
    #[cfg(feature = "onnx")]
    {
        for m in [vad_model, face_model, speaker_model].into_iter().flatten() {
            if !m.is_file() {
                bail!("file model tidak ditemukan: {}", m.display());
            }
        }
        vbridge_core::onnx::init_runtime(onnxruntime.map(|p| p.as_path()))
            .context("gagal memuat ONNX Runtime")?;
        let vad: Option<Box<dyn VoiceDetector>> = match vad_model {
            Some(m) => Some(Box::new(vbridge_core::silero::SileroVad::new(m)?)),
            None => None,
        };
        let faces: Option<Box<dyn FaceDetector>> = match face_model {
            Some(m) => Some(Box::new(vbridge_core::faces::UltraFace::new(m)?)),
            None => None,
        };
        let speaker: Option<Box<dyn SpeakerEmbedder>> = match speaker_model {
            Some(m) => Some(Box::new(vbridge_core::speaker_onnx::CamEmbedder::new(m)?)),
            None => None,
        };
        Ok((vad, faces, speaker))
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = onnxruntime;
        let m = vad_model
            .or(face_model)
            .or(speaker_model)
            .expect("salah satu ada");
        bail!(
            "model {} diberikan, tetapi vbridge dibangun tanpa ONNX. \
             Bangun ulang dengan: cargo build --release --features onnx",
            m.display()
        )
    }
}

/// Pembaca OCR bila kedua model diberikan (clap sudah memastikan berpasangan).
fn load_ocr(
    engine: OcrEngine,
    det: Option<&PathBuf>,
    rec: Option<&PathBuf>,
    onnxruntime: Option<&PathBuf>,
) -> Result<Option<Box<dyn vbridge_core::ocr::TextReader>>> {
    let (Some(det), Some(rec)) = (det, rec) else {
        return Ok(None);
    };
    match engine {
        OcrEngine::Ocrs => load_ocrs(det, rec),
        OcrEngine::Ppocr => load_ppocr(det, rec, onnxruntime),
    }
}

fn load_ocrs(det: &Path, rec: &Path) -> Result<Option<Box<dyn vbridge_core::ocr::TextReader>>> {
    #[cfg(feature = "ocr")]
    {
        for m in [det, rec] {
            if !m.is_file() {
                bail!("file model OCR tidak ditemukan: {}", m.display());
            }
        }
        let r = vbridge_core::ocrs_reader::OcrsReader::new(det, rec)
            .context("gagal memuat model OCR")?;
        Ok(Some(Box::new(r)))
    }
    #[cfg(not(feature = "ocr"))]
    {
        let _ = rec;
        bail!(
            "model OCR {} diberikan, tetapi vbridge dibangun tanpa OCR. \
             Bangun ulang dengan: cargo build --release --features ocr",
            det.display()
        )
    }
}

fn load_ppocr(
    det: &Path,
    rec: &Path,
    onnxruntime: Option<&PathBuf>,
) -> Result<Option<Box<dyn vbridge_core::ocr::TextReader>>> {
    #[cfg(feature = "onnx")]
    {
        for m in [det, rec] {
            if !m.is_file() {
                bail!("file model OCR tidak ditemukan: {}", m.display());
            }
        }
        vbridge_core::onnx::init_runtime(onnxruntime.map(|p| p.as_path()))?;
        let r =
            vbridge_core::ppocr::PpOcrReader::new(det, rec).context("gagal memuat model PP-OCR")?;
        Ok(Some(Box::new(r)))
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (rec, onnxruntime);
        bail!(
            "--ocr-engine ppocr dengan model {} butuh ONNX Runtime, tetapi vbridge dibangun tanpa itu. \
             Bangun ulang dengan: cargo build --release --features onnx",
            det.display()
        )
    }
}

/// Cache bawaan di folder cache sistem; tanpa folder itu, analisis jalan tanpa cache.
fn open_cache(dir: Option<PathBuf>, off: bool) -> Result<Option<vbridge_core::cache::Cache>> {
    if off {
        return Ok(None);
    }
    match dir {
        Some(d) => vbridge_core::cache::Cache::open(&d)
            .map(Some)
            .with_context(|| format!("gagal membuka folder cache {}", d.display())),
        None => Ok(vbridge_core::cache::default_dir()
            .and_then(|d| vbridge_core::cache::Cache::open(&d).ok())),
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Analyze { video, out, args } => {
            // Cek video dulu, supaya model yang besar tidak dimuat percuma.
            if !video.is_file() {
                bail!("file video tidak ditemukan: {}", video.display());
            }
            let prepared = prepare(&args)?;
            let (opts, engines) = (&prepared.opts, prepared.engines());
            let (transcriber, ocr, cache) = (&prepared.transcriber, &prepared.ocr, &prepared.cache);
            let (diarize, onnx_device, whisper_cpu) =
                (opts.diarize, prepared.onnx_device, args.whisper_cpu);
            let (vad, faces, speaker) = (&prepared.vad, &prepared.faces, &prepared.speaker);
            let a = analyze_with(&video, &out, opts, &engines)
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
            let profile = a
                .timeline
                .media
                .dominant_profile
                .map(|p| {
                    format!(
                        ", profil dominan {}",
                        serde_json::to_value(p)
                            .ok()
                            .and_then(|v| v.as_str().map(str::to_owned))
                            .unwrap_or_default()
                    )
                })
                .unwrap_or_default();
            let screen = if ocr.is_some() {
                let n: usize = a
                    .timeline
                    .segments
                    .iter()
                    .map(|s| s.on_screen_text.len())
                    .sum::<usize>()
                    + a.timeline.media.persistent_text.len();
                format!(", {n} teks layar")
            } else {
                String::new()
            };
            let who = if diarize {
                format!(", {} pembicara", a.timeline.speakers.len())
            } else {
                String::new()
            };
            println!(
                "{} segmen, {} frame{profile}, {status}{who}{screen}. Hasil: {}",
                a.timeline.segments.len(),
                a.timeline
                    .segments
                    .iter()
                    .map(|s| s.frames.len())
                    .sum::<usize>(),
                out.join("timeline.json").display()
            );
            for note in &a.notes {
                println!("Catatan: {note}");
            }
            let onnx_used = vad.is_some() || faces.is_some() || speaker.is_some();
            println!(
                "Perangkat: decode {}, {}, Whisper {}",
                match a.decode {
                    vbridge_core::gpu::Hwaccel::None => "CPU".to_string(),
                    hw => hw.to_string(),
                },
                onnx_report(onnx_used, onnx_device),
                match (&transcriber, vbridge_core::gpu::whisper_gpu_backend()) {
                    (None, _) => "tidak dipakai".to_string(),
                    (Some(_), Some(b)) if !whisper_cpu => format!("GPU ({b})"),
                    (Some(_), _) => "CPU".to_string(),
                }
            );
            if let Some(c) = &cache {
                println!(
                    "Cache: {} hasil dipakai ulang, {} dihitung ({})",
                    c.hits(),
                    c.misses(),
                    c.dir().display()
                );
            }
        }
        Command::Pack {
            dir,
            model,
            prompt,
            max_images,
            max_tokens,
            budget,
            no_budget,
            target,
            video_uri,
            video_mime,
            low_res,
            stage,
            ranges,
            ranges_from,
            out,
        } => {
            let timeline = load_timeline(&dir)?;
            let opts = PackOptions {
                model,
                prompt,
                max_tokens,
                max_images,
                target,
                ..PackOptions::default()
            };
            if video_uri.is_some() && target != vbridge_core::pack::Target::Gemini {
                bail!("--video-uri hanya untuk --target gemini");
            }
            if stage != Stage::Detail && (ranges.is_some() || ranges_from.is_some()) {
                bail!("--ranges dan --ranges-from hanya untuk --stage detail");
            }
            let built = match (&video_uri, stage) {
                (Some(uri), Stage::Full) => {
                    let (body, stats) = vbridge_core::pack::build_gemini_video_request(
                        &timeline,
                        &opts,
                        &vbridge_core::pack::VideoRef {
                            uri: uri.clone(),
                            mime_type: video_mime,
                        },
                        low_res,
                    )?;
                    Built {
                        body,
                        stats,
                        default_note: "",
                    }
                }
                (Some(_), _) => bail!("--video-uri tidak dipakai bersama --stage"),
                (None, Stage::Full) => build_full(&timeline, &dir, &opts, budget, no_budget)?,
                (None, Stage::Overview) => build_overview(&timeline, &dir, &opts, budget)?,
                (None, Stage::Detail) => {
                    let duration = timeline.media.duration_s;
                    let r = match (ranges, ranges_from) {
                        (Some(list), _) => {
                            vbridge_core::longform::parse_range_list(&list, duration)?
                        }
                        (None, Some(file)) => ranges_from_file(&file, target, duration)?,
                        (None, None) => {
                            bail!("--stage detail butuh --ranges atau --ranges-from")
                        }
                    };
                    build_detail(&timeline, &dir, &opts, budget, no_budget, &r)?
                }
            };
            let bytes = serde_json::to_vec(&built.body)?;
            std::fs::write(&out, &bytes)
                .with_context(|| format!("gagal menulis {}", out.display()))?;
            println!("{}", pack_summary(&built, bytes.len(), &out));
            if target == vbridge_core::pack::Target::Gemini && bytes.len() > GEMINI_INLINE_LIMIT {
                eprintln!(
                    "Peringatan: payload {:.1} MB, di atas batas permintaan inline Gemini (sekitar 20 MB). \
                     Turunkan --budget atau --max-images, atau pakai --video-uri.",
                    bytes.len() as f64 / 1_000_000.0
                );
            }
            if target == vbridge_core::pack::Target::Gemini {
                println!(
                    "Kirim ke: {}/v1beta/models/{}:generateContent (vbridge send --target gemini)",
                    client::GEMINI_ENDPOINT,
                    opts.model
                );
            }
        }
        Command::Ask {
            dir,
            prompt,
            model,
            target,
            endpoint,
            two_stage,
            budget,
            max_images,
            max_tokens,
            timeout,
        } => {
            let timeline = load_timeline(&dir)?;
            let opts = PackOptions {
                model: model.clone(),
                prompt,
                max_tokens,
                max_images,
                target,
                ..PackOptions::default()
            };
            let c = client::Client::from_env(
                target,
                Some(model),
                endpoint,
                std::time::Duration::from_secs(timeout),
            )?;
            let two = match two_stage {
                TwoStage::Always => true,
                TwoStage::Never => false,
                TwoStage::Auto => vbridge_core::longform::is_long(&timeline),
            };
            let final_body = if two {
                let first = build_overview(&timeline, &dir, &opts, None)?;
                eprintln!(
                    "Tahap 1: {} gambar, sekitar {} token",
                    first.stats.images,
                    first.stats.image_tokens_est + first.stats.text_tokens_est
                );
                let (answer, _) = c.send(&serde_json::to_vec(&first.body)?)?;
                eprintln!("Jawaban tahap 1: {}", answer.text.trim());
                let r =
                    vbridge_core::longform::parse_ranges(&answer.text, timeline.media.duration_s)
                        .context(
                        "tahap 1 tidak memberi rentang; coba lagi, pakai --two-stage never, \
                         atau susun tahap 2 sendiri dengan vbridge pack --stage detail --ranges",
                    )?;
                eprintln!(
                    "Tahap 2: {}",
                    r.iter()
                        .map(|(a, b)| format!("{a:.1} s sampai {b:.1} s"))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                build_detail(&timeline, &dir, &opts, budget, false, &r)?.body
            } else {
                build_full(&timeline, &dir, &opts, budget, false)?.body
            };
            let (answer, _) = c.send(&serde_json::to_vec(&final_body)?)?;
            print_answer(&answer);
        }
        Command::Serve {
            addr,
            data_dir,
            token,
            max_upload_mb,
            args,
        } => {
            let token = token.or_else(|| {
                std::env::var("VBRIDGE_TOKEN")
                    .ok()
                    .filter(|t| !t.trim().is_empty())
            });
            let local = addr.starts_with("127.")
                || addr.starts_with("localhost")
                || addr.starts_with("[::1]");
            if !local && token.is_none() {
                eprintln!(
                    "Peringatan: server terbuka di {addr} tanpa --token; siapa pun di jaringan bisa mengunggah dan membaca hasil."
                );
            }
            let prepared = prepare(&args)?;
            server::serve(
                server::Config {
                    addr,
                    data_dir,
                    token,
                    max_upload: max_upload_mb.saturating_mul(1024 * 1024),
                },
                prepared,
            )?;
        }
        Command::Send {
            payload,
            target,
            model,
            endpoint,
            timeout,
            out,
        } => {
            let bytes = std::fs::read(&payload)
                .with_context(|| format!("gagal membaca {}", payload.display()))?;
            let c = client::Client::from_env(
                target,
                model,
                endpoint,
                std::time::Duration::from_secs(timeout),
            )?;
            let (answer, raw) = c.send(&bytes)?;
            if let Some(out) = out {
                std::fs::write(&out, serde_json::to_vec_pretty(&raw)?)
                    .with_context(|| format!("gagal menulis {}", out.display()))?;
            }
            print_answer(&answer);
        }
    }
    Ok(())
}

fn print_answer(a: &vbridge_core::answer::Answer) {
    println!("{}", a.text.trim_end());
    let n = |v: Option<u64>| v.map_or("?".to_string(), |v| v.to_string());
    eprintln!(
        "({} token masuk, {} token keluar{})",
        n(a.input_tokens),
        n(a.output_tokens),
        a.stop_reason
            .as_deref()
            .map(|r| format!(", berhenti: {r}"))
            .unwrap_or_default()
    );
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
