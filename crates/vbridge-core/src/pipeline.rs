//! Alur Fase 1 dari ujung ke ujung: video → timeline.json + frames/.

use std::path::Path;

use crate::audio::{SILENCE_DBFS, extract_pcm16k, peak_dbfs};
use crate::frames::{extract_frame, target_dims};
use crate::probe::{MediaInfo, probe};
use crate::shots::{detect_cuts, shots_from_cuts};
use crate::timeline::{
    FrameRef, MediaSection, SCHEMA_VERSION, Segment, Timeline, assign_transcript, round3,
    sha256_file, split_shots,
};
use crate::transcribe::{Transcriber, TranscriptSegment};
use crate::{Error, Result};

/// Jarak aman sebelum akhir jalur video untuk frame terakhir.
const LAST_FRAME_MARGIN_S: f64 = 0.05;

/// Segmen lebih pendek dari ini tidak diizinkan (satu proses ffmpeg per segmen).
pub const MIN_SEGMENT_S: f64 = 1.0;

/// Nama file frame buatan bridge: enam digit + .jpg.
fn is_our_frame(name: &str) -> bool {
    name.len() == 10 && name.ends_with(".jpg") && name[..6].bytes().all(|b| b.is_ascii_digit())
}

/// Opsi analisis.
#[derive(Debug, Clone)]
pub struct AnalyzeOptions {
    pub long_side: u32,
    pub scene_threshold: f64,
    pub max_segment_s: f64,
}

impl Default for AnalyzeOptions {
    fn default() -> Self {
        Self {
            long_side: crate::frames::DEFAULT_LONG_SIDE,
            scene_threshold: crate::shots::DEFAULT_THRESHOLD,
            max_segment_s: crate::timeline::DEFAULT_MAX_SEGMENT_S,
        }
    }
}

/// Apa yang terjadi pada transkripsi.
#[derive(Debug, Clone, PartialEq)]
pub enum TranscriptStatus {
    /// Tidak ada transcriber (misalnya model Whisper tidak diberikan).
    NotRequested,
    /// Video tidak punya jalur audio.
    NoAudio,
    /// Audio hening; Whisper sengaja dilewati.
    Silent,
    /// Transkripsi berjalan dan menghasilkan sejumlah potongan ucapan.
    Done(usize),
}

/// Hasil analisis.
#[derive(Debug, Clone)]
pub struct Analysis {
    pub timeline: Timeline,
    pub transcript: TranscriptStatus,
}

/// Analisis `input`, tulis `out_dir/timeline.json` dan `out_dir/frames/*.jpg`.
pub fn analyze(
    input: &Path,
    out_dir: &Path,
    opts: &AnalyzeOptions,
    transcriber: Option<&dyn Transcriber>,
) -> Result<Analysis> {
    if opts.long_side < 2 {
        return Err(Error::InvalidOption(
            "sisi panjang frame minimal 2 px".into(),
        ));
    }
    if !(opts.max_segment_s.is_finite() && opts.max_segment_s >= MIN_SEGMENT_S) {
        return Err(Error::InvalidOption(format!(
            "panjang segmen maksimal harus angka minimal {MIN_SEGMENT_S} detik, bukan {}",
            opts.max_segment_s
        )));
    }
    let info = probe(input)?;
    // Timeline lama dibuang dulu, supaya run yang gagal tidak meninggalkan
    // timeline.json lama yang berpasangan dengan frame baru.
    match std::fs::remove_file(out_dir.join("timeline.json")) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
        _ => {}
    }
    let file_name = input
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();

    // Jalur audio dan jalur visual berjalan bersamaan.
    let (audio, visual) = std::thread::scope(|scope| {
        let audio = scope.spawn(|| audio_path(input, &info, transcriber));
        let visual = visual_path(input, out_dir, &info, opts);
        let audio = audio
            .join()
            .unwrap_or_else(|_| Err(Error::Transcription("thread audio panik".into())));
        (audio, visual)
    });
    let (transcript, status) = audio?;
    let (windows, frames) = visual?;

    let per_window = assign_transcript(&windows, &transcript);
    let segments = windows
        .iter()
        .zip(frames)
        .zip(per_window)
        .enumerate()
        .map(|(i, ((w, frame), transcript))| Segment {
            id: i as u32,
            start_s: w.start_s,
            end_s: w.end_s,
            shot_id: w.shot_id,
            frames: vec![frame],
            transcript,
        })
        .collect();

    let (width, height) = info.display_dims();
    let timeline = Timeline {
        version: SCHEMA_VERSION.to_string(),
        media: MediaSection {
            file: file_name,
            sha256: sha256_file(input)?,
            duration_s: info.duration_s,
            fps: info.fps,
            vfr: info.vfr,
            width,
            height,
            rotation: info.rotation,
            audio_tracks: info.audio_tracks,
        },
        segments,
    };
    let json = serde_json::to_vec_pretty(&timeline)?;
    let tmp = out_dir.join("timeline.json.tmp");
    std::fs::write(&tmp, json)?;
    std::fs::rename(&tmp, out_dir.join("timeline.json"))?;
    Ok(Analysis {
        timeline,
        transcript: status,
    })
}

fn audio_path(
    input: &Path,
    info: &MediaInfo,
    transcriber: Option<&dyn Transcriber>,
) -> Result<(Vec<TranscriptSegment>, TranscriptStatus)> {
    if info.audio_tracks == 0 {
        return Ok((Vec::new(), TranscriptStatus::NoAudio));
    }
    let Some(transcriber) = transcriber else {
        return Ok((Vec::new(), TranscriptStatus::NotRequested));
    };
    let Some(pcm) = extract_pcm16k(input)? else {
        return Ok((Vec::new(), TranscriptStatus::NoAudio));
    };
    if peak_dbfs(&pcm) < SILENCE_DBFS {
        return Ok((Vec::new(), TranscriptStatus::Silent));
    }
    let segs = transcriber.transcribe(&pcm)?;
    let n = segs.len();
    Ok((segs, TranscriptStatus::Done(n)))
}

fn visual_path(
    input: &Path,
    out_dir: &Path,
    info: &MediaInfo,
    opts: &AnalyzeOptions,
) -> Result<(Vec<crate::timeline::Window>, Vec<FrameRef>)> {
    let cuts = detect_cuts(input, info.video_stream, opts.scene_threshold)?;
    let shots = shots_from_cuts(&cuts, info.duration_s);
    let windows = split_shots(&shots, opts.max_segment_s);

    let frames_dir = out_dir.join("frames");
    std::fs::create_dir_all(&frames_dir)?;
    for entry in std::fs::read_dir(&frames_dir)? {
        let entry = entry?;
        if is_our_frame(&entry.file_name().to_string_lossy()) {
            std::fs::remove_file(entry.path())?;
        }
    }

    let (w, h) = info.display_dims();
    let dims = target_dims(w, h, opts.long_side);
    let mut frames = Vec::with_capacity(windows.len());
    // Frame hanya ada selama jalur video; bila audio lebih panjang, segmen
    // sesudahnya memakai frame terakhir video.
    let last_frame_s = (info.video_end_s - LAST_FRAME_MARGIN_S).max(0.0);
    for (i, win) in windows.iter().enumerate() {
        let mid = round3((win.start_s + win.end_s) / 2.0);
        let (t_s, reason) = if mid <= last_frame_s {
            (mid, "tengah_segmen")
        } else {
            (round3(last_frame_s), "akhir_video")
        };
        let rel = format!("frames/{i:06}.jpg");
        extract_frame(input, info.video_stream, t_s, dims, &out_dir.join(&rel))?;
        frames.push(FrameRef {
            t_s,
            path: rel,
            w: dims.0,
            h: dims.1,
            reason: reason.to_string(),
        });
    }
    Ok((windows, frames))
}
