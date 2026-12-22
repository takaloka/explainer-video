//! M9 Perakit timeline: gabungkan shot, frame dan transkrip per segmen waktu.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::profile::Profile;
use crate::shots::Shot;
use crate::transcribe::TranscriptSegment;

/// Versi skema timeline mode fixed (Fase 1). Naikkan setiap kali skema berubah.
pub const SCHEMA_VERSION: &str = "0.1";
/// Versi skema timeline mode adaptive: 0.2 (Fase 2) menambah profil dan
/// fitur; 0.3 (Fase 3) menambah gerak kamera dan objek, teks layar, pembicara.
pub const SCHEMA_VERSION_ADAPTIVE: &str = "0.3";

/// Shot lebih panjang dari ini dipecah menjadi beberapa segmen.
pub const DEFAULT_MAX_SEGMENT_S: f64 = 30.0;

/// Bulatkan ke milidetik.
pub fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

pub(crate) mod ser {
    use serde::Serializer;

    pub fn r3<S: Serializer>(x: &f64, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f64(super::round3(*x))
    }

    pub fn r3_f32<S: Serializer>(x: &f32, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f64(super::round3(f64::from(*x)))
    }

    pub fn r3_f32_opt<S: Serializer>(x: &Option<f32>, s: S) -> Result<S::Ok, S::Error> {
        match x {
            Some(v) => s.serialize_some(&super::round3(f64::from(*v))),
            None => s.serialize_none(),
        }
    }

    pub fn r3_opt<S: Serializer>(x: &Option<f64>, s: S) -> Result<S::Ok, S::Error> {
        match x {
            Some(v) => s.serialize_some(&super::round3(*v)),
            None => s.serialize_none(),
        }
    }
}

/// Satu file timeline.json.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Timeline {
    pub version: String,
    pub media: MediaSection,
    /// Pembicara hasil diarisasi (mode adaptive dengan `diarize`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub speakers: Vec<SpeakerInfo>,
    pub segments: Vec<Segment>,
}

/// Satu pembicara dan total detik bicaranya.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakerInfo {
    pub id: String,
    #[serde(serialize_with = "ser::r3")]
    pub speech_s: f64,
}

/// Info media. `width`/`height` adalah ukuran tampilan (rotasi sudah diterapkan).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct MediaSection {
    pub file: String,
    pub sha256: String,
    #[serde(serialize_with = "ser::r3")]
    pub duration_s: f64,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "ser::r3_opt"
    )]
    pub fps: Option<f64>,
    pub vfr: bool,
    pub width: u32,
    pub height: u32,
    pub rotation: i32,
    pub audio_tracks: u32,
    /// Profil dengan total durasi terbesar (mode adaptive).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dominant_profile: Option<Profile>,
    /// Teks layar yang tampil hampir sepanjang video (watermark, nama kanal).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub persistent_text: Vec<String>,
}

/// Segmen waktu: satu shot, atau satu potongan dari shot yang panjang.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Segment {
    pub id: u32,
    #[serde(serialize_with = "ser::r3")]
    pub start_s: f64,
    #[serde(serialize_with = "ser::r3")]
    pub end_s: f64,
    pub shot_id: u32,
    /// Peralihan dari shot sebelumnya bila bukan potongan keras: `dissolve`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition: Option<String>,
    /// Profil shot-nya (mode adaptive).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<Profile>,
    /// Fitur shot-nya (mode adaptive).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features: Option<SegmentFeatures>,
    /// Kalimat gerak kamera (mode adaptive, Fase 3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    /// Kalimat gerak objek (mode adaptive, Fase 3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objects_motion: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub frames: Vec<FrameRef>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transcript: Vec<TranscriptSegment>,
    /// Pembicara yang bicara di segmen ini (hanya bila ada ≥ 2 pembicara).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub speakers: Vec<String>,
    /// Teks layar baru di segmen ini (OCR, sudah dideduplikasi).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub on_screen_text: Vec<ScreenText>,
}

/// Fitur shot yang ditulis ke timeline (dibulatkan ke 3 desimal).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct SegmentFeatures {
    /// Rerata selisih frame proxy, 0..1.
    #[serde(serialize_with = "ser::r3_f32")]
    pub motion: f32,
    /// Median jumlah wajah; tidak ada bila detektor wajah tidak dipakai.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub faces: Option<u32>,
    /// Perkiraan kepadatan teks dari kepadatan tepi, 0..1.
    #[serde(serialize_with = "ser::r3_f32")]
    pub text_density: f32,
    /// Porsi waktu berisi ucapan; tidak ada bila video tanpa audio.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "ser::r3_f32_opt"
    )]
    pub speech_ratio: Option<f32>,
}

/// Frame kunci yang tersimpan di disk, path relatif terhadap folder timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameRef {
    #[serde(serialize_with = "ser::r3")]
    pub t_s: f64,
    pub path: String,
    pub w: u32,
    pub h: u32,
    pub reason: String,
}

/// Satu baris teks layar hasil OCR (mode adaptive, Fase 3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreenText {
    /// Waktu frame tempat teks pertama kali terbaca.
    #[serde(serialize_with = "ser::r3")]
    pub t_s: f64,
    pub text: String,
    /// Kotak `[x0, y0, x1, y1]` dalam piksel ukuran tampilan video.
    pub bbox: [u32; 4],
}

/// Jendela waktu hasil pemecahan shot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Window {
    pub shot_id: u32,
    pub start_s: f64,
    pub end_s: f64,
}

/// Pecah shot yang lebih panjang dari `max_len` menjadi jendela sama panjang (≤ `max_len`).
pub fn split_shots(shots: &[Shot], max_len: f64) -> Vec<Window> {
    let max_len = if max_len > 0.0 {
        max_len
    } else {
        f64::INFINITY
    };
    let mut out = Vec::new();
    for shot in shots {
        let len = shot.end_s - shot.start_s;
        // Toleransi kecil: 32,02 - 2,02 di f64 sedikit di atas 30 dan tidak boleh dipecah.
        let n = (len / max_len - 1e-9).ceil().max(1.0) as u32;
        let step = len / n as f64;
        for i in 0..n {
            let start_s = shot.start_s + step * i as f64;
            let end_s = if i + 1 == n {
                shot.end_s
            } else {
                shot.start_s + step * (i + 1) as f64
            };
            out.push(Window {
                shot_id: shot.id,
                start_s,
                end_s,
            });
        }
    }
    out
}

/// Bagikan potongan ucapan ke jendela berdasarkan titik tengahnya.
pub fn assign_transcript(
    windows: &[Window],
    transcript: &[TranscriptSegment],
) -> Vec<Vec<TranscriptSegment>> {
    let mut out = vec![Vec::new(); windows.len()];
    if windows.is_empty() {
        return out;
    }
    for seg in transcript {
        let mid = (seg.start_s + seg.end_s) / 2.0;
        let idx = windows
            .iter()
            .position(|w| w.start_s <= mid && mid < w.end_s)
            .unwrap_or(if mid < windows[0].start_s {
                0
            } else {
                windows.len() - 1
            });
        out[idx].push(seg.clone());
    }
    out
}

/// SHA-256 isi file, heksadesimal huruf kecil.
/// sha256 hex dari byte di memori.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

pub fn sha256_file(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;

    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shot(id: u32, a: f64, b: f64) -> Shot {
        Shot {
            id,
            start_s: a,
            end_s: b,
        }
    }

    fn said(a: f64, b: f64, t: &str) -> TranscriptSegment {
        TranscriptSegment {
            start_s: a,
            end_s: b,
            speaker: None,
            text: t.into(),
        }
    }

    fn win(shot_id: u32, a: f64, b: f64) -> Window {
        Window {
            shot_id,
            start_s: a,
            end_s: b,
        }
    }

    #[test]
    fn short_shots_stay_whole() {
        let w = split_shots(&[shot(0, 0.0, 2.0), shot(1, 2.0, 30.0)], 30.0);
        assert_eq!(w, vec![win(0, 0.0, 2.0), win(1, 2.0, 30.0)]);
    }

    #[test]
    fn long_shot_splits_into_equal_windows_under_limit() {
        let w = split_shots(&[shot(4, 10.0, 75.0)], 30.0);
        assert_eq!(w.len(), 3);
        assert!(w.iter().all(|x| x.shot_id == 4));
        assert_eq!(w[0].start_s, 10.0);
        assert_eq!(w[2].end_s, 75.0);
        for x in &w {
            assert!((x.end_s - x.start_s - 65.0 / 3.0).abs() < 1e-9);
        }
        assert_eq!(w[0].end_s, w[1].start_s);
    }

    #[test]
    fn shot_of_exactly_30_seconds_after_float_subtraction_stays_whole() {
        // 32.02 - 2.02 = 30.000000000000004 dalam f64.
        let w = split_shots(&[shot(0, 2.02, 32.02)], 30.0);
        assert_eq!(w.len(), 1, "{w:?}");
    }

    #[test]
    fn transcript_goes_to_window_holding_its_midpoint() {
        let w = [win(0, 0.0, 2.0), win(1, 2.0, 4.0), win(2, 4.0, 6.0)];
        let t = [
            said(0.5, 1.0, "a"),
            said(1.5, 2.9, "b"),
            said(3.9, 6.0, "c"),
            said(5.8, 6.0, "d"),
        ];
        let got = assign_transcript(&w, &t);
        let texts: Vec<Vec<&str>> = got
            .iter()
            .map(|v| v.iter().map(|s| s.text.as_str()).collect())
            .collect();
        assert_eq!(texts, vec![vec!["a"], vec!["b"], vec!["c", "d"]]);
    }

    #[test]
    fn transcript_outside_all_windows_goes_to_nearest_end() {
        let w = [win(0, 0.0, 2.0), win(1, 2.0, 4.0)];
        let t = [said(4.2, 5.0, "lewat")];
        let got = assign_transcript(&w, &t);
        assert!(got[0].is_empty());
        assert_eq!(got[1][0].text, "lewat");
    }

    #[test]
    fn json_drops_empty_fields_and_rounds_times() {
        let tl = Timeline {
            version: SCHEMA_VERSION.into(),
            media: MediaSection {
                file: "a.mp4".into(),
                sha256: "00".into(),
                duration_s: 65.0,
                fps: None,
                vfr: false,
                width: 64,
                height: 48,
                rotation: 0,
                audio_tracks: 0,
                ..Default::default()
            },
            speakers: Vec::new(),
            segments: vec![Segment {
                id: 0,
                start_s: 0.0,
                end_s: 21.666_666_666,
                shot_id: 0,
                frames: vec![],
                transcript: vec![],
                ..Default::default()
            }],
        };
        let json = serde_json::to_string(&tl).unwrap();
        assert!(!json.contains("null"), "{json}");
        assert!(!json.contains("fps"), "{json}");
        assert!(
            !json.contains("frames") && !json.contains("transcript"),
            "{json}"
        );
        assert!(json.contains("\"end_s\":21.667"), "{json}");
        assert!(json.contains("\"version\":\"0.1\""), "{json}");
        assert!(!json.contains("speakers"), "{json}");
    }

    #[test]
    fn sha256_of_known_content() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x");
        std::fs::write(&p, b"abc").unwrap();
        assert_eq!(
            sha256_file(&p).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
