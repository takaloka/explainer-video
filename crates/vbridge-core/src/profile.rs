//! M5 Klasifikasi: profil per shot dari fitur audio dan visual (aturan, tanpa model).
//!
//! Angka ambang adalah titik awal dari dokumen arsitektur dan kalibrasi pada
//! video uji sintetis; perlu dikalibrasi ulang dengan video asli per jenis.

use serde::{Deserialize, Serialize};

use crate::faces::FaceStats;
use crate::visual::VisualStats;

/// Profil isi satu shot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Profile {
    TalkingHead,
    Cinematic,
    MotionGraphics,
    ScreenRecording,
    Action,
    Music,
}

impl Profile {
    /// Sisi panjang frame untuk profil ini.
    pub fn long_side(self) -> u32 {
        match self {
            Profile::TalkingHead => 512,
            Profile::Cinematic | Profile::Music => 768,
            Profile::MotionGraphics => 1024,
            Profile::ScreenRecording => 1280,
            Profile::Action => 640,
        }
    }
}

/// Rasio bicara di bawah ini dianggap tanpa ucapan (musik).
pub const MUSIC_MAX_SPEECH: f32 = 0.1;
/// Audio musik minimal sekeras ini (RMS dBFS).
pub const MUSIC_MIN_DBFS: f32 = -30.0;
/// Rekaman layar: median porsi piksel yang persis sama dengan frame proxy
/// sebelumnya minimal sekian (layar asli 0,996; kamera diam asli 0,53 sampai
/// 0,78 karena derau), dan gerak rata-rata di bawah batas (gulir terminal asli
/// 0,013; motion graphics 0,05 ke atas). Dikalibrasi dengan set video asli `eval/`.
pub const SCREEN_MIN_STILL: f32 = 0.9;
pub const SCREEN_MAX_MOTION: f32 = 0.03;
/// Rentang kepadatan tepi yang dianggap teks; di atas batas atas biasanya
/// tekstur atau derau, bukan teks.
pub const TEXT_MIN: f32 = 0.06;
pub const TEXT_MAX: f32 = 0.35;
/// Talking head: rasio bicara minimal, gerak maksimal, luas wajah minimal,
/// dan panjang shot minimal bila wajah tidak diketahui. Luas 0,015: wajah
/// bingkai kepala dan bahu sekitar 0,02 sampai 0,07 frame, wajah webcam kecil
/// di pojok rekaman layar sekitar 0,005.
pub const TALK_MIN_SPEECH: f32 = 0.6;
pub const TALK_MAX_MOTION: f32 = 0.03;
pub const TALK_MIN_FACE_AREA: f32 = 0.015;
pub const TALK_MIN_SHOT_S: f64 = 8.0;
/// Motion graphics: porsi frame berubah minimal.
pub const MG_MIN_CHANGE: f32 = 0.5;
/// Motion graphics: median porsi piksel rata minimal. Grafis asli 0,34 ke atas
/// (ikon dan gambar iklan), rekaman kamera yang detailnya berubah 0,06 sampai
/// 0,12 (dasbor mobil, teks di atas video genggam).
pub const MG_MIN_FLAT: f32 = 0.25;
/// Aksi: gerak minimal.
pub const ACTION_MIN_MOTION: f32 = 0.08;

/// Fitur satu shot untuk klasifikasi.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ShotFeatures {
    pub duration_s: f64,
    pub visual: VisualStats,
    /// `None` bila detektor wajah tidak dipakai.
    pub faces: Option<FaceStats>,
    /// `None` bila tidak ada audio.
    pub speech_ratio: Option<f32>,
    /// RMS audio dalam shot; `None` bila tidak ada audio.
    pub audio_dbfs: Option<f32>,
}

/// Tentukan profil satu shot dengan aturan berurutan dokumen arsitektur.
///
/// Satu tambahan dari dokumen: shot dengan wajah besar tidak pernah dianggap
/// rekaman layar, karena kepadatan tepi (pengganti OCR) juga tinggi pada foto detail.
pub fn classify(f: &ShotFeatures) -> Profile {
    let v = &f.visual;
    let texty = (TEXT_MIN..=TEXT_MAX).contains(&v.text_density);
    // Kepadatan tepi juga tinggi pada foto yang detail; satu wajah besar
    // berarti bukan rekaman layar (wajah webcam kecil tetap boleh).
    let large_face = f
        .faces
        .is_some_and(|fs| fs.faces >= 1 && fs.largest_area >= TALK_MIN_FACE_AREA);
    let screen =
        v.still >= SCREEN_MIN_STILL && v.motion < SCREEN_MAX_MOTION && texty && !large_face;
    let graphics = texty && v.change_rate >= MG_MIN_CHANGE && v.flat >= MG_MIN_FLAT;
    let action = v.motion >= ACTION_MIN_MOTION;
    let visual_rule = if screen {
        Some(Profile::ScreenRecording)
    } else if graphics {
        Some(Profile::MotionGraphics)
    } else if action {
        Some(Profile::Action)
    } else {
        None
    };

    // 1. Tanpa ucapan dan audio keras: musik, kecuali aturan visual cocok.
    if let (Some(speech), Some(db)) = (f.speech_ratio, f.audio_dbfs)
        && speech < MUSIC_MAX_SPEECH
        && db >= MUSIC_MIN_DBFS
    {
        return visual_rule.unwrap_or(Profile::Music);
    }
    // 2. Diam dan padat teks.
    if screen {
        return Profile::ScreenRecording;
    }
    // 3. Satu wajah besar yang berbicara dengan gerak rendah.
    let speaking = f.speech_ratio.is_some_and(|s| s > TALK_MIN_SPEECH);
    let face_ok = match f.faces {
        Some(fs) => fs.faces == 1 && fs.largest_area >= TALK_MIN_FACE_AREA,
        None => f.duration_s > TALK_MIN_SHOT_S,
    };
    if speaking && v.motion < TALK_MAX_MOTION && face_ok {
        return Profile::TalkingHead;
    }
    // 4, 5, 6.
    visual_rule.unwrap_or(Profile::Cinematic)
}

/// Profil dominan: bobot total durasi tertinggi; seri dipecah urutan enum.
pub fn dominant(items: &[(Profile, f64)]) -> Option<Profile> {
    let mut totals: std::collections::BTreeMap<Profile, f64> = std::collections::BTreeMap::new();
    for (p, d) in items {
        *totals.entry(*p).or_default() += d.max(0.0);
    }
    // BTreeMap berurutan enum; max_by memilih yang terakhir bila seri, jadi balik urutannya.
    totals
        .into_iter()
        .rev()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(p, _)| p)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feat(motion: f32, change: f32, text: f32) -> ShotFeatures {
        ShotFeatures {
            duration_s: 5.0,
            visual: VisualStats {
                motion,
                change_rate: change,
                text_density: text,
                still: 1.0,
                flat: 1.0,
            },
            faces: None,
            speech_ratio: Some(0.3),
            audio_dbfs: Some(-25.0),
        }
    }

    fn with_audio(mut f: ShotFeatures, speech: f32, db: f32) -> ShotFeatures {
        f.speech_ratio = Some(speech);
        f.audio_dbfs = Some(db);
        f
    }

    fn one_face(area: f32) -> Option<FaceStats> {
        Some(FaceStats {
            faces: 1,
            largest_area: area,
        })
    }

    #[test]
    fn quiet_steady_music_is_music() {
        let f = with_audio(feat(0.02, 0.2, 0.01), 0.0, -20.0);
        assert_eq!(classify(&f), Profile::Music);
    }

    #[test]
    fn soft_background_without_speech_is_not_music() {
        let f = with_audio(feat(0.02, 0.2, 0.01), 0.0, -45.0);
        assert_eq!(classify(&f), Profile::Cinematic);
    }

    #[test]
    fn music_with_visual_text_motion_is_motion_graphics() {
        let f = with_audio(feat(0.05, 1.0, 0.08), 0.0, -15.0);
        assert_eq!(classify(&f), Profile::MotionGraphics);
    }

    #[test]
    fn still_text_is_screen_recording() {
        assert_eq!(classify(&feat(0.001, 0.0, 0.1)), Profile::ScreenRecording);
    }

    #[test]
    fn scrolling_screen_with_unchanged_pixels_is_screen_recording() {
        // Rekaman terminal asli yang menggulir: gerak 0,013, piksel diam 0,996.
        let mut f = feat(0.013, 0.2, 0.072);
        f.visual.still = 0.996;
        assert_eq!(classify(&f), Profile::ScreenRecording);
    }

    #[test]
    fn static_camera_with_tidy_edges_is_not_screen_recording() {
        // Kamera kelas asli: gerak 0,005, tepi 0,087, tapi derau kamera membuat
        // hanya 62% piksel persis sama dengan frame sebelumnya.
        let mut f = feat(0.005, 0.0, 0.087);
        f.visual.still = 0.62;
        assert_eq!(classify(&f), Profile::Cinematic);
    }

    #[test]
    fn camera_footage_with_changing_detail_is_not_motion_graphics() {
        // Dasbor mobil asli: tepi padat dan 60% frame berubah (jalan di
        // jendela), tetapi hanya 6% piksel rata; grafis asli 34% ke atas.
        let mut f = feat(0.023, 0.6, 0.11);
        f.visual.still = 0.31;
        f.visual.flat = 0.06;
        assert_eq!(classify(&f), Profile::Cinematic);
    }

    #[test]
    fn still_noise_texture_is_not_screen_recording() {
        assert_eq!(classify(&feat(0.001, 0.0, 0.5)), Profile::Cinematic);
    }

    #[test]
    fn one_large_face_speaking_is_talking_head() {
        let mut f = with_audio(feat(0.01, 0.0, 0.02), 0.9, -20.0);
        f.faces = one_face(0.1);
        assert_eq!(classify(&f), Profile::TalkingHead);
    }

    #[test]
    fn still_detailed_shot_with_one_large_speaking_face_is_talking_head() {
        // Foto wajah yang detail: kepadatan tepi tinggi dan gerak nol, tetapi
        // ada satu wajah besar yang berbicara. Bukan rekaman layar.
        let mut f = with_audio(feat(0.0, 0.0, 0.11), 0.75, -20.0);
        f.faces = one_face(0.08);
        assert_eq!(classify(&f), Profile::TalkingHead);
    }

    #[test]
    fn screen_with_small_webcam_face_is_still_screen_recording() {
        let mut f = with_audio(feat(0.002, 0.0, 0.15), 0.8, -20.0);
        f.faces = one_face(0.01);
        assert_eq!(classify(&f), Profile::ScreenRecording);
    }

    #[test]
    fn two_faces_is_not_talking_head() {
        let mut f = with_audio(feat(0.01, 0.0, 0.02), 0.9, -20.0);
        f.faces = Some(FaceStats {
            faces: 2,
            largest_area: 0.1,
        });
        assert_eq!(classify(&f), Profile::Cinematic);
    }

    #[test]
    fn head_and_shoulders_face_is_large_enough() {
        // Wajah ~10% lebar × 21% tinggi frame 16:9 (bingkai kepala dan bahu).
        let mut f = with_audio(feat(0.01, 0.0, 0.02), 0.9, -20.0);
        f.faces = one_face(0.021);
        assert_eq!(classify(&f), Profile::TalkingHead);
    }

    #[test]
    fn tiny_face_is_not_talking_head() {
        let mut f = with_audio(feat(0.01, 0.0, 0.02), 0.9, -20.0);
        f.faces = one_face(0.01);
        assert_eq!(classify(&f), Profile::Cinematic);
    }

    #[test]
    fn unknown_faces_need_a_long_calm_speaking_shot() {
        let mut f = with_audio(feat(0.01, 0.0, 0.02), 0.9, -20.0);
        f.duration_s = 9.0;
        assert_eq!(classify(&f), Profile::TalkingHead);
        f.duration_s = 6.0;
        assert_eq!(classify(&f), Profile::Cinematic);
    }

    #[test]
    fn changing_text_is_motion_graphics() {
        assert_eq!(classify(&feat(0.05, 0.8, 0.08)), Profile::MotionGraphics);
    }

    #[test]
    fn high_motion_is_action() {
        assert_eq!(classify(&feat(0.15, 1.0, 0.02)), Profile::Action);
    }

    #[test]
    fn everything_else_is_cinematic() {
        assert_eq!(classify(&feat(0.04, 0.6, 0.03)), Profile::Cinematic);
    }

    #[test]
    fn no_audio_still_gets_a_visual_profile() {
        let mut f = feat(0.001, 0.0, 0.1);
        f.speech_ratio = None;
        f.audio_dbfs = None;
        assert_eq!(classify(&f), Profile::ScreenRecording);
        let mut g = feat(0.2, 1.0, 0.01);
        g.speech_ratio = None;
        g.audio_dbfs = None;
        assert_eq!(classify(&g), Profile::Action);
    }

    #[test]
    fn dominant_weights_by_duration() {
        let items = [
            (Profile::Action, 2.0),
            (Profile::TalkingHead, 5.0),
            (Profile::Action, 2.5),
        ];
        assert_eq!(dominant(&items), Some(Profile::TalkingHead));
        assert_eq!(
            dominant(&[(Profile::Music, 1.0), (Profile::Cinematic, 1.0)]),
            Some(Profile::Cinematic)
        );
        assert_eq!(dominant(&[]), None);
    }

    #[test]
    fn profile_json_names_and_long_sides() {
        let names: Vec<String> = [
            Profile::TalkingHead,
            Profile::Cinematic,
            Profile::MotionGraphics,
            Profile::ScreenRecording,
            Profile::Action,
            Profile::Music,
        ]
        .iter()
        .map(|p| serde_json::to_string(p).unwrap())
        .collect();
        assert_eq!(
            names,
            [
                "\"talking_head\"",
                "\"cinematic\"",
                "\"motion_graphics\"",
                "\"screen_recording\"",
                "\"action\"",
                "\"music\""
            ]
        );
        assert_eq!(Profile::TalkingHead.long_side(), 512);
        assert_eq!(Profile::Cinematic.long_side(), 768);
        assert_eq!(Profile::MotionGraphics.long_side(), 1024);
        assert_eq!(Profile::ScreenRecording.long_side(), 1280);
        assert_eq!(Profile::Action.long_side(), 640);
        assert_eq!(Profile::Music.long_side(), 768);
    }
}
