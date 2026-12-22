//! Akselerasi perangkat keras (Fase 4): decode FFmpeg dengan `-hwaccel`.
//!
//! GPU hanya dipakai bila diminta. Bila hwaccel yang diminta tidak bisa
//! dipakai (tanpa driver, tanpa perangkat), analisis jatuh ke decode CPU dan
//! mencatatnya, tidak gagal. Dengan `auto`, FFmpeg memilih sendiri dan
//! diam-diam memakai CPU bila tidak ada.

use std::fmt;
use std::path::Path;
use std::str::FromStr;

use crate::{Error, Result};

/// Cara decode video oleh FFmpeg.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Hwaccel {
    /// CPU saja (bawaan, hasil sama persis di semua mesin).
    #[default]
    None,
    /// FFmpeg memilih yang tersedia, atau CPU.
    Auto,
    /// NVIDIA (NVDEC).
    Cuda,
    /// macOS.
    Videotoolbox,
    /// Windows (Direct3D 11).
    D3d11va,
    /// Linux (Intel/AMD).
    Vaapi,
    /// Intel Quick Sync.
    Qsv,
}

/// Semua nilai, untuk pesan galat dan bantuan CLI.
pub const HWACCEL_NAMES: &[&str] = &[
    "none",
    "auto",
    "cuda",
    "videotoolbox",
    "d3d11va",
    "vaapi",
    "qsv",
];

impl Hwaccel {
    /// Nama untuk `-hwaccel`, atau `None` untuk decode CPU.
    pub fn ffmpeg_name(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Auto => Some("auto"),
            Self::Cuda => Some("cuda"),
            Self::Videotoolbox => Some("videotoolbox"),
            Self::D3d11va => Some("d3d11va"),
            Self::Vaapi => Some("vaapi"),
            Self::Qsv => Some("qsv"),
        }
    }

    /// Argumen sebelum `-i`.
    pub fn input_args(self) -> Vec<&'static str> {
        match self.ffmpeg_name() {
            Some(n) => vec!["-hwaccel", n],
            None => Vec::new(),
        }
    }
}

impl fmt::Display for Hwaccel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.ffmpeg_name().unwrap_or("none"))
    }
}

impl FromStr for Hwaccel {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        let all = [
            Self::None,
            Self::Auto,
            Self::Cuda,
            Self::Videotoolbox,
            Self::D3d11va,
            Self::Vaapi,
            Self::Qsv,
        ];
        let want = s.trim().to_ascii_lowercase();
        all.into_iter()
            .find(|h| h.to_string() == want)
            .ok_or_else(|| {
                Error::InvalidOption(format!(
                    "hwaccel tidak dikenal: {s:?} (pilihan: {})",
                    HWACCEL_NAMES.join(", ")
                ))
            })
    }
}

/// Perangkat model ONNX (Silero, UltraFace, CAM++, PP-OCR).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnnxDevice {
    /// CPU (bawaan).
    #[default]
    Cpu,
    /// GPU pertama yang tersedia (CUDA, CoreML, DirectML), atau CPU.
    Auto,
    Cuda,
    /// TensorRT, dengan CUDA sebagai cadangan.
    TensorRt,
    CoreMl,
    DirectMl,
}

pub const ONNX_DEVICE_NAMES: &[&str] = &["cpu", "auto", "cuda", "tensorrt", "coreml", "directml"];

impl OnnxDevice {
    /// Execution provider ONNX Runtime yang dicoba, berurutan (kosong = CPU).
    pub fn providers(self) -> &'static [&'static str] {
        match self {
            Self::Cpu => &[],
            Self::Auto => &["CUDA", "CoreML", "DirectML"],
            Self::Cuda => &["CUDA"],
            Self::TensorRt => &["TensorRT", "CUDA"],
            Self::CoreMl => &["CoreML"],
            Self::DirectMl => &["DirectML"],
        }
    }
}

impl fmt::Display for OnnxDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let i = [
            Self::Cpu,
            Self::Auto,
            Self::Cuda,
            Self::TensorRt,
            Self::CoreMl,
            Self::DirectMl,
        ]
        .iter()
        .position(|d| d == self)
        .unwrap_or(0);
        f.write_str(ONNX_DEVICE_NAMES[i])
    }
}

impl FromStr for OnnxDevice {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        let want = s.trim().to_ascii_lowercase();
        [
            Self::Cpu,
            Self::Auto,
            Self::Cuda,
            Self::TensorRt,
            Self::CoreMl,
            Self::DirectMl,
        ]
        .into_iter()
        .find(|d| d.to_string() == want)
        .ok_or_else(|| {
            Error::InvalidOption(format!(
                "perangkat ONNX tidak dikenal: {s:?} (pilihan: {})",
                ONNX_DEVICE_NAMES.join(", ")
            ))
        })
    }
}

/// Backend GPU Whisper yang ikut dibangun (fitur `whisper-cuda`, `whisper-metal`,
/// `whisper-vulkan`, `whisper-hipblas`), atau `None` untuk CPU saja.
pub fn whisper_gpu_backend() -> Option<&'static str> {
    if cfg!(feature = "whisper-cuda") {
        Some("CUDA")
    } else if cfg!(feature = "whisper-metal") {
        Some("Metal")
    } else if cfg!(feature = "whisper-vulkan") {
        Some("Vulkan")
    } else if cfg!(feature = "whisper-hipblas") {
        Some("ROCm")
    } else {
        None
    }
}

/// Daftar metode dari keluaran `ffmpeg -hide_banner -hwaccels`.
pub fn parse_hwaccels(out: &str) -> Vec<String> {
    out.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.ends_with(':'))
        .map(str::to_string)
        .collect()
}

/// Metode hwaccel yang dikenal FFmpeg terpasang (belum tentu ada perangkatnya).
pub fn available_hwaccels() -> Result<Vec<String>> {
    let out = crate::cmd::run("ffmpeg", &["-hide_banner".as_ref(), "-hwaccels".as_ref()])?;
    Ok(parse_hwaccels(&String::from_utf8_lossy(&out)))
}

/// Apakah `hw` benar-benar bisa men-decode stream video ini: decode 1 detik
/// pertama ke null. `None` dan `Auto` selalu bisa (`Auto` jatuh ke CPU sendiri).
pub fn works(path: &Path, stream: usize, hw: Hwaccel) -> bool {
    if matches!(hw, Hwaccel::None | Hwaccel::Auto) {
        return true;
    }
    let input = crate::cmd::input(path);
    let map = format!("0:{stream}");
    let mut args: Vec<&std::ffi::OsStr> =
        vec!["-nostdin".as_ref(), "-v".as_ref(), "error".as_ref()];
    args.extend(hw.input_args().into_iter().map(std::ffi::OsStr::new));
    args.extend([
        "-t".as_ref(),
        "1".as_ref(),
        "-i".as_ref(),
        input.as_os_str(),
        "-map".as_ref(),
        map.as_ref(),
        "-an".as_ref(),
        "-f".as_ref(),
        "null".as_ref(),
        "-".as_ref(),
    ]);
    crate::cmd::run("ffmpeg", &args).is_ok()
}

/// Jalankan `f` dengan `hw`; bila decode GPU gagal di tengah video (perintah
/// FFmpeg gagal), ulang dengan CPU.
pub fn with_cpu_fallback<T>(hw: Hwaccel, f: impl Fn(Hwaccel) -> Result<T>) -> Result<T> {
    match f(hw) {
        Err(Error::CommandFailed { .. }) if hw != Hwaccel::None => f(Hwaccel::None),
        other => other,
    }
}

/// Hwaccel yang dipakai untuk analisis: `hw` bila bisa dipakai, selain itu
/// CPU dengan catatan di `notes`.
pub fn usable(path: &Path, stream: usize, hw: Hwaccel, notes: &mut Vec<String>) -> Hwaccel {
    if works(path, stream, hw) {
        return hw;
    }
    notes.push(format!(
        "decode GPU ({hw}) tidak bisa dipakai di mesin ini, video di-decode dengan CPU"
    ));
    Hwaccel::None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        for name in HWACCEL_NAMES {
            let hw: Hwaccel = name.parse().unwrap();
            assert_eq!(hw.to_string(), *name);
        }
        assert_eq!("CUDA".parse::<Hwaccel>().unwrap(), Hwaccel::Cuda);
        let err = "nvenc".parse::<Hwaccel>().unwrap_err().to_string();
        assert!(
            err.contains("nvenc") && err.contains("videotoolbox"),
            "{err}"
        );
    }

    #[test]
    fn input_args_go_before_the_input() {
        assert!(Hwaccel::None.input_args().is_empty());
        assert_eq!(Hwaccel::Cuda.input_args(), vec!["-hwaccel", "cuda"]);
        assert_eq!(Hwaccel::Auto.input_args(), vec!["-hwaccel", "auto"]);
        assert_eq!(Hwaccel::D3d11va.ffmpeg_name(), Some("d3d11va"));
    }

    #[test]
    fn onnx_device_names_and_provider_order() {
        for name in ONNX_DEVICE_NAMES {
            assert_eq!(name.parse::<OnnxDevice>().unwrap().to_string(), *name);
        }
        assert!(OnnxDevice::Cpu.providers().is_empty());
        assert_eq!(OnnxDevice::TensorRt.providers(), ["TensorRT", "CUDA"]);
        assert_eq!(OnnxDevice::Auto.providers()[0], "CUDA");
        assert!("npu".parse::<OnnxDevice>().is_err());
    }

    #[test]
    fn failed_gpu_decode_is_retried_on_cpu_only_for_command_failures() {
        let fail_gpu = |hw: Hwaccel| -> Result<&'static str> {
            if hw == Hwaccel::None {
                Ok("cpu")
            } else {
                Err(Error::CommandFailed {
                    cmd: "ffmpeg".into(),
                    code: Some(1),
                    stderr: "hwaccel".into(),
                })
            }
        };
        assert_eq!(with_cpu_fallback(Hwaccel::Cuda, fail_gpu).unwrap(), "cpu");
        let other = |_: Hwaccel| -> Result<()> { Err(Error::Parse("x".into())) };
        assert!(matches!(
            with_cpu_fallback(Hwaccel::Cuda, other),
            Err(Error::Parse(_))
        ));
        let calls = std::cell::Cell::new(0);
        let cpu_fails = |_: Hwaccel| -> Result<()> {
            calls.set(calls.get() + 1);
            fail_gpu(Hwaccel::Cuda).map(|_| ())
        };
        assert!(with_cpu_fallback(Hwaccel::None, cpu_fails).is_err());
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn parses_ffmpeg_hwaccels_listing() {
        let out = "Hardware acceleration methods:\nvdpau\ncuda\nvaapi\n\n";
        assert_eq!(parse_hwaccels(out), vec!["vdpau", "cuda", "vaapi"]);
        assert!(parse_hwaccels("").is_empty());
    }
}
