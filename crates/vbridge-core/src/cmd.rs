//! Menjalankan program eksternal (ffmpeg, ffprobe).

use std::ffi::OsStr;
use std::io::ErrorKind;
use std::process::{Command, Stdio};

use crate::{Error, Result};

/// Argumen masukan untuk ffmpeg/ffprobe: diawali `file:` supaya nama file yang
/// mengandung titik dua (misalnya `klip:1.mp4`) tidak dibaca sebagai protokol.
pub fn input(path: &std::path::Path) -> std::ffi::OsString {
    let mut s = std::ffi::OsString::from("file:");
    s.push(path.as_os_str());
    s
}

/// Batas panjang stderr yang disimpan di pesan error (bagian akhir).
const STDERR_TAIL: usize = 4096;

/// Jalankan `program` dengan `args`, kembalikan stdout.
///
/// Kode keluar bukan nol menjadi [`Error::CommandFailed`] berisi bagian akhir
/// stderr; program yang tidak ada menjadi [`Error::ToolMissing`].
pub fn run(program: &str, args: &[&OsStr]) -> Result<Vec<u8>> {
    let output = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| match e.kind() {
            ErrorKind::NotFound => Error::ToolMissing {
                tool: program.to_string(),
            },
            _ => Error::Io(e),
        })?;
    if output.status.success() {
        return Ok(output.stdout);
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let start = stderr
        .char_indices()
        .map(|(i, _)| i)
        .find(|&i| stderr.len() - i <= STDERR_TAIL)
        .unwrap_or(stderr.len());
    Err(Error::CommandFailed {
        cmd: describe(program, args),
        code: output.status.code(),
        stderr: stderr[start..].trim_end().to_string(),
    })
}

fn describe(program: &str, args: &[&OsStr]) -> String {
    let mut s = program.to_string();
    for a in args {
        s.push(' ');
        s.push_str(&a.to_string_lossy());
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn os(args: &[&'static str]) -> Vec<&'static OsStr> {
        args.iter().map(|s| OsStr::new(*s)).collect()
    }

    #[test]
    fn run_returns_stdout() {
        let out = run("echo", &os(&["hi"])).unwrap();
        assert_eq!(out, b"hi\n");
    }

    #[test]
    fn run_reports_failure_with_stderr() {
        let err = run("sh", &os(&["-c", "echo oops >&2; exit 3"])).unwrap_err();
        match err {
            Error::CommandFailed { code, stderr, cmd } => {
                assert_eq!(code, Some(3));
                assert!(stderr.contains("oops"), "stderr: {stderr}");
                assert!(cmd.starts_with("sh "), "cmd: {cmd}");
            }
            other => panic!("salah varian: {other:?}"),
        }
    }

    #[test]
    fn run_reports_missing_tool() {
        let err = run("tidak-ada-xyz-123", &[]).unwrap_err();
        assert!(matches!(err, Error::ToolMissing { ref tool } if tool == "tidak-ada-xyz-123"));
    }
}
