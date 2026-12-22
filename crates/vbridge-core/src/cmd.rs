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
        .map_err(|e| spawn_error(program, e))?;
    if output.status.success() {
        return Ok(output.stdout);
    }
    Err(Error::CommandFailed {
        cmd: describe(program, args),
        code: output.status.code(),
        stderr: stderr_tail(&output.stderr),
    })
}

/// Bagian akhir stderr (paling banyak [`STDERR_TAIL`] byte), utuh per karakter.
fn stderr_tail(bytes: &[u8]) -> String {
    let stderr = String::from_utf8_lossy(bytes);
    let start = stderr
        .char_indices()
        .map(|(i, _)| i)
        .find(|&i| stderr.len() - i <= STDERR_TAIL)
        .unwrap_or(stderr.len());
    stderr[start..].trim_end().to_string()
}

fn spawn_error(program: &str, e: std::io::Error) -> Error {
    match e.kind() {
        ErrorKind::NotFound => Error::ToolMissing {
            tool: program.to_string(),
        },
        _ => Error::Io(e),
    }
}

/// Jalankan `program` dan kirim stdout ke `on_chunk` dalam potongan tepat
/// `chunk` byte (sisa yang tidak penuh dibuang), tanpa menampung semuanya.
///
/// Galat sama seperti [`run`]; galat dari `on_chunk` menghentikan proses.
pub fn run_stream(
    program: &str,
    args: &[&OsStr],
    chunk: usize,
    mut on_chunk: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    use std::io::Read;

    if chunk == 0 {
        return Err(Error::InvalidOption(
            "ukuran potongan harus lebih dari 0".into(),
        ));
    }
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| spawn_error(program, e))?;
    let mut stdout = child.stdout.take().expect("stdout dipipa");
    let mut stderr = child.stderr.take().expect("stderr dipipa");
    // stderr dibaca di thread sendiri supaya pipanya tidak penuh dan macet.
    let err_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr.read_to_end(&mut buf);
        buf
    });
    let mut buf = vec![0u8; chunk];
    let outcome = loop {
        match stdout.read_exact(&mut buf) {
            Ok(()) => {
                if let Err(e) = on_chunk(&buf) {
                    break Err(e);
                }
            }
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => break Ok(()),
            Err(e) => break Err(Error::Io(e)),
        }
    };
    if outcome.is_err() {
        let _ = child.kill();
    }
    drop(stdout);
    let status = child.wait()?;
    let err_bytes = err_reader.join().unwrap_or_default();
    outcome?;
    if status.success() {
        Ok(())
    } else {
        Err(Error::CommandFailed {
            cmd: describe(program, args),
            code: status.code(),
            stderr: stderr_tail(&err_bytes),
        })
    }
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
    #[test]
    fn run_stream_delivers_exact_chunks() {
        let mut got: Vec<Vec<u8>> = Vec::new();
        run_stream("printf", &os(&["abcdefg"]), 3, |c| {
            got.push(c.to_vec());
            Ok(())
        })
        .unwrap();
        assert_eq!(got, vec![b"abc".to_vec(), b"def".to_vec()]);
    }

    #[test]
    fn run_stream_reports_failure_with_stderr() {
        let err =
            run_stream("sh", &os(&["-c", "echo oops >&2; exit 3"]), 4, |_| Ok(())).unwrap_err();
        match err {
            Error::CommandFailed { code, stderr, .. } => {
                assert_eq!(code, Some(3));
                assert!(stderr.contains("oops"), "stderr: {stderr}");
            }
            other => panic!("salah varian: {other:?}"),
        }
    }

    #[test]
    fn run_stream_propagates_callback_error() {
        let err = run_stream("sh", &os(&["-c", "yes | head -c 100000"]), 10, |_| {
            Err(Error::Parse("berhenti".into()))
        })
        .unwrap_err();
        assert!(
            matches!(err, Error::Parse(ref m) if m == "berhenti"),
            "{err:?}"
        );
    }

    #[test]
    fn run_stream_reports_missing_tool() {
        let err = run_stream("tidak-ada-xyz-123", &[], 1, |_| Ok(())).unwrap_err();
        assert!(matches!(err, Error::ToolMissing { .. }));
    }
}
