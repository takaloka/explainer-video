//! Server HTTP `vbridge serve` (Fase 4): unggah video, analisis di latar
//! belakang, ambil timeline dan frame, susun payload Claude atau Gemini.
//!
//! Model dimuat sekali saat server mulai dan dipakai semua job. Job dijalankan
//! satu per satu (analisis sudah memakai semua inti CPU). Job hanya ada di
//! memori: setelah server dimulai ulang, folder job lama tidak dibaca lagi.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};

use anyhow::{Context, Result, anyhow};
use serde_json::{Value, json};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};
use vbridge_core::pack::{PackOptions, Target};
use vbridge_core::pipeline::{TranscriptStatus, analyze_with};

use crate::{Built, Prepared, build_detail, build_full, build_overview};

/// Pengaturan server.
pub struct Config {
    pub addr: String,
    pub data_dir: PathBuf,
    /// Bila ada, setiap permintaan `/v1/` butuh `Authorization: Bearer <token>`.
    pub token: Option<String>,
    /// Ukuran unggahan paling besar, byte.
    pub max_upload: u64,
}

/// Batas badan JSON permintaan `pack`.
const MAX_JSON: u64 = 1 << 20;

#[derive(Clone)]
struct Job {
    name: String,
    status: &'static str,
    error: Option<String>,
    summary: Option<Value>,
}

struct State {
    cfg: Config,
    prepared: Prepared,
    jobs: Mutex<HashMap<String, Job>>,
    queue: Mutex<mpsc::Sender<String>>,
}

/// Jalankan server sampai proses dihentikan. Baris pertama stdout berisi
/// alamatnya (berguna dengan `--addr 127.0.0.1:0`).
pub fn serve(cfg: Config, prepared: Prepared) -> Result<()> {
    std::fs::create_dir_all(cfg.data_dir.join("jobs"))
        .with_context(|| format!("gagal membuat {}", cfg.data_dir.display()))?;
    let server = Server::http(&cfg.addr).map_err(|e| anyhow!("gagal membuka {}: {e}", cfg.addr))?;
    let addr = server
        .server_addr()
        .to_ip()
        .map(|a| a.to_string())
        .unwrap_or_else(|| cfg.addr.clone());
    println!("Server vbridge di http://{addr}");
    std::io::stdout().flush().ok();

    let (tx, rx) = mpsc::channel::<String>();
    let state = Arc::new(State {
        cfg,
        prepared,
        jobs: Mutex::new(HashMap::new()),
        queue: Mutex::new(tx),
    });
    let worker = Arc::clone(&state);
    std::thread::spawn(move || {
        for id in rx {
            // Panic di analisis tidak boleh mematikan antrean: job itu gagal,
            // job berikutnya tetap jalan.
            let run =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| worker.run_job(&id)));
            if run.is_err() {
                worker.set(&id, |j| {
                    j.status = "failed";
                    j.error = Some("analisis berhenti tiba-tiba (panic)".into());
                });
            }
        }
    });
    for request in server.incoming_requests() {
        let st = Arc::clone(&state);
        std::thread::spawn(move || st.handle(request));
    }
    Ok(())
}

/// Bandingkan token tanpa berhenti di byte pertama yang beda.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn json_response(status: u16, body: &Value) -> Response<std::io::Cursor<Vec<u8>>> {
    Response::from_data(serde_json::to_vec(body).unwrap_or_default())
        .with_status_code(StatusCode(status))
        .with_header(header("content-type", "application/json"))
}

fn error(status: u16, msg: impl Into<String>) -> Response<std::io::Cursor<Vec<u8>>> {
    json_response(status, &json!({ "error": msg.into() }))
}

fn header(k: &str, v: &str) -> Header {
    Header::from_bytes(k.as_bytes(), v.as_bytes()).expect("header ASCII")
}

/// Id job: waktu dalam nanodetik dan penghitung, heksadesimal.
fn new_id() -> String {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!(
        "{nanos:x}{:04x}",
        SEQ.fetch_add(1, Ordering::Relaxed) & 0xffff
    )
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 40 && id.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Nama frame buatan bridge: `000001.jpg` atau `000001_02.jpg`.
fn valid_frame_name(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".jpg") else {
        return false;
    };
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    match stem.split_once('_') {
        None => stem.len() == 6 && digits(stem),
        Some((a, b)) => a.len() == 6 && digits(a) && (2..=6).contains(&b.len()) && digits(b),
    }
}

/// Ekstensi file dari nama unggahan (huruf dan angka saja), bawaan `mp4`.
fn upload_ext(name: &str) -> String {
    Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| (1..=5).contains(&e.len()) && e.bytes().all(|b| b.is_ascii_alphanumeric()))
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| "mp4".into())
}

fn query_param(query: &str, key: &str) -> Option<String> {
    query.split('&').find_map(|kv| {
        let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
        (k == key).then(|| percent_decode(v))
    })
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'%' if i + 2 < b.len() => {
                let hex = std::str::from_utf8(&b[i + 1..i + 3]).ok();
                match hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
                    Some(v) => {
                        out.push(v);
                        i += 3;
                        continue;
                    }
                    None => out.push(b'%'),
                }
            }
            b'+' => out.push(b' '),
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

impl State {
    fn job_dir(&self, id: &str) -> PathBuf {
        self.cfg.data_dir.join("jobs").join(id)
    }

    fn info(&self, id: &str, job: &Job) -> Value {
        let mut v = json!({"id": id, "name": job.name, "status": job.status});
        if let Some(e) = &job.error {
            v["error"] = json!(e);
        }
        if let Some(s) = &job.summary {
            v["summary"] = s.clone();
        }
        v
    }

    fn set(&self, id: &str, f: impl FnOnce(&mut Job)) {
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(j) = jobs.get_mut(id) {
            f(j);
        }
    }

    fn run_job(&self, id: &str) {
        // Cek dan tandai berjalan di bawah satu kunci, supaya DELETE tidak
        // bisa menyelinap di antaranya.
        let name = {
            let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
            let Some(j) = jobs.get_mut(id) else {
                return; // dihapus sebelum sempat jalan
            };
            j.status = "running";
            j.name.clone()
        };
        let dir = self.job_dir(id);
        let input = dir.join(format!("input.{}", upload_ext(&name)));
        let result = analyze_with(
            &input,
            &dir.join("out"),
            &self.prepared.opts,
            &self.prepared.engines(),
        );
        match result {
            Ok(a) => {
                let transcript = match a.transcript {
                    TranscriptStatus::Done(n) => json!(n),
                    _ => Value::Null,
                };
                let summary = json!({
                    "segments": a.timeline.segments.len(),
                    "frames": a.timeline.segments.iter().map(|s| s.frames.len()).sum::<usize>(),
                    "duration_s": a.timeline.media.duration_s,
                    "transcript_segments": transcript,
                    "notes": a.notes,
                });
                self.set(id, |j| {
                    j.status = "done";
                    j.summary = Some(summary);
                });
            }
            Err(e) => {
                let msg = e.to_string();
                self.set(id, |j| {
                    j.status = "failed";
                    j.error = Some(msg);
                });
            }
        }
    }

    fn authorized(&self, req: &Request) -> bool {
        let Some(token) = &self.cfg.token else {
            return true;
        };
        req.headers().iter().any(|h| {
            let value = h.value.as_str().trim();
            h.field.equiv("Authorization")
                && value.len() > 7
                && value[..7].eq_ignore_ascii_case("bearer ")
                && constant_time_eq(value[7..].trim().as_bytes(), token.as_bytes())
        })
    }

    fn handle(&self, mut req: Request) {
        let url = req.url().to_string();
        let (path, query) = url.split_once('?').unwrap_or((&url, ""));
        let parts: Vec<&str> = path.trim_matches('/').split('/').collect();
        let method = req.method().clone();
        if parts.first() == Some(&"v1") && !self.authorized(&req) {
            let _ = req.respond(error(
                401,
                "token salah atau tidak ada (Authorization: Bearer ...)",
            ));
            return;
        }
        let resp = match (&method, parts.as_slice()) {
            (Method::Get, ["health"]) => json_response(
                200,
                &json!({"ok": true, "version": env!("CARGO_PKG_VERSION")}),
            ),
            (Method::Post, ["v1", "jobs"]) => self.upload(&mut req, query),
            (Method::Get, ["v1", "jobs"]) => {
                let jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
                let mut list: Vec<Value> = jobs.iter().map(|(id, j)| self.info(id, j)).collect();
                list.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
                json_response(200, &json!({ "jobs": list }))
            }
            (_, ["v1", "jobs", id, rest @ ..]) if !valid_id(id) || !self.exists(id) => {
                let _ = rest;
                error(404, "job tidak ada")
            }
            (Method::Get, ["v1", "jobs", id]) => {
                let jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
                match jobs.get(*id) {
                    Some(j) => json_response(200, &self.info(id, j)),
                    None => error(404, "job tidak ada"),
                }
            }
            (Method::Delete, ["v1", "jobs", id]) => self.delete(id),
            (Method::Get, ["v1", "jobs", id, "timeline"]) => self.file(
                id,
                &self.job_dir(id).join("out").join("timeline.json"),
                "application/json",
            ),
            (Method::Get, ["v1", "jobs", id, "frames", name]) => {
                if valid_frame_name(name) {
                    self.file(
                        id,
                        &self.job_dir(id).join("out").join("frames").join(name),
                        "image/jpeg",
                    )
                } else {
                    error(404, "frame tidak ada")
                }
            }
            (Method::Post, ["v1", "jobs", id, "pack"]) => self.pack(&mut req, id),
            _ => error(404, "alamat tidak dikenal"),
        };
        let _ = req.respond(resp);
    }

    fn exists(&self, id: &str) -> bool {
        self.jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(id)
    }

    fn status(&self, id: &str) -> &'static str {
        self.jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(id)
            .map_or("missing", |j| j.status)
    }

    fn upload(&self, req: &mut Request, query: &str) -> Response<std::io::Cursor<Vec<u8>>> {
        let max = self.cfg.max_upload;
        if req.body_length().is_some_and(|n| n as u64 > max) {
            return error(413, format!("unggahan lebih besar dari batas {max} byte"));
        }
        let name = query_param(query, "name").unwrap_or_else(|| "video.mp4".into());
        let id = new_id();
        let dir = self.job_dir(&id);
        let input = dir.join(format!("input.{}", upload_ext(&name)));
        let written = std::fs::create_dir_all(&dir)
            .and_then(|()| std::fs::File::create(&input))
            .and_then(|mut f| std::io::copy(&mut req.as_reader().take(max + 1), &mut f));
        let fail = |status, msg: String| {
            let _ = std::fs::remove_dir_all(&dir);
            error(status, msg)
        };
        match written {
            Err(e) => return fail(500, format!("gagal menyimpan unggahan: {e}")),
            Ok(n) if n > max => {
                return fail(413, format!("unggahan lebih besar dari batas {max} byte"));
            }
            Ok(0) => return fail(400, "badan permintaan kosong: kirim isi file video".into()),
            Ok(_) => {}
        }
        self.jobs.lock().unwrap_or_else(|e| e.into_inner()).insert(
            id.clone(),
            Job {
                name,
                status: "queued",
                error: None,
                summary: None,
            },
        );
        let sent = self
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .send(id.clone());
        if sent.is_err() {
            return error(500, "antrean analisis berhenti");
        }
        json_response(202, &json!({"id": id, "status": "queued"}))
    }

    fn delete(&self, id: &str) -> Response<std::io::Cursor<Vec<u8>>> {
        {
            let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
            match jobs.get(id).map(|j| j.status) {
                None => return error(404, "job tidak ada"),
                Some("running") => return error(409, "job sedang berjalan"),
                Some(_) => {
                    jobs.remove(id);
                }
            }
        }
        if let Err(e) = std::fs::remove_dir_all(self.job_dir(id))
            && e.kind() != std::io::ErrorKind::NotFound
        {
            return error(500, format!("job dihapus, tetapi filenya tidak: {e}"));
        }
        json_response(200, &json!({"id": id, "deleted": true}))
    }

    fn file(&self, id: &str, path: &Path, mime: &str) -> Response<std::io::Cursor<Vec<u8>>> {
        if self.status(id) != "done" {
            return error(409, format!("job belum selesai ({})", self.status(id)));
        }
        match std::fs::read(path) {
            Ok(bytes) => Response::from_data(bytes).with_header(header("content-type", mime)),
            Err(_) => error(404, "file tidak ada"),
        }
    }

    fn pack(&self, req: &mut Request, id: &str) -> Response<std::io::Cursor<Vec<u8>>> {
        if self.status(id) != "done" {
            return error(409, format!("job belum selesai ({})", self.status(id)));
        }
        let mut body = Vec::new();
        if req
            .as_reader()
            .take(MAX_JSON + 1)
            .read_to_end(&mut body)
            .is_err()
            || body.len() as u64 > MAX_JSON
        {
            return error(413, "badan JSON terlalu besar");
        }
        match self.build(id, &body) {
            Ok(b) => json_response(200, &b.body)
                .with_header(header("x-vbridge-images", &b.stats.images.to_string()))
                .with_header(header(
                    "x-vbridge-tokens",
                    &(b.stats.image_tokens_est + b.stats.text_tokens_est).to_string(),
                )),
            Err(e) => error(400, format!("{e:#}")),
        }
    }

    fn build(&self, id: &str, body: &[u8]) -> Result<Built> {
        let req: Value = serde_json::from_slice(body).context("badan bukan JSON")?;
        let out = self.job_dir(id).join("out");
        let timeline = crate::load_timeline(&out)?;
        let s = |k: &str| req[k].as_str().map(str::to_string);
        let model = s("model").context("bidang `model` wajib")?;
        let target: Target = s("target").unwrap_or_else(|| "claude".into()).parse()?;
        let defaults = PackOptions::default();
        let opts = PackOptions {
            model,
            prompt: s("prompt").unwrap_or(defaults.prompt.clone()),
            max_tokens: req["max_tokens"]
                .as_u64()
                .map_or(defaults.max_tokens, |v| v as u32),
            max_images: req["max_images"]
                .as_u64()
                .map_or(defaults.max_images, |v| v as usize),
            target,
            ..defaults
        };
        let budget = req["budget"].as_u64();
        let no_budget = req["no_budget"].as_bool().unwrap_or(false);
        match s("stage").as_deref().unwrap_or("full") {
            "full" => build_full(&timeline, &out, &opts, budget, no_budget),
            "overview" => build_overview(&timeline, &out, &opts, budget),
            "detail" => {
                let duration = timeline.media.duration_s;
                let ranges = match &req["ranges"] {
                    Value::String(list) => {
                        vbridge_core::longform::parse_range_list(list, duration)?
                    }
                    Value::Array(_) => vbridge_core::longform::parse_ranges(
                        &json!({ "rentang": req["ranges"] }).to_string(),
                        duration,
                    )?,
                    _ => anyhow::bail!("stage detail butuh `ranges`"),
                };
                build_detail(&timeline, &out, &opts, budget, no_budget, &ranges)
            }
            other => anyhow::bail!("stage tidak dikenal: {other} (full, overview, detail)"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_ids_are_checked() {
        assert!(valid_frame_name("000001.jpg") && valid_frame_name("000001_02.jpg"));
        for bad in [
            "../timeline.json",
            "000001.png",
            "x.jpg",
            "000001_0.jpg",
            "",
        ] {
            assert!(!valid_frame_name(bad), "{bad}");
        }
        assert!(valid_id(&new_id()));
        assert!(!valid_id("..") && !valid_id(""));
        assert_ne!(new_id(), new_id());
    }

    #[test]
    fn upload_extension_and_query() {
        assert_eq!(upload_ext("klip.MOV"), "mov");
        assert_eq!(upload_ext("tanpa"), "mp4");
        assert_eq!(upload_ext("a.sh;rm"), "mp4");
        assert_eq!(
            query_param("a=1&name=klip%20saya.webm", "name").as_deref(),
            Some("klip saya.webm")
        );
        assert_eq!(query_param("a=1", "name"), None);
        assert_eq!(percent_decode("%zz%41"), "%zzA");
        assert!(constant_time_eq(b"abc", b"abc"));
        assert!(!constant_time_eq(b"abc", b"abd") && !constant_time_eq(b"abc", b"ab"));
        assert_eq!(percent_decode("%é%4"), "%é%4");
    }
}
