//! Kirim payload ke API model dengan kunci milik pengguna (`vbridge send`, `vbridge ask`).

use std::time::Duration;

use anyhow::{Context, Result, bail};
use vbridge_core::answer::{Answer, parse};
use vbridge_core::pack::Target;

/// Alamat API bawaan.
pub const CLAUDE_ENDPOINT: &str = "https://api.anthropic.com";
pub const GEMINI_ENDPOINT: &str = "https://generativelanguage.googleapis.com";

/// Ke mana dan dengan kunci apa permintaan dikirim.
#[derive(Debug, Clone)]
pub struct Client {
    pub target: Target,
    /// Model untuk URL Gemini (Claude membacanya dari badan).
    pub model: Option<String>,
    pub endpoint: String,
    pub api_key: String,
    pub timeout: Duration,
}

impl Client {
    /// Kunci dari `ANTHROPIC_API_KEY` (Claude) atau `GEMINI_API_KEY` /
    /// `GOOGLE_API_KEY` (Gemini).
    pub fn from_env(
        target: Target,
        model: Option<String>,
        endpoint: Option<String>,
        timeout: Duration,
    ) -> Result<Self> {
        let vars: &[&str] = match target {
            Target::Claude => &["ANTHROPIC_API_KEY"],
            Target::Gemini => &["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        };
        let api_key = vars
            .iter()
            .find_map(|v| std::env::var(v).ok().filter(|k| !k.trim().is_empty()))
            .with_context(|| format!("kunci API belum diisi: set {}", vars.join(" atau ")))?;
        if target == Target::Gemini && model.as_deref().is_none_or(|m| m.trim().is_empty()) {
            bail!("--model wajib untuk target gemini (model ada di URL)");
        }
        let endpoint = endpoint.unwrap_or_else(|| {
            match target {
                Target::Claude => CLAUDE_ENDPOINT,
                Target::Gemini => GEMINI_ENDPOINT,
            }
            .to_string()
        });
        Ok(Self {
            target,
            model,
            endpoint: endpoint.trim_end_matches('/').to_string(),
            api_key,
            timeout,
        })
    }

    /// URL permintaan.
    pub fn url(&self) -> String {
        match self.target {
            Target::Claude => format!("{}/v1/messages", self.endpoint),
            Target::Gemini => format!(
                "{}/v1beta/models/{}:generateContent",
                self.endpoint,
                self.model.as_deref().unwrap_or_default()
            ),
        }
    }

    /// Kirim badan JSON; kembalikan jawaban dan badan jawaban mentah.
    pub fn send(&self, body: &[u8]) -> Result<(Answer, serde_json::Value)> {
        // Penyedia kripto TLS (ring) untuk seluruh proses; sudah terpasang = tidak apa.
        // ring dipilih (bukan aws-lc-rs) karena build di Windows tidak butuh
        // CMake dan NASM; ring belum punya pertukaran kunci pasca-kuantum.
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_global(Some(self.timeout))
            .build()
            .into();
        let req = agent
            .post(&self.url())
            .header("content-type", "application/json");
        let req = match self.target {
            Target::Claude => req
                .header("x-api-key", &self.api_key)
                .header("anthropic-version", "2023-06-01"),
            Target::Gemini => req.header("x-goog-api-key", &self.api_key),
        };
        let mut resp = req
            .send(body)
            .with_context(|| format!("gagal menghubungi {}", self.endpoint))?;
        let status = resp.status().as_u16();
        let text = resp
            .body_mut()
            .with_config()
            .limit(64 * 1024 * 1024)
            .read_to_string()
            .context("gagal membaca jawaban API")?;
        let json: serde_json::Value = serde_json::from_str(&text).with_context(|| {
            format!(
                "jawaban API (HTTP {status}) bukan JSON: {}",
                text.chars().take(300).collect::<String>()
            )
        })?;
        let answer = parse(self.target, &json).with_context(|| format!("HTTP {status}"))?;
        if !(200..300).contains(&status) {
            bail!("HTTP {status}");
        }
        Ok((answer, json))
    }
}
