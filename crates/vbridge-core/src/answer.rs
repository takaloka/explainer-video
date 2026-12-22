//! Membaca jawaban model (Fase 4): Claude Messages API dan Gemini generateContent.

use serde_json::Value;

use crate::pack::Target;
use crate::{Error, Result};

/// Jawaban teks model dan pemakaian tokennya.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Answer {
    pub text: String,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    /// Alasan berhenti (`end_turn`, `max_tokens`, `STOP`, `MAX_TOKENS`, ...).
    pub stop_reason: Option<String>,
}

/// Baca badan jawaban `target`. Galat API (badan `error`) dan jawaban tanpa
/// teks (diblokir, kosong) menjadi [`Error::Api`].
pub fn parse(target: Target, body: &Value) -> Result<Answer> {
    match target {
        Target::Claude => parse_claude(body),
        Target::Gemini => parse_gemini(body),
    }
}

fn texts<'a>(blocks: impl Iterator<Item = &'a Value>) -> String {
    blocks
        .filter_map(|b| b["text"].as_str())
        .collect::<String>()
}

fn parse_claude(body: &Value) -> Result<Answer> {
    if body["type"] == "error" || body.get("error").is_some_and(Value::is_object) {
        let e = &body["error"];
        return Err(Error::Api(format!(
            "Claude: {} {}",
            e["type"].as_str().unwrap_or("error"),
            e["message"].as_str().unwrap_or("")
        )));
    }
    let blocks = body["content"]
        .as_array()
        .map(|v| v.as_slice())
        .unwrap_or(&[]);
    let text = texts(blocks.iter().filter(|b| b["type"] == "text"));
    let stop_reason = body["stop_reason"].as_str().map(str::to_string);
    if text.trim().is_empty() {
        return Err(Error::Api(format!(
            "Claude menjawab tanpa teks (stop_reason {})",
            stop_reason.as_deref().unwrap_or("tidak ada")
        )));
    }
    Ok(Answer {
        text,
        input_tokens: body["usage"]["input_tokens"].as_u64(),
        output_tokens: body["usage"]["output_tokens"].as_u64(),
        stop_reason,
    })
}

fn parse_gemini(body: &Value) -> Result<Answer> {
    if let Some(e) = body.get("error").filter(|e| e.is_object()) {
        return Err(Error::Api(format!(
            "Gemini: {} {} {}",
            e["code"],
            e["status"].as_str().unwrap_or(""),
            e["message"].as_str().unwrap_or("")
        )));
    }
    let first = &body["candidates"][0];
    let stop_reason = first["finishReason"].as_str().map(str::to_string);
    let parts = first["content"]["parts"]
        .as_array()
        .map(|v| v.as_slice())
        .unwrap_or(&[]);
    let text = texts(parts.iter());
    if text.trim().is_empty() {
        let why = body["promptFeedback"]["blockReason"]
            .as_str()
            .map(|r| format!("prompt diblokir: {r}"))
            .or_else(|| stop_reason.as_ref().map(|r| format!("finishReason {r}")))
            .unwrap_or_else(|| "tanpa kandidat".into());
        return Err(Error::Api(format!("Gemini menjawab tanpa teks ({why})")));
    }
    Ok(Answer {
        text,
        input_tokens: body["usageMetadata"]["promptTokenCount"].as_u64(),
        output_tokens: body["usageMetadata"]["candidatesTokenCount"].as_u64(),
        stop_reason,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // Contoh berbentuk format jawaban yang didokumentasikan (bukan rekaman API asli).
    #[test]
    fn claude_text_blocks_and_usage() {
        let body = json!({
            "id": "msg_01", "type": "message", "role": "assistant",
            "content": [
                {"type": "text", "text": "Di detik 12,5 "},
                {"type": "text", "text": "orang itu menoleh."}
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1834, "output_tokens": 12}
        });
        let a = parse(Target::Claude, &body).unwrap();
        assert_eq!(a.text, "Di detik 12,5 orang itu menoleh.");
        assert_eq!((a.input_tokens, a.output_tokens), (Some(1834), Some(12)));
        assert_eq!(a.stop_reason.as_deref(), Some("end_turn"));
    }

    #[test]
    fn claude_error_body() {
        let body = json!({"type": "error", "error": {"type": "invalid_request_error", "message": "too many images"}});
        let e = parse(Target::Claude, &body).unwrap_err().to_string();
        assert!(
            e.contains("invalid_request_error") && e.contains("too many images"),
            "{e}"
        );
    }

    #[test]
    fn gemini_parts_and_usage_metadata() {
        let body = json!({
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": "Ringkasan: "}, {"text": "dua orang bicara."}]},
                "finishReason": "STOP"
            }],
            "usageMetadata": {"promptTokenCount": 5012, "candidatesTokenCount": 9, "totalTokenCount": 5021}
        });
        let a = parse(Target::Gemini, &body).unwrap();
        assert_eq!(a.text, "Ringkasan: dua orang bicara.");
        assert_eq!((a.input_tokens, a.output_tokens), (Some(5012), Some(9)));
        assert_eq!(a.stop_reason.as_deref(), Some("STOP"));
    }

    #[test]
    fn gemini_error_and_blocked_prompt() {
        let err = json!({"error": {"code": 400, "message": "Request payload size exceeds the limit", "status": "INVALID_ARGUMENT"}});
        let e = parse(Target::Gemini, &err).unwrap_err().to_string();
        assert!(
            e.contains("400") && e.contains("INVALID_ARGUMENT") && e.contains("payload size"),
            "{e}"
        );
        let blocked = json!({"promptFeedback": {"blockReason": "SAFETY"}});
        let e = parse(Target::Gemini, &blocked).unwrap_err().to_string();
        assert!(e.contains("SAFETY"), "{e}");
        let empty = json!({"candidates": [{"finishReason": "MAX_TOKENS"}]});
        let e = parse(Target::Gemini, &empty).unwrap_err().to_string();
        assert!(e.contains("MAX_TOKENS"), "{e}");
    }

    #[test]
    fn claude_without_text_is_an_error() {
        let body = json!({"type": "message", "content": [], "stop_reason": "max_tokens"});
        assert!(parse(Target::Claude, &body).is_err());
    }
}
