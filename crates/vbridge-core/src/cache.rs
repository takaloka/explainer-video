//! Cache per modul (Fase 4): kunci = hash file + versi modul + parameter.
//!
//! Hasil modul yang mahal (transkrip, VAD, scdet, proxy, wajah, OCR) disimpan
//! sebagai JSON di `<dir>/<modul>/<digest>.json`. Mengubah ambang sampler
//! tidak mengulang transkripsi, karena kunci transkrip tidak memuat ambang itu.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::Serialize;
use serde::de::DeserializeOwned;
use sha2::{Digest, Sha256};

use crate::Result;

/// Kunci satu hasil modul.
#[derive(Debug, Clone, PartialEq)]
pub struct CacheKey {
    /// sha256 file video (hex).
    pub file_sha256: String,
    /// Nama modul, juga nama subfolder cache.
    pub module: &'static str,
    /// Versi algoritma modul; naikkan bila hasilnya berubah.
    pub version: u32,
    /// Parameter yang memengaruhi hasil (termasuk id model).
    pub params: serde_json::Value,
}

impl CacheKey {
    /// sha256 hex dari seluruh isi kunci.
    pub fn digest(&self) -> String {
        let text = serde_json::json!({
            "file": self.file_sha256,
            "module": self.module,
            "version": self.version,
            "params": self.params,
        })
        .to_string();
        let hash = Sha256::digest(text.as_bytes());
        hash.iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// Cache di satu folder.
#[derive(Debug)]
pub struct Cache {
    dir: PathBuf,
    hits: AtomicUsize,
    misses: AtomicUsize,
}

impl Cache {
    /// Buka (dan buat bila perlu) folder cache.
    pub fn open(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            hits: AtomicUsize::new(0),
            misses: AtomicUsize::new(0),
        })
    }

    fn path(&self, key: &CacheKey) -> PathBuf {
        self.dir
            .join(key.module)
            .join(format!("{}.json", key.digest()))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Hasil dari cache bila ada dan terbaca; selain itu `compute`, lalu simpan.
    pub fn get_or_compute<T: Serialize + DeserializeOwned>(
        &self,
        key: &CacheKey,
        compute: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let path = self.path(key);
        if let Some(v) = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice::<T>(&b).ok())
        {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(v);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let value = compute()?;
        // Gagal menyimpan bukan galat analisis: hasilnya tetap dipakai.
        let _ = store(&path, &value);
        Ok(value)
    }

    /// Jumlah hasil yang diambil dari cache.
    pub fn hits(&self) -> usize {
        self.hits.load(Ordering::Relaxed)
    }

    /// Jumlah hasil yang dihitung ulang.
    pub fn misses(&self) -> usize {
        self.misses.load(Ordering::Relaxed)
    }
}

/// sha256 hex sebuah file model, untuk id cache mesin.
pub fn model_id(kind: &str, path: &Path) -> Result<String> {
    Ok(format!("{kind}:{}", crate::timeline::sha256_file(path)?))
}

/// Folder cache bawaan sistem operasi: `$XDG_CACHE_HOME/vbridge` atau
/// `~/.cache/vbridge` (Linux), `~/Library/Caches/vbridge` (macOS),
/// `%LOCALAPPDATA%\vbridge\cache` (Windows). `None` bila tidak bisa ditentukan.
pub fn default_dir() -> Option<PathBuf> {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if cfg!(windows) {
        env("LOCALAPPDATA").map(|d| d.join("vbridge").join("cache"))
    } else if cfg!(target_os = "macos") {
        env("HOME").map(|h| h.join("Library").join("Caches").join("vbridge"))
    } else {
        env("XDG_CACHE_HOME")
            .or_else(|| env("HOME").map(|h| h.join(".cache")))
            .map(|d| d.join("vbridge"))
    }
}

/// Tulis atomik: file sementara unik lalu rename, supaya pembaca lain
/// (proses lain atau thread lain) tidak pernah melihat file setengah jadi.
fn store<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let parent = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let tmp = parent.join(format!(
        ".tmp-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&tmp, serde_json::to_vec(value)?)?;
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn key(module: &'static str, params: serde_json::Value) -> CacheKey {
        CacheKey {
            file_sha256: "ab".repeat(32),
            module,
            version: 1,
            params,
        }
    }

    #[test]
    fn digest_changes_with_every_part() {
        let base = key("transcript", serde_json::json!({"model": "a"}));
        let d = base.digest();
        assert_eq!(d.len(), 64);
        assert_eq!(d, base.clone().digest());
        let mut other = base.clone();
        other.file_sha256 = "cd".repeat(32);
        assert_ne!(other.digest(), d);
        let mut other = base.clone();
        other.version = 2;
        assert_ne!(other.digest(), d);
        let mut other = base.clone();
        other.module = "vad";
        assert_ne!(other.digest(), d);
        let mut other = base.clone();
        other.params = serde_json::json!({"model": "b"});
        assert_ne!(other.digest(), d);
    }

    #[test]
    fn second_call_is_a_hit_and_skips_compute() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(&dir.path().join("c")).unwrap();
        let k = key("transcript", serde_json::json!({"model": "a"}));
        let calls = Cell::new(0);
        let compute = || {
            calls.set(calls.get() + 1);
            Ok(vec![1.5f64, 2.25])
        };
        let a: Vec<f64> = cache.get_or_compute(&k, compute).unwrap();
        let b: Vec<f64> = cache.get_or_compute(&k, compute).unwrap();
        assert_eq!(a, b);
        assert_eq!(calls.get(), 1);
        assert_eq!((cache.hits(), cache.misses()), (1, 1));
        assert!(dir.path().join("c/transcript").join(format!("{}.json", k.digest())).is_file());
    }

    #[test]
    fn other_params_miss() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let a: u32 = cache.get_or_compute(&key("m", serde_json::json!(1)), || Ok(1)).unwrap();
        let b: u32 = cache.get_or_compute(&key("m", serde_json::json!(2)), || Ok(2)).unwrap();
        assert_eq!((a, b), (1, 2));
        assert_eq!(cache.misses(), 2);
    }

    #[test]
    fn corrupt_file_is_recomputed_and_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let k = key("m", serde_json::json!(null));
        let _: u32 = cache.get_or_compute(&k, || Ok(7)).unwrap();
        let file = dir.path().join("m").join(format!("{}.json", k.digest()));
        std::fs::write(&file, b"{bukan json").unwrap();
        let v: u32 = cache.get_or_compute(&k, || Ok(8)).unwrap();
        assert_eq!(v, 8);
        let again: u32 = cache.get_or_compute(&k, || panic!("harus hit")).unwrap();
        assert_eq!(again, 8);
    }

    #[test]
    fn compute_error_is_not_cached() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let k = key("m", serde_json::json!(null));
        let r: Result<u32> =
            cache.get_or_compute(&k, || Err(crate::Error::Transcription("gagal".into())));
        assert!(r.is_err());
        let v: u32 = cache.get_or_compute(&k, || Ok(3)).unwrap();
        assert_eq!(v, 3);
    }

    #[test]
    fn unwritable_cache_still_returns_the_result() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        // Subfolder modul terhalang file biasa: menyimpan gagal, hasil tetap ada.
        std::fs::write(dir.path().join("m"), b"x").unwrap();
        let v: u32 = cache
            .get_or_compute(&key("m", serde_json::json!(null)), || Ok(5))
            .unwrap();
        assert_eq!(v, 5);
    }

    #[test]
    fn default_dir_ends_with_vbridge() {
        if let Some(d) = default_dir() {
            assert!(d.components().any(|c| c.as_os_str() == "vbridge"), "{}", d.display());
        }
    }
}
