# vbridge-core

Pustaka Rust untuk mengubah video menjadi bahan yang bisa dibaca model AI:
`timeline.json` (segmen per shot, transkrip bercap waktu, profil isi, gerak
kamera dan objek, teks layar, pembicara), frame kunci JPEG, dan payload siap
kirim untuk Claude Messages API atau Gemini `generateContent`, dipangkas
sesuai anggaran token.

Butuh `ffmpeg` dan `ffprobe` di `PATH`. Fitur opsional:

| Fitur | Isi |
|---|---|
| `whisper` | Transkrip lokal dengan whisper.cpp (butuh CMake dan compiler C/C++) |
| `whisper-cuda`, `whisper-metal`, `whisper-vulkan`, `whisper-hipblas` | Whisper di GPU |
| `onnx` | Silero VAD, deteksi wajah, CAM++, PP-OCR; ONNX Runtime dimuat saat berjalan |
| `ocr` | OCR dengan ocrs (Rust 1.94 atau lebih baru) |

Contoh pemakaian ada di dokumentasi crate (`cargo doc --open -p vbridge-core`)
dan di README repositori. CLI dan server HTTP ada di crate `vbridge-cli`.
