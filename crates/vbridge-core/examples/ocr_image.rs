//! Alat kalibrasi OCR: baca gambar dengan ocrs (fitur `ocr`) atau PP-OCR
//! (fitur `onnx`, ONNX Runtime dari ORT_DYLIB_PATH) dan cetak barisnya.
//! Pakai: cargo run --release --features ocr,onnx --example ocr_image -- <ocrs|ppocr> det.onnx rec.onnx gambar...
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        return Err("pakai: ocr_image <ocrs|ppocr> <det.onnx> <rec.onnx> <gambar>...".into());
    }
    let reader: Box<dyn vbridge_core::ocr::TextReader> = match a[1].as_str() {
        #[cfg(feature = "ocr")]
        "ocrs" => Box::new(vbridge_core::ocrs_reader::OcrsReader::new(
            a[2].as_ref(),
            a[3].as_ref(),
        )?),
        #[cfg(feature = "onnx")]
        "ppocr" => Box::new(vbridge_core::ppocr::PpOcrReader::new(
            a[2].as_ref(),
            a[3].as_ref(),
        )?),
        e => return Err(format!("mesin tidak tersedia di build ini: {e}").into()),
    };
    for p in &a[4..] {
        let img = image::open(p)?.to_rgb8();
        for l in reader.read(&img)? {
            println!("{p}\t{:?}\t{}", l.bbox, l.text);
        }
    }
    Ok(())
}
