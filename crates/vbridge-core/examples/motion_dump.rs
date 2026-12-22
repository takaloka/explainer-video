//! Alat kalibrasi: cetak statistik proxy per frame (selisih, tepi, gerak global
//! dan objek) sebagai CSV. Pakai: cargo run --release --example motion_dump -- video.mp4
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("pakai: motion_dump <video>")?,
    );
    let info = vbridge_core::probe::probe(&path)?;
    let (w, h) = vbridge_core::visual::proxy_dims(&info);
    eprintln!("proxy {w}x{h}");
    println!("t_s,diff,edges,dx,dy,scale,rot,valid,still,obj_cx,obj_cy,obj_vx,obj_vy,obj_area");
    for f in vbridge_core::visual::proxy_stats(&path, &info)? {
        let m = f.motion.unwrap_or_default();
        let l = m.local.unwrap_or_default();
        println!(
            "{:.3},{:.4},{:.3},{:.2},{:.2},{:.4},{:.4},{:.2},{:.3},{:.2},{:.2},{:.2},{:.2},{:.3}",
            f.t_s,
            f.diff,
            f.edges,
            m.dx,
            m.dy,
            m.scale,
            m.rot,
            m.valid,
            m.still,
            l.cx,
            l.cy,
            l.vx,
            l.vy,
            l.area
        );
    }
    Ok(())
}
