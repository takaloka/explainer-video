#!/usr/bin/env python3
"""Jalankan vbridge pada set video uji asli (eval/manifest.json).

Pakai: python3 eval/run.py --bin target/release/vbridge --models /path/models --out /tmp/eval [--only id,id] [--modes fixed,adaptive]
Tiap video menghasilkan <out>/<id>/<mode>/timeline.json, frames/, payload.json dan log.txt.
"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ort", default=os.environ.get("ORT_DYLIB_PATH", ""))
    ap.add_argument("--only", default="")
    ap.add_argument("--modes", default="fixed,adaptive")
    ap.add_argument("--whisper", default="", help="model ggml; kosong = tanpa transkrip")
    ap.add_argument("--ocr", default="ppocr", choices=["ppocr", "ocrs"], help="mesin OCR")
    a = ap.parse_args()
    man = json.load(open(os.path.join(HERE, "manifest.json")))
    only = set(x for x in a.only.split(",") if x)
    m = a.models
    for v in man["videos"]:
        if only and v["id"] not in only:
            continue
        src = os.path.join(man["root"], v["path"])
        for mode in a.modes.split(","):
            out = os.path.join(a.out, v["id"], mode)
            os.makedirs(out, exist_ok=True)
            cmd = [a.bin, "analyze", src, "-o", out, "--sampler", mode]
            if a.whisper:
                cmd += ["--whisper-model", a.whisper]
            if mode == "adaptive":
                cmd += ["--vad-model", f"{m}/silero_vad.onnx", "--face-model", f"{m}/version-RFB-320.onnx",
                        *(["--ocr-engine", "ppocr", "--ocr-det-model", f"{m}/ch_PP-OCRv3_det_infer.onnx",
                           "--ocr-rec-model", f"{m}/ch_PP-OCRv3_rec_infer.onnx"] if a.ocr == "ppocr" else
                          ["--ocr-det-model", f"{m}/text-detection.onnx", "--ocr-rec-model", f"{m}/text-recognition.onnx"]),
                        "--speaker-model", f"{m}/wespeaker_en_voxceleb_CAM++.onnx"]
                if a.ort:
                    cmd += ["--onnxruntime", a.ort]
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True)
            dt = time.time() - t0
            log = open(os.path.join(out, "log.txt"), "w")
            log.write(" ".join(cmd) + "\n" + r.stdout + r.stderr + f"\nanalyze_s={dt:.2f} rc={r.returncode}\n")
            if r.returncode != 0:
                print(f"{v['id']}/{mode}: analyze GAGAL\n{r.stderr[-2000:]}", file=sys.stderr)
                continue
            p = subprocess.run([a.bin, "pack", out, "--model", "model-uji", "-o", os.path.join(out, "payload.json")],
                               capture_output=True, text=True)
            log.write(p.stdout + p.stderr + f"pack rc={p.returncode}\n")
            print(f"{v['id']}/{mode}: {dt:.1f} s; {p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr.strip()[-200:]}")

if __name__ == "__main__":
    main()
