#!/usr/bin/env python3
"""Ubah payload.json menjadi folder yang bisa dibaca pembaca buta: isi.md
(teks berurutan dengan penanda [gambar N]) dan gambar_N.jpg.

Pakai: python3 eval/extract_payload.py <eval_out> <mode> <tujuan>
"""
import base64, json, os, sys

def main():
    src, mode, dst = sys.argv[1:4]
    for vid in sorted(os.listdir(src)):
        p = os.path.join(src, vid, mode, "payload.json")
        if not os.path.exists(p):
            continue
        body = json.load(open(p))
        out = os.path.join(dst, vid)
        os.makedirs(out, exist_ok=True)
        lines, n = [], 0
        for msg in body["messages"]:
            for block in msg["content"]:
                if block["type"] == "text":
                    lines.append(block["text"])
                elif block["type"] == "image":
                    n += 1
                    name = f"gambar_{n:02d}.jpg"
                    open(os.path.join(out, name), "wb").write(base64.b64decode(block["source"]["data"]))
                    lines.append(f"[{name}]")
        # Prompt bawaan pack (ringkasan) dibuang: pembaca hanya menjawab pertanyaan uji.
        open(os.path.join(out, "isi.md"), "w").write("\n".join(lines) + "\n")
        print(vid, n, "gambar")

if __name__ == "__main__":
    main()
