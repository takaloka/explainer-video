#!/usr/bin/env python3
"""Nilai keluaran vbridge terhadap kunci jawaban eval/truth.json.

Pakai: python3 eval/score.py /tmp/eval [--split calib|holdout|all] [--json out.json]
Mengukur: potongan shot (presisi, recall), profil, jumlah wajah, pembicara,
kalimat kamera (diam atau bergerak) dan teks layar (OCR) per video, plus token per menit.
"""
import argparse, difflib, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = {"hard": 0.3, "gradual": 1.0}
MOVING_WORDS = ("geser", "tilt", "zoom", "putar", "goyang", "gulir", "bergerak")

def norm(s):
    return re.sub(r"[^0-9a-z]+", " ", s.lower()).strip()

def text_hit(truth, lines):
    """Kemiripan terbaik satu teks kunci dengan gabungan baris OCR (0..1)."""
    t = norm(truth)
    best = 0.0
    cands = [norm(x) for x in lines]
    # gabungan baris berurutan, untuk judul yang terbaca terpecah dua baris
    cands += [cands[i] + " " + cands[i + 1] for i in range(len(cands) - 1)]
    for c in cands:
        if not c:
            continue
        # spasi antarkata yang hilang (mis. 'openanewbrowser') tidak dihukum
        tn, cn = t.replace(" ", ""), c.replace(" ", "")
        if t in c or tn in cn:
            return 1.0
        best = max(best, difflib.SequenceMatcher(None, tn, cn).ratio())
    return best

def wer(ref, hyp):
    """Word error rate: jarak edit kata / jumlah kata acuan."""
    r, h = norm(ref).split(), norm(hyp).split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(len(r), 1)

def camera_label(sentence):
    if sentence is None:
        return "unknown"
    s = sentence.lower()
    if any(w in s for w in MOVING_WORDS):
        return "moving"
    return "static" if "statis" in s else "unknown"

def pred_cuts(tl):
    cuts, prev = [], None
    for s in tl["segments"]:
        if prev is not None and s["shot_id"] != prev:
            cuts.append(s["start_s"])
        prev = s["shot_id"]
    return cuts

def score_cuts(truth, pred):
    tp, matched = 0, set()
    for t, kind in truth["cuts"]:
        for i, p in enumerate(pred):
            if i not in matched and abs(p - t) <= TOL[kind]:
                matched.add(i); tp += 1; break
    fp = 0
    for i, p in enumerate(pred):
        if i in matched:
            continue
        if any(abs(p - o) <= 1.0 for o in truth.get("optional_cuts", [])):
            continue
        fp += 1
    return tp, fp, len(truth["cuts"]) - tp

def tokens_per_min(logp):
    try:
        txt = open(logp).read()
    except OSError:
        return None
    m = re.search(r"([0-9]+) token per menit", txt)
    return int(m.group(1)) if m else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--split", default="all")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    truth = json.load(open(os.path.join(HERE, "truth.json")))["videos"]
    man = {v["id"]: v for v in json.load(open(os.path.join(HERE, "manifest.json")))["videos"]}
    rows, agg = [], {"tp": 0, "fp": 0, "fn": 0, "prof": [0, 0], "cam": {"ok": 0, "wrong": 0, "unknown": 0},
                     "text": [0, 0], "faces": [0, 0], "spk": [0, 0], "tpm": []}
    for vid, tr in truth.items():
        if a.split != "all" and man[vid]["split"] != a.split:
            continue
        p = os.path.join(a.dir, vid, "adaptive", "timeline.json")
        if not os.path.exists(p):
            print(f"{vid}: tidak ada keluaran", file=sys.stderr); continue
        tl = json.load(open(p))
        r = {"id": vid, "split": man[vid]["split"]}
        tp, fp, fn = score_cuts(tr, pred_cuts(tl))
        r["cuts"] = f"{tp}/{len(tr['cuts'])} (+{fp} salah)"
        agg["tp"] += tp; agg["fp"] += fp; agg["fn"] += fn
        dom = tl["media"].get("dominant_profile")
        okp = dom in tr["profiles"]
        r["profile"] = f"{dom}{'' if okp else ' X'}"
        agg["prof"][0] += okp; agg["prof"][1] += 1
        if tr["faces"] is not None:
            fc = [s.get("features", {}).get("faces") for s in tl["segments"]]
            fc = [x for x in fc if x is not None]
            mode = max(set(fc), key=fc.count) if fc else None
            r["faces"] = f"{mode} (kunci {tr['faces']})"
            agg["faces"][0] += mode == tr["faces"]; agg["faces"][1] += 1
        if tr["speakers"] is not None:
            n = len(tl.get("speakers", []))
            r["speakers"] = f"{n} (kunci {tr['speakers']})"
            agg["spk"][0] += n == tr["speakers"]; agg["spk"][1] += 1
        cams = []
        for st, en, lab in tr["camera"]:
            segs = [s for s in tl["segments"] if s["start_s"] < en and s["end_s"] > st]
            for s in segs:
                ov = min(en, s["end_s"]) - max(st, s["start_s"])
                if ov < 1.0:
                    continue
                got = camera_label(s.get("camera"))
                want = "moving" if lab in ("moving", "handheld") else "static"
                k = "unknown" if got == "unknown" else ("ok" if got == want else "wrong")
                agg["cam"][k] += 1
                cams.append(f"{s['start_s']:.0f}-{s['end_s']:.0f}:{k}")
        r["camera"] = " ".join(cams)
        lines = list(tl["media"].get("persistent_text", []))
        for s in tl["segments"]:
            lines += [o["text"] for o in s.get("on_screen_text", [])]
        hits = []
        for t in tr["texts"]:
            h = text_hit(t, lines)
            hits.append(h)
            agg["text"][0] += h >= 0.8; agg["text"][1] += 1
        r["text"] = (f"{sum(h >= 0.8 for h in hits)}/{len(hits)} ({len(lines)} baris)" if hits else f"- ({len(lines)} baris)")
        # Transkrip: WER bila ada acuan; kata di video tanpa ucapan (karangan).
        words = [x["text"] for s in tl["segments"] for x in s.get("transcript", [])]
        if tr.get("transcript_ref"):
            w = wer(tr["transcript_ref"], " ".join(words))
            r["transcript"] = f"WER {w:.2f}"
            agg.setdefault("wer", []).append(w)
        elif tr.get("speech") is False:
            n = sum(len(norm(x).split()) for x in words)
            r["transcript"] = f"{n} kata karangan" if n else "kosong (benar)"
            agg.setdefault("nospeech", [0, 0])
            agg["nospeech"][0] += n == 0; agg["nospeech"][1] += 1
        tf = tokens_per_min(os.path.join(a.dir, vid, "fixed", "log.txt"))
        ta = tokens_per_min(os.path.join(a.dir, vid, "adaptive", "log.txt"))
        r["tpm"] = f"{tf} -> {ta}"
        if tf and ta:
            agg["tpm"].append(ta / tf)
        rows.append(r)
    cols = ["id", "split", "cuts", "profile", "faces", "speakers", "camera", "text", "transcript", "tpm"]
    print("| " + " | ".join(cols) + " |"); print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    P = agg["tp"] / max(1, agg["tp"] + agg["fp"]); R = agg["tp"] / max(1, agg["tp"] + agg["fn"])
    summ = {"cut_precision": round(P, 3), "cut_recall": round(R, 3),
            "profile_ok": f"{agg['prof'][0]}/{agg['prof'][1]}", "camera": agg["cam"],
            "text_hits": f"{agg['text'][0]}/{agg['text'][1]}", "faces_ok": f"{agg['faces'][0]}/{agg['faces'][1]}",
            "speakers_ok": f"{agg['spk'][0]}/{agg['spk'][1]}",
            "tpm_ratio_max": round(max(agg["tpm"]), 3) if agg["tpm"] else None,
            "tpm_ratio_mean": round(sum(agg["tpm"]) / len(agg["tpm"]), 3) if agg["tpm"] else None,
            "transcript_wer": [round(w, 3) for w in agg.get("wer", [])],
            "no_speech_empty": "{}/{}".format(*agg["nospeech"]) if "nospeech" in agg else None}
    print("\n" + json.dumps(summ, ensure_ascii=False))
    if a.json:
        json.dump({"rows": rows, "summary": summ}, open(a.json, "w"), ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
