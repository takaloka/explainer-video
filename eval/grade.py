#!/usr/bin/env python3
"""Nilai jawaban pembaca buta dengan kunci kata di eval/truth.json.

Pakai: python3 eval/grade.py answers_f1.json answers_f3.json
Jawaban benar bila setiap kelompok kata kunci punya sekurangnya satu yang muncul
dan jawabannya bukan "tidak tahu". Soal transkrip dilewati bila tidak ada transkrip.
Hasil kata kunci perlu dicek manual; kolom terakhir mencetak jawabannya.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))

def ok(ans, keys):
    a = ans.lower()
    if "tidak tahu" in a:
        return False
    return all(any(k.lower() in a for k in group) for group in keys)

def main():
    truth = json.load(open(os.path.join(HERE, "truth.json")))["videos"]
    files = sys.argv[1:]
    answers = [json.load(open(f)) for f in files]
    tot = {f: {} for f in files}
    for vid, tr in truth.items():
        for q in tr["questions"]:
            row = [q["id"], q["kind"]]
            for f, a in zip(files, answers):
                ans = a.get(q["id"], "")
                r = ok(ans, q["keys"])
                tot[f].setdefault(q["kind"], [0, 0])
                tot[f][q["kind"]][0] += r
                tot[f][q["kind"]][1] += 1
                row.append(("BENAR" if r else "salah") + ": " + ans)
            print(" | ".join(row))
    for f in files:
        allc = sum(v[0] for v in tot[f].values()); alln = sum(v[1] for v in tot[f].values())
        print(os.path.basename(f), f"{allc}/{alln}", {k: f"{v[0]}/{v[1]}" for k, v in tot[f].items()})

if __name__ == "__main__":
    main()
