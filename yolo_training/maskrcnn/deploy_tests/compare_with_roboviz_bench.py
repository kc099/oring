"""
Compare what RoboViz (RoboViz.Bench) decided with what Python expects for the same images and the same model.

    python deploy_tests/compare_with_roboviz_bench.py --bench <bench_results.csv> --expected results/expected_<model>.csv
                                                      [--threshold 0.5] [--out mismatches.csv]

RoboViz.Bench writes one row per camera image: set,cam,file,verdict,...,n_det,top_score,...,fail_reasons
(top_score is the best Mask R-CNN score above the threshold, 0 when nothing passed it).
For CAM2 RoboViz first measures the geometry; when that fails (REWORK / REJECT) the Mask R-CNN result is thrown away,
so those rows say nothing about the model and are left out (counted as "geometry decided").

Rows are matched on camera + file name. Reported:
  verdict agreement   Mask R-CNN flagged a defect in RoboViz (n_det > 0) vs in Python (any score >= threshold)
  score difference    |RoboViz top_score - Python top_score| where both flagged the image
RoboViz prepares CAM1 frames with a different resize filter (GDI+ bicubic; Python: OpenCV INTER_AREA), so a few CAM1
disagreements with scores near the threshold are expected. CAM2 uses INTER_AREA on both sides since 2026-12-02 and
CAM3/CAM4 (4x4 bin, RoboViz rounds down) should agree.
Exit code 1 when more than --max-mismatch-pct of the compared images disagree.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, help="CSV written by RoboViz.Bench --out")
    ap.add_argument("--expected", required=True, help="expected_<model>.csv from evaluate_se_data.py")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--max-mismatch-pct", type=float, default=3.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    expected = {}
    with open(a.expected, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            expected[(r["cam"].upper(), r["file"].lower())] = r

    compared, geo_decided, unmatched = [], 0, 0
    with open(a.bench, newline="", encoding="utf-8") as f:
        for b in csv.DictReader(f):
            n_det = int(b["n_det"] or 0)
            if b["verdict"] != "PASS" and n_det == 0:
                geo_decided += 1          # geometry failed: the Mask R-CNN result was discarded by RoboViz
                continue
            e = expected.get((b["cam"].upper(), b["file"].lower()))
            if e is None:
                unmatched += 1
                continue
            rb = n_det > 0
            py_top = float(e["top_score"])
            rp = py_top >= a.threshold
            compared.append({"cam": b["cam"], "file": b["file"], "folder": f"{e['model_folder']}/{e['class']}",
                             "truth": e["truth"], "roboviz_defect": rb, "python_defect": rp,
                             "roboviz_top": float(b["top_score"] or 0), "python_top": py_top, "agree": rb == rp})

    if not compared:
        print(f"nothing to compare ({geo_decided} rows decided by geometry, {unmatched} rows not in the expected CSV)")
        return 1
    by_cam = defaultdict(lambda: [0, 0])
    for c in compared:
        by_cam[c["cam"]][0] += 1
        by_cam[c["cam"]][1] += 0 if c["agree"] else 1
    both = [abs(c["roboviz_top"] - c["python_top"]) for c in compared if c["roboviz_defect"] and c["python_defect"]]
    bad = [c for c in compared if not c["agree"]]
    pct = 100 * len(bad) / len(compared)

    print(f"compared {len(compared)} images ({geo_decided} left out: geometry decided, {unmatched} not in expected CSV)")
    for cam, (n, k) in sorted(by_cam.items()):
        print(f"  {cam}: {n - k}/{n} verdicts agree")
    if both:
        print(f"score difference where both flagged: mean {sum(both) / len(both):.4f}, max {max(both):.4f}")
    print(f"disagreements: {len(bad)} ({pct:.1f}%)")
    for c in sorted(bad, key=lambda c: abs(c["python_top"] - a.threshold))[:30]:
        print(f"  {c['cam']} {c['file']:32s} {c['truth']:15s} RoboViz {'DEFECT' if c['roboviz_defect'] else 'good  '} "
              f"({c['roboviz_top']:.3f})  Python {'DEFECT' if c['python_defect'] else 'good  '} ({c['python_top']:.3f})")
    if a.out:
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(compared[0].keys()))
            w.writeheader()
            w.writerows(compared)
        print(f"written: {a.out}")
    ok = pct <= a.max_mismatch_pct
    print("RESULT:", "OK" if ok else f"TOO MANY DISAGREEMENTS (> {a.max_mismatch_pct}%)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
