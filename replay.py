"""Offline replay + regression metrics for recorded sessions (`recordings/t*.jsonl` + `.mp4`).

Single-in/single-out pipeline is driven frame-by-frame from the video; the ROI is taken
from the first LOCKED frame of the matching telemetry file. No camera / GUI / ACP needed.

    python3 replay.py                       # all recordings, summary table
    python3 replay.py t8 test_20261213_190937 --verbose
"""
import argparse
import glob
import json
import os
import statistics as st
import sys

import cv2
import numpy as np

from camera import VisionPipeline

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REC_DIR = os.path.join(PKG_DIR, "recordings")


def _load_telemetry(jsonl: str) -> list[dict]:
    with open(jsonl) as f:
        return [json.loads(line) for line in f if line.strip()]


def _first_lock(rows: list[dict]) -> int:
    for r in rows:
        if r["state"] == "LOCKED" and r.get("bbox"):
            return r["f"]
    return -1


def replay(tag: str, use_acp: bool = False) -> dict | None:
    mp4 = os.path.join(REC_DIR, f"{tag}.mp4")
    jsonl = os.path.join(REC_DIR, f"{tag}.jsonl")
    if not (os.path.exists(mp4) and os.path.exists(jsonl)):
        print(f"[skip] {tag}: missing video/telemetry", file=sys.stderr)
        return None
    rows = _load_telemetry(jsonl)
    start_f = _first_lock(rows)
    if start_f < 0:
        print(f"[skip] {tag}: no LOCKED frame in telemetry", file=sys.stderr)
        return None

    cap = cv2.VideoCapture(mp4)
    pipe = VisionPipeline(use_acp=use_acp, bg_redetect_interval_s=1e9)  # bg worker is wall-clock; keep replay deterministic
    out = {"tag": tag, "frames": 0, "locked": 0, "searching": 0, "stray": 0,
           "psr": [], "pat": [], "col": [], "shp": [],
           "jump_px": 0, "aspect_drift": [], "area_ratio": [], "offframe": 0, "ref_dev": []}
    prev_c = None
    try:
        f_idx = -1
        wh0 = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            f_idx += 1
            if f_idx < start_f:
                continue
            if f_idx == start_f:
                x, y, w, h = rows[f_idx]["bbox"]
                pipe.select_roi(frame, (x, y, w, h))
                wh0 = (pipe.model.bbox[2], pipe.model.bbox[3])
                prev_c = (x + w * 0.5, y + h * 0.5)
                continue
            dt = float(np.clip(rows[f_idx]["t"] - rows[f_idx - 1]["t"], 1e-3, 0.25))
            res = pipe.process_frame(frame, dt=dt)
            out["frames"] += 1
            if res is None:
                out["stray"] += 1
                prev_c = None
                continue
            if pipe.state != "LOCKED":
                out["searching"] += 1
            else:
                out["locked"] += 1
            bx, by, bw, bh = res.bbox
            if bx < 0 or by < 0 or bx + bw > frame.shape[1] or by + bh > frame.shape[0]:
                out["offframe"] += 1
            out["psr"].append(res.psr)
            out["pat"].append(res.patch_score)
            out["col"].append(res.color_score)
            out["shp"].append(res.shape_sim)
            out["aspect_drift"].append(abs(np.log(max(1e-3, (bw / bh) / (wh0[0] / wh0[1])))))
            out["area_ratio"].append((bw * bh) / max(1.0, wh0[0] * wh0[1]))
            c = (bx + bw * 0.5, by + bh * 0.5)
            if prev_c is not None and np.hypot(c[0] - prev_c[0], c[1] - prev_c[1]) > 25.0:
                out["jump_px"] += 1
            prev_c = c
            ref = rows[f_idx].get("bbox")
            if ref and pipe.state == "LOCKED":
                out["ref_dev"].append(float(np.hypot(c[0] - (ref[0] + ref[2] * 0.5), c[1] - (ref[1] + ref[3] * 0.5))))
    finally:
        cap.release()
        pipe.close()
    return out


def summarize(o: dict) -> str:
    n = max(1, o["frames"])
    med = lambda k: st.median(o[k]) if o[k] else float("nan")
    return (
        f"{o['tag']:24s} lock={100.0 * o['locked'] / n:5.1f}% search={100.0 * o['searching'] / n:5.1f}% "
        f"stray={o['stray']:3d} offframe={o['offframe']:3d} jump={o['jump_px']:3d} "
        f"psr={med('psr'):5.2f} pat={med('pat'):.2f} shp={med('shp'):.2f} "
        f"asp_drift={med('aspect_drift'):.2f}/{max(o['aspect_drift'] or [0]):.2f} "
        f"area={med('area_ratio'):.2f}/{max(o['area_ratio'] or [0]):.2f} refdev={med('ref_dev'):5.1f}px"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="*", help="recording tags (default: all in recordings/)")
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON only")
    args = ap.parse_args()
    tags = args.tags or sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(REC_DIR, "*.jsonl")))
    results = [r for r in (replay(t) for t in tags) if r]
    if args.json:
        print(json.dumps(results, indent=1))
        return
    for r in results:
        print(summarize(r))
    agg = {k: st.median([x for r in results for x in r[k]]) if any(r[k] for r in results) else float("nan")
           for k in ("psr", "pat", "aspect_drift")}
    tot = sum(r["frames"] for r in results)
    print("-" * 120)
    print(f"TOTAL lock={100.0 * sum(r['locked'] for r in results) / max(1, tot):.1f}% "
          f"jumps={sum(r['jump_px'] for r in results)} offframe={sum(r['offframe'] for r in results)} "
          f"med_psr={agg['psr']:.2f} med_pat={agg['pat']:.2f} med_asp={agg['aspect_drift']:.2f}")


if __name__ == "__main__":
    main()
