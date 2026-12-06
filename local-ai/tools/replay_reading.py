"""Replay a video through the Room's live reading meter, offline, and chart what it shows and why.

    python tools/replay_reading.py VIDEO [--gaze-model PATH] [--out DIR] [--start S] [--end S]

Frames go through the same steps as a live call: scaled to 640 px, MediaPipe
landmarks, the learned gaze network (or the iris method without --gaze-model),
a 10 fps series, and every 0.5 s the same choice the /v1/integrity/status route
makes (10 s network window, else the 3 s early detector). The host page's
smoothing (Steady in room/host.html) is replayed too.

Writes DIR/<video>.csv (one row per 0.5 s tick) and DIR/<video>.png.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from integrity.gaze import FaceTracker, GazeMonitor  # noqa: E402
from integrity.models import EARLY_FRAMES, FPS, MODEL_DIR, WINDOW_FRAMES, ReadingModel, _early_reading_score  # noqa: E402

TICK = 0.5  # the host page polls status every 500 ms


class Steady:
    """room/host.html's Steady, line for line: the number the host actually sees."""

    def __init__(self) -> None:
        self.hist: list[float | None] = []
        self.shown: float | None = None
        self.recalc_until = 0.0
        self.falling = False

    def push(self, raw: float | None, now_ms: float) -> float | None:
        self.hist = (self.hist + [raw])[-6:]
        valid = sorted(v for v in self.hist if v is not None)
        if len(valid) < min(3, len(self.hist)):
            return self.shown
        target = valid[len(valid) // 2]
        if self.shown is None:
            self.shown = target
        gap = target - self.shown
        if gap < -0.3 and self.shown >= 0.45 and not self.falling and not self.recalc_until:
            self.recalc_until = now_ms + 1200
        if self.recalc_until and now_ms < self.recalc_until:
            return self.shown
        if self.recalc_until:
            self.recalc_until = 0
            self.falling = True
        if gap > -0.05:
            self.falling = False
        if abs(gap) >= 0.02:
            self.shown += gap * 0.35 if gap > 0 else max(gap * 0.3, -0.04)
        return self.shown


def tracker_factory(gaze_model: Path | None):
    if gaze_model is None:
        return lambda: FaceTracker(MODEL_DIR)
    from integrity.learned_gaze import GazeNet, LearnedGazeTracker

    net = GazeNet(gaze_model)
    return lambda: LearnedGazeTracker(net, FaceTracker(MODEL_DIR))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--gaze-model", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--fps", type=float, default=10.0, help="frames a second sent to the tracker (the host sends ~10)")
    args = ap.parse_args()

    import cv2

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        sys.exit(f"cannot open {args.video}")
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    clock = {"t": 0.0}
    monitor = GazeMonitor(tracker_factory(args.gaze_model), clock=lambda: clock["t"])
    model = ReadingModel()
    steady = Steady()

    rows: list[dict] = []
    next_frame, next_tick, i = args.start, args.start + TICK, 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        t = i / native
        i += 1
        if t < args.start:
            continue
        if args.end is not None and t > args.end:
            break
        if t + 1e-9 >= next_frame:
            next_frame += 1.0 / args.fps
            clock["t"] = t
            x, y, found = monitor.add_frame(bgr[:, :, ::-1].copy(), t=t)
            gx, gy = x, y
        while t >= next_tick:
            now = next_tick
            clock["t"] = now
            full = model.assess(monitor.series(now - WINDOW_FRAMES / FPS, now))
            early_series = monitor.series(now - EARLY_FRAMES / FPS, now)
            early = model.assess_early(early_series)
            live = full if full is not None else early
            raw = None if live is None else float(live.probability)
            valid = np.isfinite(early_series).all(axis=1)
            spread = float(np.ptp(early_series[valid, 0])) if valid.sum() > 1 else float("nan")
            rows.append({
                "t": round(now - args.start, 2),
                "gaze_x": gx, "gaze_y": gy,
                "network": None if full is None else round(float(full.probability), 4),
                "early": round(float(_early_reading_score(early_series)), 4) if len(early_series) else None,
                "source": "none" if live is None else ("early" if live.early else "network"),
                "raw": None if raw is None else round(raw, 4),
                "shown": None if (s := steady.push(raw, now * 1000)) is None else round(s, 4),
                "x_spread_3s": round(spread, 4),
                "valid_3s": round(float(valid.mean()), 3) if len(valid) else 0.0,
            })
            next_tick += TICK
    cap.release()

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.video.stem
    with open(args.out / f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array([r["t"] for r in rows])
    num = lambda k: np.array([np.nan if r[k] is None else r[k] for r in rows], dtype=float)  # noqa: E731
    fig, (a, b) = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.4]})
    a.plot(t, num("gaze_x"), lw=0.8, color="#444", label="gaze x")
    a.plot(t, num("gaze_y"), lw=0.8, color="#bbb", label="gaze y")
    a.set_ylabel("gaze (iris units)")
    a.legend(loc="upper right", fontsize=8, frameon=False)
    b.plot(t, num("network"), lw=1, color="#2a6fdb", label="network, last 10 s")
    b.plot(t, num("early"), lw=1, color="#e08a00", label="early sweep detector, last 3 s")
    b.plot(t, num("shown"), lw=2.2, color="#c22", label="shown on host page")
    b.axhline(model.window_possible, ls=":", color="#888", lw=1)
    b.axhline(model.window_high, ls="--", color="#888", lw=1)
    b.text(t[-1], model.window_possible, " possible", va="center", fontsize=8, color="#666")
    b.text(t[-1], model.window_high, " high", va="center", fontsize=8, color="#666")
    early_used = np.array([r["source"] == "early" for r in rows])
    b.fill_between(t, 0, 1, where=early_used, color="#e08a00", alpha=0.08, step="mid", label="meter fed by early detector")
    b.set_ylim(0, 1)
    b.set_ylabel("reading score")
    b.set_xlabel("seconds")
    b.legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
    fig.suptitle(f"Reading meter replay: {args.video.name}", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out / f"{stem}.png", dpi=130)
    print(f"wrote {args.out / (stem + '.csv')} and {args.out / (stem + '.png')} ({len(rows)} ticks)")


if __name__ == "__main__":
    main()
