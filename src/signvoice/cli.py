"""signvoice run SOURCE   (a video file, or 0 for the webcam)"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2

from .draw import dashboard
from .landmarks import Landmarker
from .recognizer import Classifier, Recognizer

WEIGHTS = Path(__file__).resolve().parents[2] / "weights"
WORK_WIDTH = 480


def run(source: str, out: str | None = None, show=False, speak=False, min_conf=0.5, weights=WEIGHTS) -> list:
    live = source.isdigit()
    cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW) if live and hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(int(source) if live else source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {source}. For the webcam use 0, or 1 for a second camera.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    lm, rec, signs, writer, speaker = Landmarker(Path(weights) / "holistic_landmarker.task"), None, [], None, None
    if speak:
        from .speech import Speaker
        speaker = Speaker()
    outdir = Path(out or f"runs/{'webcam' if live else Path(source).stem}")
    outdir.mkdir(parents=True, exist_ok=True)
    clf, n, t0 = Classifier(weights), 0, time.perf_counter()

    def done(s):
        if s:
            signs.append(s)
            print(f"{s.start:6.1f}s  {s.word:<14} {s.conf:.0%}", flush=True)
            if speaker:
                speaker.say(s.word)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.perf_counter() - t0 if live else n / fps
            n += 1
            # Watching a file live: drop frames the laptop has no time for, so it plays at real speed.
            if show and not live and time.perf_counter() - t0 > t + 0.15:
                if writer:
                    writer.write(view)      # keep the saved video the right length
                continue
            if rec is None:
                rec = Recognizer(clf, frame.shape[1] / frame.shape[0], min_conf)
            small = cv2.resize(frame, (WORK_WIDTH, round(frame.shape[0] * WORK_WIDTH / frame.shape[1])), interpolation=cv2.INTER_AREA)
            pt = lm(small, t * 1000)
            done(rec.update(pt, t))
            speed = f"{n / max(time.perf_counter() - t0, 1e-6):.0f} frames/s on this CPU" if live else ""
            view = dashboard(frame, pt, rec.live, signs[-1] if signs else None, [s.word for s in signs], speed)
            if not live:
                if writer is None:
                    writer = cv2.VideoWriter(str(outdir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, view.shape[1::-1])
                writer.write(view)
            if show or live:
                cv2.imshow("SignVoice - press q to stop", view)
                wait = 1 if live else max(1, int((t - (time.perf_counter() - t0)) * 1000))
                if cv2.waitKey(wait) & 0xFF in (ord("q"), 27):
                    break
        if rec:
            done(rec.finish())
    finally:
        cap.release()
        if writer:
            writer.release()
        if show or live:
            cv2.destroyAllWindows()
        if speaker:
            speaker.close()
    with open(outdir / "signs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["start_s", "end_s", "sign", "confidence"])
        w.writerows([f"{s.start:.2f}", f"{s.end:.2f}", s.word, f"{s.conf:.3f}"] for s in signs)
    print(f"{len(signs)} signs. Results in {outdir}")
    return signs


def main():
    p = argparse.ArgumentParser(prog="signvoice", description="Recognise ASL signs and speak them.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="video file, or 0 for the webcam")
    r.add_argument("source")
    r.add_argument("--out")
    r.add_argument("--show", action="store_true", help="live window for a video file")
    r.add_argument("--speak", action="store_true", help="say each sign aloud")
    r.add_argument("--min-conf", type=float, default=0.5)
    sub.add_parser("words", help="list the 250 signs")
    a = p.parse_args()
    if a.cmd == "words":
        print(", ".join(json.loads((WEIGHTS / "labels.json").read_text())))
    else:
        run(a.source, a.out, a.show, a.speak, a.min_conf)


if __name__ == "__main__":
    main()
