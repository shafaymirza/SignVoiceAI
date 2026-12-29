"""Score the real app path on raw videos: decode, landmarks, segmentation, model.

python tools/eval_app.py clips.csv VIDEO_FOLDER   (clips.csv needs columns: video, sign, participant_id)
"""
import difflib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from signvoice.cli import WEIGHTS, WORK_WIDTH
from signvoice.landmarks import Landmarker
from signvoice.recognizer import PRETTY, Classifier, Recognizer


def one(job):
    path, sign = job
    cache = Path(path).with_suffix(".npz")
    if cache.exists():
        z = np.load(cache)
        pts, fps, asp = z["pts"], float(z["fps"]), float(z["asp"])
    else:
        cap, lm, pts = cv2.VideoCapture(path), Landmarker(WEIGHTS / "holistic_landmarker.task"), []
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        while True:
            ok, f = cap.read()
            if not ok:
                break
            asp = f.shape[1] / f.shape[0]
            pts.append(lm(cv2.resize(f, (WORK_WIDTH, round(WORK_WIDTH / asp)), interpolation=cv2.INTER_AREA), len(pts) / fps * 1000))
        pts = np.array(pts)
        np.savez_compressed(cache, pts=pts, fps=fps, asp=asp)
    rec = Recognizer(Classifier(WEIGHTS), asp)
    got = [s for i, p in enumerate(pts) if (s := rec.update(p, i / fps))]
    if s := rec.finish():
        got.append(s)
    return [(s.word, round(s.conf, 3)) for s in got]


def stream(rows):
    """One signer's clips played back to back as a single video. Returns wanted and heard words."""
    clf, rec, t, heard = Classifier(WEIGHTS), None, 0.0, []
    for path, _ in rows:
        z = np.load(Path(path).with_suffix(".npz"))
        rec = rec or Recognizer(clf, float(z["asp"]))
        for p in z["pts"]:
            if s := rec.update(p, t):
                heard.append(s.word)
            t += 1 / float(z["fps"])
    if s := rec.finish():
        heard.append(s.word)
    return [PRETTY.get(s, s) for _, s in rows], heard


if __name__ == "__main__":
    df = pd.read_csv(sys.argv[1])
    where = {p.name: str(p) for p in Path(sys.argv[2]).rglob("*.mp4")}
    df = df[df.video.isin(where)].reset_index(drop=True)
    t = time.time()
    with ProcessPoolExecutor(3) as ex:
        df["got"] = list(ex.map(one, [(where[v], s) for v, s in zip(df.video, df.sign)]))
    want = df.sign.map(lambda s: PRETTY.get(s, s))
    df["exact"] = [[w for w, _ in g] == [s] for g, s in zip(df.got, want)]
    df["silent"] = df.got.map(len) == 0
    df["wrong"] = [any(w != s for w, _ in g) for g, s in zip(df.got, want)]
    res = dict(clips=len(df), correct=float(df.exact.mean()), silent=float(df.silent.mean()), wrong_word=float(df.wrong.mean()),
               by_signer=df.groupby("participant_id").exact.mean().round(3).to_dict())
    groups = [[(where[v], s) for v, s in zip(g.video, g.sign)] for _, g in df.groupby("participant_id")]
    with ProcessPoolExecutor(4) as ex:
        pairs = list(ex.map(stream, groups))
    hit = [sum(b.size for b in difflib.SequenceMatcher(None, w, h, autojunk=False).get_matching_blocks()) for w, h in pairs]
    n = sum(len(w) for w, _ in pairs)
    res["stream"] = dict(signs=n, found=sum(hit) / n, extra_words=(sum(len(h) for _, h in pairs) - sum(hit)) / n)
    print(json.dumps(res, indent=1), f"\n{time.time() - t:.0f}s")
    df.to_csv(Path(sys.argv[1]).with_name("app_eval.csv"), index=False)
    Path(sys.argv[1]).with_name("app_eval.json").write_text(json.dumps(res, indent=1))
