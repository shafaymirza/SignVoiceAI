"""Set the app's splitting rules on validation people, never on test people.

python tools/tune_split.py val_clips.npz [model.onnx]     (val_clips.npz comes from the training job)

Each person's clips are scored one by one and joined into one long video.
Clips are joined without a pause, and frames without a hand are already removed from them, so a
gain here does not always carry over to raw video. Confirm it with eval_app.py.
"""
import difflib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from signvoice.cli import WEIGHTS
from signvoice.recognizer import PRETTY, Classifier, Recognizer

FPS, PER_PERSON = 30, 60
# One setting is changed at a time, starting from the app's own values.
TRY = dict(sure=[.7, .9], min_cut=[.5, .9], fall_s=[.2, .4], min_conf=[.4, .6])


def load(path):
    z = np.load(path)
    ends = z["length"].cumsum()
    pts = z["pts"]                      # read once: every z["pts"] unpacks the whole file again
    clips = [np.concatenate([pts[e - n:e], np.zeros((n, 144, 1), "f4")], -1) for e, n in zip(ends, z["length"])]
    return clips, z["label"], z["who"], z["aspect"]


def play(clf, aspect, pts, **kw):
    rec = Recognizer(clf, aspect, **kw)
    got = [s for i, p in enumerate(pts) if (s := rec.update(p, i / FPS))]
    got.append(rec.finish())
    return [s.word for s in got if s]


def person(job):
    path, model, who, per_person, kw = job
    clf = Classifier(WEIGHTS, model)
    clips, label, whos, aspect = load(path)
    keep = np.flatnonzero(whos == who)[:per_person]
    want = [PRETTY.get(clf.labels[label[i]], clf.labels[label[i]]) for i in keep]
    single = [play(clf, aspect[i], clips[i], **kw) for i in keep]
    order = np.random.default_rng(0).permutation(len(keep))
    heard = play(clf, aspect[keep[0]], np.concatenate([clips[keep[k]] for k in order]), **kw)
    hit = sum(b.size for b in difflib.SequenceMatcher(None, [want[k] for k in order], heard, autojunk=False).get_matching_blocks())
    return (len(keep), sum(g == [w] for g, w in zip(single, want)), sum(any(x != w for x in g) for g, w in zip(single, want)),
            hit, len(heard) - hit)


def evaluate(ex, path, model, per_person=125, **kw):
    people = sorted(set(np.load(path)["who"]))
    n, ok, wrong, hit, extra = np.sum(list(ex.map(person, [(path, model, w, per_person, kw) for w in people])), 0)
    return dict(single=ok / n, single_wrong=wrong / n, stream_found=hit / n, stream_extra=extra / n)


if __name__ == "__main__":
    path, model = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None
    with ProcessPoolExecutor(6) as ex:
        for kw in [{}] + [{k: v} for k, vs in TRY.items() for v in vs]:
            r = evaluate(ex, path, model, PER_PERSON, **kw)
            total = r["single"] + r["stream_found"] - r["single_wrong"] - r["stream_extra"]
            print(kw or "now", {k: round(float(v), 3) for k, v in r.items()}, "total", round(float(total), 3), flush=True)
