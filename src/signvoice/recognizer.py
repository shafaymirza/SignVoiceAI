"""Streaming recogniser: landmarks in, finished signs out.

A sign is the stretch of video in which a hand is up. While the hand is up the model
gives a live guess; when the hand drops the whole stretch is classified once and kept
only if the model is confident and does not call it "no sign".
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .landmarks import LEFT, RIGHT

MAX_LEN = 64
POSE_SWAP = [137, 139, 138, 141, 140, 143, 142]
PRETTY = {"thankyou": "thank you", "callonphone": "call", "frenchfries": "french fries", "glasswindow": "window",
          "haveto": "have to", "hesheit": "he / she / it", "icecream": "ice cream", "minemy": "mine", "weus": "we",
          "owie": "ouch", "shhh": "shh"}


def swap_sides(xyz: np.ndarray) -> np.ndarray:
    """Mirror a clip so a left-handed signer looks right-handed, as in training."""
    q = xyz.copy()
    q[..., 0] = 1 - q[..., 0]
    q[:, LEFT], q[:, RIGHT] = q[:, RIGHT].copy(), q[:, LEFT].copy()
    q[:, 137:144] = q[:, POSE_SWAP]
    return q


@dataclass
class Sign:
    word: str
    conf: float
    start: float
    end: float
    top: list


class Classifier:
    def __init__(self, weights: str | Path, model: str | Path | None = None):
        weights = Path(weights)
        self.labels = json.loads((weights / "labels.json").read_text())
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.net = ort.InferenceSession(str(model or weights / "signnet.onnx"), opts, providers=["CPUExecutionProvider"])

    def __call__(self, clip: np.ndarray, aspect: float) -> np.ndarray:
        """clip (T,144,3) -> probabilities over the signs plus a last "no sign" entry."""
        seen = ~np.isnan(clip[..., 0])
        if seen[:, 95].sum() > seen[:, 116].sum():
            clip = swap_sides(clip)
        n = min(len(clip), MAX_LEN)
        idx = np.round(np.linspace(0, len(clip) - 1, n)).astype(int)
        xy = np.full((1, MAX_LEN, 144, 2), np.nan, np.float32)
        xy[0, :n] = clip[idx, :, :2]
        xy[..., 0] *= aspect
        mask = np.zeros((1, MAX_LEN), bool)
        mask[0, :n] = True
        z = self.net.run(None, {"xy": xy, "mask": mask})[0][0]
        p = np.exp(z - z.max())
        return p / p.sum()

    def top(self, p: np.ndarray, k: int = 3) -> list:
        return [(PRETTY.get(self.labels[i], self.labels[i]), float(p[i])) for i in np.argsort(-p[:-1])[:k]]


class Recognizer:
    """Two ways to end a sign: the hand leaves the picture, or the model was sure of a sign
    and then stops being sure because the next movement has begun (hand always in view)."""

    def __init__(self, classifier: Classifier, aspect: float, min_conf=0.5, min_s=0.3, gap_s=0.3, max_s=4.0,
                 sure=0.8, fall_s=0.3, min_cut=0.7):
        self.clf, self.aspect = classifier, aspect
        self.min_conf, self.min_s, self.gap_s, self.max_s = min_conf, min_s, gap_s, max_s
        self.sure, self.fall_s, self.min_cut = sure, fall_s, min_cut
        self.buf: deque = deque()
        self.last_hand = None
        self.live: list = []
        self.best: Sign | None = None       # last confident reading of the current stretch
        self.leftover = False               # True after a sign was cut off a still-raised hand
        self.prev: Sign | None = None
        self._n = 0

    @staticmethod
    def hand_up(pt: np.ndarray) -> bool:
        return not (np.isnan(pt[95, 0]) and np.isnan(pt[116, 0]))

    def _read(self, frames) -> tuple[Sign, bool]:
        """Classify frames. Returns the top sign and whether the model says it is a sign at all."""
        p = self.clf(np.stack([q for _, q in frames]), self.aspect)
        top = self.clf.top(p)
        return Sign(top[0][0], top[0][1], frames[0][0], frames[-1][0], top), p.argmax() != len(p) - 1

    def _emit(self, s: Sign | None) -> Sign | None:
        self.best = None
        # The end of a sign can look like the same sign again.
        if s and self.prev and s.word == self.prev.word and s.start - self.prev.end < 0.5:
            return None
        if s:
            self.prev = s
        return s

    def update(self, pt: np.ndarray, t: float) -> Sign | None:
        """Add one frame (t in seconds). Returns a Sign when one has just finished."""
        if self.hand_up(pt):
            self.last_hand = t
        if self.last_hand is None:
            return None
        self.buf.append((t, pt))
        if t - self.last_hand >= self.gap_s:
            return self.finish()
        self._n += 1
        if self._n % 3 or t - self.buf[0][0] < self.min_s:
            return None
        frames = list(self.buf)
        s, real = self._read(frames)
        self.live = s.top
        # A hand on its way up can look like a short sign, so a reading must last min_cut to count here.
        if real and s.conf >= self.sure and s.end - s.start >= self.min_cut:
            self.best = s
        elif self.best is None:
            # A resting hand may fill the start of the stretch: also try only the latest part.
            for length in (1.6, 1.0):
                if t - frames[0][0] > length + 0.3:
                    part = [f for f in frames if f[0] >= t - length]
                    s, real = self._read(part)
                    if real and s.conf >= self.sure:
                        self.best, self.live = s, s.top
                        self.buf = deque(part)
                        break
        elif t - self.best.end >= self.fall_s:
            done = self.best
            self.buf = deque(f for f in frames if f[0] > done.end)
            self.leftover, self.live = True, []
            return self._emit(done)
        while self.buf and t - self.buf[0][0] > self.max_s:
            self.buf.popleft()
        return None

    def finish(self) -> Sign | None:
        """The hand is gone: classify what is buffered and clear it."""
        frames = [(t, p) for t, p in self.buf if self.last_hand is not None and t <= self.last_hand]
        best, need = self.best, self.sure if self.leftover else self.min_conf
        self.buf.clear()
        self.last_hand, self.live, self.leftover = None, [], False
        shortest = 0.5 if need == self.sure else self.min_s
        if len(frames) >= 4 and frames[-1][0] - frames[0][0] >= shortest:
            s, real = self._read(frames)
            if real and s.conf >= need:
                return self._emit(s)
        return self._emit(best)
