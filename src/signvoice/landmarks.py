"""Video frame -> 144 face, hand and pose points (MediaPipe Holistic).

Points follow the 543-point order used by the PopSign / Google sign datasets:
face 0-467, left hand 468-488, pose 489-521, right hand 522-542.
"""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146, 91, 181, 84, 17, 314, 405, 321, 375,
        78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
EYES = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398,
        33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
BROWS = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336, 46, 53, 52, 65, 55, 70, 63, 105, 66, 107]
ANCHORS = [1, 234, 454]
FACE = LIPS + EYES + BROWS + ANCHORS                      # slots 0-94
LEFT, RIGHT, POSE = slice(95, 116), slice(116, 137), slice(137, 144)
POSE_IDS = [0, 11, 12, 13, 14, 15, 16]                    # nose, shoulders, elbows, wrists
N_POINTS = 144


@contextmanager
def quiet():
    """Hide MediaPipe's C++ start-up log, which ignores Python logging. Python errors still show."""
    try:
        err = sys.__stderr__.fileno()
        keep = os.dup(err)
    except (AttributeError, OSError, ValueError):       # no real console
        yield
        return
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, err)
        yield
    finally:
        os.dup2(keep, err)
        os.close(keep)
        os.close(null)


class Landmarker:
    """Tracks one signer through a video. Use a new object (or reset) for each video."""

    def __init__(self, model: str | Path):
        self.model, self._lm = str(model), None
        self.reset()

    def close(self) -> None:
        if self._lm:
            with quiet():
                self._lm.close()
            self._lm = None

    def reset(self) -> None:
        self.close()
        opts = vision.HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model),
            running_mode=vision.RunningMode.VIDEO)
        with quiet():
            self._lm = vision.HolisticLandmarker.create_from_options(opts)
        self._last, self._first = -1, True

    def __call__(self, frame_bgr: np.ndarray, t_ms: float) -> np.ndarray:
        """Return (144, 3) image-normalised points; NaN where a part was not found."""
        t = max(int(t_ms), self._last + 1)
        self._last = t
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._first:
            with quiet():
                r = self._lm.detect_for_video(img, t)
            self._first = False
        else:
            r = self._lm.detect_for_video(img, t)
        out = np.full((N_POINTS, 3), np.nan, np.float32)
        if r.face_landmarks:
            out[:95] = [[r.face_landmarks[i].x, r.face_landmarks[i].y, r.face_landmarks[i].z] for i in FACE]
        if r.left_hand_landmarks:
            out[LEFT] = [[p.x, p.y, p.z] for p in r.left_hand_landmarks]
        if r.right_hand_landmarks:
            out[RIGHT] = [[p.x, p.y, p.z] for p in r.right_hand_landmarks]
        if r.pose_landmarks:
            out[POSE] = [[r.pose_landmarks[i].x, r.pose_landmarks[i].y, r.pose_landmarks[i].z] for i in POSE_IDS]
        return out
