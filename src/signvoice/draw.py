"""On-screen drawing: tracked hand, live guesses, caption and transcript."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG, CARD, INK, DIM, ACC = (13, 17, 23), (24, 31, 41), (240, 244, 248), (139, 152, 168), (52, 211, 153)
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


@lru_cache(None)
def font(size: int, bold: bool = False):
    for name in (("segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf") if bold
                 else ("segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def skeleton(img: np.ndarray, pt: np.ndarray, body: bool = True) -> None:
    """Draw tracked points on a BGR frame, in place."""
    h, w = img.shape[:2]
    u = max(1, round(w / 360))
    xy = pt[:, :2] * (w, h)
    for a, b in ((138, 140), (140, 142), (139, 141), (141, 143), (138, 139)):
        if body and not np.isnan(xy[[a, b]]).any():
            cv2.line(img, *(tuple(int(v) for v in xy[i]) for i in (a, b)), (200, 190, 175), u, cv2.LINE_AA)
    for base in (95, 116):
        if np.isnan(xy[base, 0]):
            continue
        p = xy[base:base + 21].astype(int)
        for a, b in BONES:
            cv2.line(img, tuple(map(int, p[a])), tuple(map(int, p[b])), ACC[::-1], u * 2, cv2.LINE_AA)
        for q in p:
            cv2.circle(img, tuple(map(int, q)), u * 2, (255, 255, 255), -1, cv2.LINE_AA)


def fit(img: np.ndarray, w: int, h: int, cy: float = 0.5) -> np.ndarray:
    """Scale and crop to fill w x h."""
    s = max(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    y, x = int((r.shape[0] - h) * cy), (r.shape[1] - w) // 2
    return r[y:y + h, x:x + w]


def wrap(d, text, f, width):
    lines, cur = [], ""
    for word in text.split():
        t = f"{cur} {word}".strip()
        if cur and d.textlength(t, font=f) > width:
            lines.append(cur)
            cur = word
        else:
            cur = t
    return lines + ([cur] if cur else [])


def dashboard(frame: np.ndarray, pt, live, last, words, note="", h=720) -> np.ndarray:
    """Video on the left, results on the right. All inputs come from the recogniser."""
    frame = frame.copy()
    if pt is not None:
        skeleton(frame, pt)
    vw = min(int(h * frame.shape[1] / frame.shape[0]), 960)
    pw = 440
    can = Image.new("RGB", (vw + pw, h), BG)
    can.paste(Image.fromarray(cv2.cvtColor(fit(frame, vw, h), cv2.COLOR_BGR2RGB)), (0, 0))
    d = ImageDraw.Draw(can)
    x, w = vw + 28, pw - 56
    d.text((x, 24), "SignVoice", font=font(30, True), fill=INK)
    d.text((x, 86), "LAST SIGN", font=font(15, True), fill=DIM)
    d.text((x, 104), last.word if last else "-", font=font(52, True), fill=ACC if last else DIM)
    if last:
        d.text((x, 172), f"{last.conf:.0%} confident", font=font(18), fill=DIM)
    d.text((x, 222), "LIVE GUESS", font=font(15, True), fill=DIM)
    for i, (word, p) in enumerate(live[:3]):
        y = 250 + i * 54
        d.text((x, y), word, font=font(20, i == 0), fill=INK)
        d.text((x + w, y), f"{p:.0%}", font=font(20), fill=DIM, anchor="ra")
        d.rounded_rectangle((x, y + 32, x + w, y + 40), 4, fill=CARD)
        if p > .03:
            d.rounded_rectangle((x, y + 32, x + max(8, w * p), y + 40), 4, fill=ACC)
    if not live:
        d.text((x, 250), "Raise a hand to sign", font=font(20), fill=DIM)
    d.text((x, 426), "SPOKEN", font=font(15, True), fill=DIM)
    for i, line in enumerate(wrap(d, " · ".join(words), font(24), w)[-6:]):
        d.text((x, 450 + i * 34), line, font=font(24), fill=INK)
    d.text((x, h - 34), note, font=font(15), fill=DIM)
    return cv2.cvtColor(np.asarray(can), cv2.COLOR_RGB2BGR)
