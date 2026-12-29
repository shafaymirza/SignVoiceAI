"""Build the demo video (1080x1350) from PopSign test clips.

Every word, percentage and hand outline on screen comes from the same recogniser the app uses.
python tools/make_reel.py VIDEO_FOLDER OUT.mp4      (run tools/eval_app.py's landmark cache first)
"""
import json
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from signvoice.cli import WEIGHTS
from signvoice.draw import ACC, BG, DIM, INK, fit, font, skeleton
from signvoice.recognizer import PRETTY, Classifier, Recognizer

W, H, FPS, SR = 1080, 1350, 30, 44100
TOP = 132                 # header height; the video fills the rest
READ = 32                 # frames each recognised word stays up
CREDIT = "Video: PopSign ASL v1.0, Georgia Tech, CC BY 4.0. Cropped, joined, overlays added."
STORY = [("4a.8039", ["hello", "mom"]), ("4a.8033", ["hungry", "food"]), ("4a.8031", ["thirsty", "water"]),
         ("4a.8032", ["please", "thankyou"])]
GRID_WORD = "icecream"


class Clip:
    def __init__(self, path, clf):
        z = np.load(path.with_suffix(".npz"))
        self.path, self.pts, self.fps, self.asp = path, z["pts"], float(z["fps"]), float(z["asp"])
        self.want = PRETTY.get(path.parent.name, path.parent.name)
        up = [i for i, p in enumerate(self.pts) if Recognizer.hand_up(p)]
        self.a, self.b = (max(0, up[0] - 5), min(len(self.pts), up[-1] + 26)) if up else (0, len(self.pts))
        rec, self.live, self.signs = Recognizer(clf, self.asp), [], []
        for i in range(self.a, self.b):
            s = rec.update(self.pts[i], i / self.fps)
            self.live.append(list(rec.live))
            if s:
                self.signs.append((i - self.a, s))
        if s := rec.finish():
            self.signs.append((self.b - self.a - 1, s))
        self.ok = [s.word for _, s in self.signs] == [self.want]
        self.conf = self.signs[0][1].conf if self.ok else 0
        self.n = self.b - self.a
        # Highest and lowest point of the hands and face while signing, for framing.
        y = self.pts[self.a:self.b, :, 1]
        self.y0, self.y1 = float(np.nanpercentile(np.nanmin(y[:, :137], 1), 3)) - .08, float(np.nanpercentile(y[:, 95:137], 99))

    def frames(self):
        cap = cv2.VideoCapture(str(self.path))
        out = []
        for i in range(self.b):
            ok, f = cap.read()
            if not ok:
                break
            if i >= self.a:
                f = cv2.resize(f, (W, round(W / self.asp)), interpolation=cv2.INTER_AREA)
                skeleton(f, self.pts[i], body=False)
                out.append(f)
        return out + [out[-1]] * (self.n - len(out))


def frame_up(f, c):
    """Crop to the video area, keeping the hands and face in view."""
    h, room = f.shape[0], H - TOP
    y = c.y0 * h if (c.y1 - c.y0) * h > room else (c.y0 * h + c.y1 * h - room) / 2
    y = int(np.clip(y, 0, h - room))
    im = Image.new("RGB", (W, H), BG)
    im.paste(rgb(f[y:y + room]), (0, TOP))
    return im


def shade(img, top, strength=235):
    """Darken towards the bottom so text stays readable on any clip."""
    g = np.clip((np.arange(H) - top) / (H - top), 0, 1) ** .75 * strength
    a = Image.fromarray(np.repeat(g[:, None], W, 1).astype(np.uint8))
    img.paste(Image.new("RGB", (W, H), BG), (0, 0), a)


def centre(d, y, text, size, fill=INK, bold=True):
    d.text((W / 2, y), text, font=font(size, bold), fill=fill, anchor="ma")


def say(word, cache={}):
    """Word -> mono samples from the system voice, as the app speaks it."""
    if word not in cache:
        import pyttsx3
        p = Path(tempfile.gettempdir()) / f"signvoice_{re.sub('[^a-z]', '', word)}.wav"
        e = pyttsx3.init()
        e.setProperty("rate", 165)
        e.setProperty("voice", e.getProperty("voices")[-1].id)
        e.save_to_file(word, str(p))
        e.runAndWait()
        del e
        with wave.open(str(p)) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
            if w.getnchannels() == 2:
                x = x.reshape(-1, 2).mean(1)
            x = np.interp(np.arange(0, len(x), w.getframerate() / SR), np.arange(len(x)), x)
        on = np.where(abs(x) > .01)[0]
        cache[word] = x[on[0]:on[-1]] * (.8 / abs(x).max())
    return cache[word]


class Reel:
    def __init__(self, out):
        self.tmp = Path(out).with_suffix(".silent.mp4")
        self.out, self.n, self.voice = out, 0, []
        self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                                   "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", str(self.tmp)], stdin=subprocess.PIPE)

    def add(self, im):
        self.p.stdin.write(im.tobytes())
        self.n += 1

    def speak(self, word):
        self.voice.append((self.n / FPS, word))

    def close(self):
        self.p.stdin.close()
        self.p.wait()
        a = np.zeros(int((self.n / FPS + .1) * SR), np.float32)
        for t, w in self.voice:
            s, i = say(w), int(t * SR)
            s = s[:len(a) - i]
            a[i:i + len(s)] += s
        wav = str(self.tmp) + ".wav"
        with wave.open(wav, "wb") as f:
            f.setparams((1, 2, SR, 0, "NONE", ""))
            f.writeframes((np.clip(a, -1, 1) * 32000).astype(np.int16).tobytes())
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(self.tmp), "-i", wav, "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                        "-shortest", "-movflags", "+faststart", str(self.out)], check=True)
        self.tmp.unlink()
        Path(wav).unlink()


def rgb(f):
    return Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))


def main():
    root, out = Path(sys.argv[1]), sys.argv[2]
    res = json.loads((Path(__file__).parents[1] / "docs" / "results.json").read_text())
    app = json.loads((Path(__file__).parents[1] / "docs" / "app_eval.json").read_text())
    clf = Classifier(WEIGHTS)
    pool = {}
    for p in sorted(root.rglob("*.mp4")):
        pool.setdefault((re.search(r"4a\.\d+", p.name)[0], p.parent.name), []).append(p)

    def best(signer, sign):
        c = [Clip(p, clf) for p in pool[signer, sign]]
        good = [x for x in c if x.ok]
        if not good:
            raise SystemExit(f"the app does not get {signer} {sign} right, pick another word")
        return max(good, key=lambda x: x.conf)

    reel, said = Reel(out), []
    hook = 0
    for signer, signs in STORY:
        last = None
        for sign in signs:
            c = best(signer, sign)
            print(signer, sign, f"{c.conf:.2f}", c.n, "frames", flush=True)
            at, s = c.signs[0]
            print('   view needs', round((c.y1 - c.y0) * W / c.asp), 'of', H - TOP)
            fs = c.frames()
            for i, f in enumerate(fs + [None] * max(0, READ - (c.n - at))):
                if f is None:                       # short hold so the word can be read and heard
                    f = keep
                keep = f
                if i == at:
                    last = s
                    said.append(s.word)
                    reel.speak(s.word)
                im = frame_up(f, c)
                shade(im, 800 if i >= at else 1080)
                d = ImageDraw.Draw(im)
                live = c.live[i] if i < c.n else []
                if i >= at:
                    centre(d, 990, s.word, 130, ACC)
                    centre(d, 1152, f"{s.conf:.0%} confident", 38, INK, False)
                elif live:
                    word, p = live[0]
                    d.rounded_rectangle((60, 1150, 640, 1222), 20, fill=BG)
                    d.text((84, 1160), word, font=font(38, True), fill=INK)
                    d.rounded_rectangle((400, 1180, 610, 1194), 7, fill=(45, 55, 68))
                    if p > .07:
                        d.rounded_rectangle((400, 1180, 400 + 210 * p, 1194), 7, fill=ACC)
                centre(d, 1236, "   ".join(said[-5:]), 36, INK, False)
                centre(d, 1308, CREDIT, 19, (190, 198, 208), False)
                a, b = ("Sign language in. ", "Voice out.") if hook < 130 else ("Runs on my laptop. ", "No GPU.")
                fnt = font(58, True)
                x = (W - d.textlength(a + b, font=fnt)) / 2
                d.text((x, 26), a, font=fnt, fill=INK)
                d.text((x + d.textlength(a, font=fnt), 26), b, font=fnt, fill=ACC)
                hook += 1
                reel.add(im)

    people = sorted({k[0] for k in pool})
    grid = [max((Clip(p, clf) for p in pool[s, GRID_WORD]), key=lambda x: (x.ok, x.conf)) for s in people]
    print("grid", [(s, c.ok, [x.word for _, x in c.signs]) for s, c in zip(people, grid)])
    gf, spoke = [c.frames() for c in grid], False
    cw, ch = W // 4, 440
    for i in range(max(c.n for c in grid) + 30):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        centre(d, 60, "8 people it never saw in training", 54)
        centre(d, 134, "Same sign, 8 different rooms", 36, DIM, False)
        for k, (c, f) in enumerate(zip(grid, gf)):
            x, y = (k % 4) * cw, 220 + (k // 4) * (ch + 90)
            im.paste(rgb(fit(f[min(i, len(f) - 1)], cw - 8, ch, .6)), (x + 4, y))
            hit = [s for at, s in c.signs if i >= at]
            if hit:
                d.text((x + cw / 2, y + ch + 14), hit[-1].word, font=font(38, True), fill=ACC if hit[-1].word == c.want else (248, 113, 113), anchor="ma")
        if not spoke and any(i >= at for c in grid for at, _ in c.signs):
            reel.speak(PRETTY.get(GRID_WORD, GRID_WORD))
            spoke = True
        centre(d, 1306, CREDIT, 19, DIM, False)
        reel.add(im)

    t = res["test"]
    for i in range(150):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        k = min(1, i / 24)
        k = 1 - (1 - k) ** 3
        centre(d, 170, f"{t['top1'] * k:.1%}", 210, ACC)
        centre(d, 430, "of signs named correctly", 50)
        centre(d, 500, f"{t['clips']:,} test clips, 8 unseen people", 38, DIM, False)
        centre(d, 556, f"{app['correct']:.1%} in the full laptop app, {app['clips']} random videos", 38, DIM, False)
        for j, (a, b) in enumerate((("250", "signs"), ("47", "people in the data"), ("0", "GPUs needed to run it"))):
            y = 670 + j * 126
            d.text((400, y), a, font=font(88, True), fill=INK, anchor="ra")
            d.text((440, y + 34), b, font=font(44), fill=DIM)
        centre(d, 1090, "SignVoice", 64)
        centre(d, 1175, "Free and open source on GitHub", 38, DIM, False)
        centre(d, 1262, "Recognises single signs, not full ASL sentences", 30, DIM, False)
        reel.add(im)
    reel.close()
    print("seconds", reel.n / FPS)


if __name__ == "__main__":
    main()
