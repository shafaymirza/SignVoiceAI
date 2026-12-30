"""The app itself, end to end, on real files."""
import sys

import cv2
import numpy as np
import pytest

from signvoice import cli

SAMPLE = cli.Path(__file__).resolve().parents[1] / "samples" / "test_signs.mp4"


def make(path, frames):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, frames[0].shape[1::-1])
    for f in frames:
        w.write(f)
    w.release()
    return str(path)


def test_sample_video_start_is_read_right(tmp_path, capfd):
    cap = cv2.VideoCapture(str(SAMPLE))
    clip = make(tmp_path / "start.mp4", [cap.read()[1] for _ in range(130)])
    signs = cli.run(clip, out=str(tmp_path / "out"))
    assert [s.word for s in signs] == ["hello", "mom"]
    assert (tmp_path / "out" / "signs.csv").read_text().count("\n") == 3
    assert cv2.VideoCapture(str(tmp_path / "out" / "annotated.mp4")).get(cv2.CAP_PROP_FRAME_COUNT) == 130
    assert "INFO" not in capfd.readouterr().err


def test_video_without_hands_says_so(tmp_path, capsys):
    assert cli.run(make(tmp_path / "b.mp4", [np.zeros((120, 160, 3), np.uint8)] * 8), out=str(tmp_path)) == []
    assert "No hand was seen" in capsys.readouterr().out


def test_bad_inputs_give_a_clear_message(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="No such video"):
        cli.run(str(tmp_path / "nope.mp4"))
    (tmp_path / "x.mp4").write_text("not a video")
    with pytest.raises(SystemExit, match="Cannot open"):
        cli.run(str(tmp_path / "x.mp4"))
    monkeypatch.setattr(sys, "argv", ["signvoice", "run", "a.mp4", "--min-conf", "5"])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 2
