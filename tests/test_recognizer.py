import numpy as np
import pytest

from signvoice.cli import WEIGHTS
from signvoice.recognizer import Classifier, Recognizer, swap_sides


class Fake:
    """Always sure it is sign 0, unless told to answer 'no sign'."""
    def __init__(self, none=False):
        self.none = none

    def __call__(self, clip, aspect):
        return np.array([.04, .06, .9]) if self.none else np.array([.9, .06, .04])

    def top(self, p, k=3):
        return [("yes", float(p[0])), ("no", float(p[1]))]


def frames(up):
    for i, u in enumerate(up):
        p = np.full((144, 3), .5, np.float32)
        p[95:137] = np.nan
        if u:
            p[116:137] = .5
        yield i / 30, p


def play(clf, up):
    r = Recognizer(clf, 1.0)
    out = [s for t, p in frames(up) if (s := r.update(p, t))]
    return out + ([s] if (s := r.finish()) else [])


def test_two_signs_split_by_a_dropped_hand():
    got = play(Fake(), [0] * 10 + [1] * 25 + [0] * 15 + [1] * 25 + [0] * 15)
    assert [s.word for s in got] == ["yes", "yes"]
    assert got[0].end < got[1].start


def test_short_dropout_does_not_split_a_sign():
    assert len(play(Fake(), [1] * 12 + [0] * 4 + [1] * 12 + [0] * 12)) == 1


class Changing:
    """Sure of 'yes' for clips up to 1 s, then 'no sign' because a second movement got mixed in."""
    def __call__(self, clip, aspect):
        return np.array([.95, .03, .02]) if len(clip) <= 30 else np.array([.1, .1, .8])

    top = Fake.top


def test_sign_is_cut_when_the_hand_never_leaves():
    r = Recognizer(Changing(), 1.0)
    got = [s for t, p in frames([1] * 45) if (s := r.update(p, t))]
    assert [s.word for s in got] == ["yes"] and .8 < got[0].end < 1.1


def test_no_sign_and_blips_are_silent():
    assert play(Fake(none=True), [1] * 30 + [0] * 15) == []
    assert play(Fake(), [1] * 4 + [0] * 15) == []
    assert play(Fake(), [0] * 60) == []


def test_swap_sides_is_its_own_inverse():
    x = np.random.rand(5, 144, 3).astype(np.float32)
    assert np.allclose(swap_sides(swap_sides(x)), x, atol=1e-6)


@pytest.mark.skipif(not (WEIGHTS / "signnet.onnx").exists(), reason="no weights")
def test_left_handed_signer_gets_the_same_answer():
    clf = Classifier(WEIGHTS)
    x = np.random.default_rng(0).random((20, 144, 3)).astype(np.float32)
    x[:, 95:116] = np.nan
    a, b = clf(x, 1.0), clf(swap_sides(x), 1.0)
    assert len(clf.labels) == 250 and np.isclose(a.sum(), 1, atol=1e-4)
    assert np.allclose(a, b, atol=1e-3)
