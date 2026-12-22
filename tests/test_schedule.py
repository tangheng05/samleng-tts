import sys

import pytest

from samleng.paths import ROOT

sys.path.insert(0, str(ROOT / "runners" / "train_vits"))
from schedule import lr_factor


def test_decays_to_the_final_fraction_and_stays_there():
    assert lr_factor(0, 1000, final=0.1) == 1.0
    assert lr_factor(500, 1000, final=0.1) == pytest.approx(0.1**0.5)
    assert lr_factor(1000, 1000, final=0.1) == pytest.approx(0.1)
    assert lr_factor(5000, 1000, final=0.1) == pytest.approx(0.1)


def test_warmup_starts_small_and_never_exceeds_the_decay():
    f = [lr_factor(s, 1000, final=0.1, warmup=100) for s in range(1000)]
    assert f[0] == pytest.approx(0.01)
    assert f[99] == pytest.approx(lr_factor(99, 1000, final=0.1))
    assert f.index(max(f)) == 99


def test_constant_by_default():
    assert {lr_factor(s, 10) for s in range(20)} == {1.0}
