"""Unit tests for the statistical helpers (no database needed)."""
import numpy as np

from src.analysis.eda import gini, top_share
from src.analysis.forecasting import diebold_mariano


def test_gini_extremes():
    assert abs(gini(np.ones(100))) < 1e-9
    v = np.zeros(1000); v[0] = 1
    assert gini(v) > 0.99


def test_top_share_known_case():
    v = np.array([80.0] + [5.0] * 4)          # one customer in five holds 80%
    assert abs(top_share(v, 0.2) - 80 / 100) < 1e-9


def test_diebold_mariano_detects_a_clearly_better_model():
    rng = np.random.default_rng(1)
    base = rng.normal(0, 10, 60)
    better = rng.normal(0, 2, 60)
    out = diebold_mariano(better, base, h=1)
    assert out["p_two_sided"] < 0.01 and out["dm_stat"] < 0


def test_diebold_mariano_equal_models_not_significant():
    rng = np.random.default_rng(2)
    e1, e2 = rng.normal(0, 5, 40), rng.normal(0, 5, 40)
    assert diebold_mariano(e1, e2, h=1)["p_two_sided"] > 0.05
