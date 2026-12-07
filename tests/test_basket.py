"""Regression tests for the basket matrix: supports must use ALL baskets as denominator."""
import pandas as pd

from src.analysis.basket import to_matrix


def _baskets():
    return pd.DataFrame({
        "invoice": ["A", "A", "B", "B", "C", "C", "D", "D"],
        "stock_code": ["x", "y", "x", "z", "u", "v", "u", "w"],
    })


def test_matrix_keeps_baskets_without_selected_products():
    df = _baskets()
    mat = to_matrix(df, ["x", "y"], df["invoice"].unique()).sparse.to_dense().astype(bool)
    assert len(mat) == 4                      # baskets C and D contain neither x nor y but stay in the matrix
    assert abs(mat["x"].mean() - 0.5) < 1e-9  # x is in 2 of 4 baskets, not 2 of 2


def test_support_and_lift_use_the_full_basket_count():
    df = _baskets()
    mat = to_matrix(df, ["x", "y"], df["invoice"].unique()).sparse.to_dense().astype(bool)
    s_x, s_y, s_xy = mat["x"].mean(), mat["y"].mean(), (mat["x"] & mat["y"]).mean()
    assert (s_x, s_y, s_xy) == (0.5, 0.25, 0.25)
    assert abs((s_xy / s_x) / s_y - 2.0) < 1e-9   # lift = 0.5 / 0.25
