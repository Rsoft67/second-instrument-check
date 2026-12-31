import numpy as np
from chemo import PLS, choose, offset_transfer, piecewise_transfer, snv, spread

rng = np.random.default_rng(0)


def test_all_components_equal_least_squares():
    x = rng.normal(size=(40, 6))
    y = x @ np.arange(1, 7) + rng.normal(size=40)
    a = np.column_stack([np.ones(40), x])
    exact = a @ np.linalg.lstsq(a, y, rcond=None)[0]
    assert np.allclose(PLS(x, y, 6).predict(x, 6), exact)


def test_offset_repairs_a_constant_shift():
    x = rng.normal(size=(30, 20))
    shift = rng.normal(size=20)
    second = x + shift
    move = offset_transfer(second[:3], x[:3])
    assert np.allclose(move(second), x)


def test_piecewise_repairs_a_change_of_gain():
    x = rng.normal(size=(60, 5))
    second = 0.8 * x + 0.3
    move = piecewise_transfer(second[:50], x[:50], half=0, ridge=1e-9)
    assert np.allclose(move(second), x, atol=1e-6)


def test_spread_starts_with_the_two_most_different_samples():
    x = np.array([[0.0], [1.0], [2.0], [9.0], [5.0]])
    assert set(spread(x, 2)) == {0, 3}
    assert set(spread(x, 3)) == {0, 3, 4}


def test_cross_validation_finds_two_hidden_factors():
    t = rng.normal(size=(80, 2))
    x = t @ rng.normal(size=(2, 50)) + 0.01 * rng.normal(size=(80, 50))
    y = t @ [1.0, -2.0] + 0.01 * rng.normal(size=80)
    assert choose(x, y, 8, np.random.default_rng(1)) == 2
    assert np.allclose(snv(x).std(1), 1)
