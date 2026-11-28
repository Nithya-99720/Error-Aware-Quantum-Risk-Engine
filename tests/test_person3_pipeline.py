"""Person C tests: ladder telescopes, MC is unbiased, price map is affine, noise p=0 is ideal."""
import math
import numpy as np
import pandas as pd
import pytest

from person3_analysis.common import OUT, bs_call, load_inputs, oracle_point_cached
from person3_analysis.monte_carlo import mc_price, payoff_std_exact


def test_bs_put_call_parity_and_known_value():
    i = load_inputs()
    v = bs_call(i.S0, i.K_market, i.r, i.q, i.sigma, i.T)
    assert v == pytest.approx(372.1436, abs=1e-3)


@pytest.mark.parametrize("anti", [False, True])
def test_mc_unbiased_within_4_standard_errors(anti):
    i = load_inputs(); K = 25031.54
    est, se = mc_price(np.random.default_rng(1), 400_000, i.S0, K, i.r, i.q, i.sigma, i.T, antithetic=anti)
    assert abs(est - bs_call(i.S0, K, i.r, i.q, i.sigma, i.T)) < 4 * se


def test_payoff_std_matches_sample():
    i = load_inputs(); K = 25031.54
    z = np.random.default_rng(2).standard_normal(2_000_000)
    pay = np.maximum(i.S0 * np.exp((i.r - i.q - .5 * i.sigma**2) * i.T + i.sigma * math.sqrt(i.T) * z) - K, 0) * i.disc
    assert payoff_std_exact(i.S0, K, i.r, i.q, i.sigma, i.T) == pytest.approx(pay.std(), rel=5e-3)


def test_oracle_point_price_map_matches_exact_grid_plus_bias():
    o = oracle_point_cached(4, 0.1)
    assert o.price(o.a_raw) == pytest.approx(o.V_orc)
    assert o.V_orc - o.V_grid == pytest.approx(o.oracle_bias)
    assert o.sens > 0


def test_oracle_bias_scales_as_c_squared():
    b1, b2 = oracle_point_cached(4, 0.1).oracle_bias, oracle_point_cached(4, 0.05).oracle_bias
    assert b1 / b2 == pytest.approx(4.0, rel=0.02)


def test_ladder_telescopes_exactly():
    L = pd.read_csv(OUT / "tables" / "error_ladder.csv")
    assert L.telescoping_residual.abs().max() < 1e-9
    assert L.R_loader.abs().max() < 1e-8  # exact loader


def test_loader_is_exact_for_all_n():
    L = pd.read_csv(OUT / "tables" / "error_ladder.csv")
    assert (L.V_load - L.V_grid).abs().max() < 1e-8


def test_noise_free_aer_equals_ideal():
    from person3_analysis.noise_tools import build_noisy_circuits, noisy_probability
    nc = build_noisy_circuits(3, 0.1, [0, 2])
    th = math.asin(math.sqrt(nc.a_raw))
    for k in (0, 2):
        assert noisy_probability(nc.circuits[k], 0.0) == pytest.approx(math.sin((2 * k + 1) * th) ** 2, abs=1e-9)


def test_noise_strictly_degrades_contrast():
    from person3_analysis.noise_tools import build_noisy_circuits, noisy_probability
    nc = build_noisy_circuits(3, 0.1, [2])
    th = math.asin(math.sqrt(nc.a_raw)); ideal = math.sin(5 * th) ** 2
    d = [abs(noisy_probability(nc.circuits[2], p) - ideal) for p in (1e-5, 1e-4, 1e-3)]
    assert d[0] < d[1] < d[2]
