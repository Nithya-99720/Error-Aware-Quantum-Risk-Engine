"""Classical Monte Carlo baselines for the European call under risk-neutral GBM."""
from __future__ import annotations
import math
import numpy as np
from scipy.stats import norm


def terminal_prices(S0, r, q, sigma, T, z):
    return S0 * np.exp((r - q - 0.5 * sigma**2) * T + sigma * math.sqrt(T) * z)


def mc_price(rng, n_samples, S0, K, r, q, sigma, T, antithetic=False):
    """Discounted call price estimate and its standard error using n_samples payoff evaluations."""
    disc = math.exp(-r * T)
    if antithetic:
        m = n_samples // 2
        z = rng.standard_normal(m)
        pay = 0.5 * (np.maximum(terminal_prices(S0, r, q, sigma, T, z) - K, 0)
                     + np.maximum(terminal_prices(S0, r, q, sigma, T, -z) - K, 0))
        return disc * pay.mean(), disc * pay.std(ddof=1) / math.sqrt(m)
    z = rng.standard_normal(n_samples)
    pay = np.maximum(terminal_prices(S0, r, q, sigma, T, z) - K, 0)
    return disc * pay.mean(), disc * pay.std(ddof=1) / math.sqrt(n_samples)


def payoff_std_exact(S0, K, r, q, sigma, T):
    """Exact std of the DISCOUNTED payoff (one sample), by quadrature in z."""
    z = np.linspace(-9, 9, 400001)
    pay = np.maximum(terminal_prices(S0, r, q, sigma, T, z) - K, 0) * math.exp(-r * T)
    w = norm.pdf(z)
    m1 = np.trapezoid(pay * w, z)
    m2 = np.trapezoid(pay**2 * w, z)
    return math.sqrt(m2 - m1**2)


def antithetic_pair_std_exact(S0, K, r, q, sigma, T):
    """Exact std of the discounted antithetic-pair average (one pair = two payoff evaluations)."""
    z = np.linspace(-9, 9, 400001)
    f = lambda zz: np.maximum(terminal_prices(S0, r, q, sigma, T, zz) - K, 0) * math.exp(-r * T)
    pair = 0.5 * (f(z) + f(-z))
    w = norm.pdf(z)
    m1 = np.trapezoid(pair * w, z)
    return math.sqrt(np.trapezoid(pair**2 * w, z) - m1**2)
