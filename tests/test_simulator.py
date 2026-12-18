import numpy as np
import pytest

from src.simulate_projectile import (analytic_no_drag, energy, flight_time, make_observations, params_from_cfg,
                                     rk4, simulate, truth_metrics)


def test_no_drag_matches_analytic():
    p = params_from_cfg("none")
    t = np.linspace(0, 4.5, 50)
    err = np.max(np.abs(simulate(p, t) - analytic_no_drag(p, t)))
    assert err < 1e-8


def test_quad_with_k0_equals_no_drag():
    p = params_from_cfg("quad").with_(k=0.0)
    t = np.linspace(0, 4.5, 30)
    assert np.max(np.abs(simulate(p, t) - analytic_no_drag(p, t))) < 1e-8


def test_flight_time_no_drag_analytic():
    p = params_from_cfg("none")
    T_an = 2 * p.v0 * np.sin(np.deg2rad(p.theta_deg)) / p.g
    assert abs(flight_time(p) - T_an) < 1e-8


def test_rk4_order_4():
    p = params_from_cfg("quad")
    ref = simulate(p, np.array([2.0]), rtol=1e-13, atol=1e-14)[0]
    errs = []
    for h in (0.1, 0.05, 0.025):
        _, z = rk4(p, 2.0, h)
        errs.append(np.linalg.norm(z[-1] - ref))
    orders = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
    assert all(3.7 < o < 4.4 for o in orders), orders


def test_energy_monotonically_decreases_with_drag():
    p = params_from_cfg("quad")
    t = np.linspace(0, flight_time(p), 500)
    E = energy(simulate(p, t), p.g)
    assert np.all(np.diff(E) < 0)


def test_energy_conserved_without_drag():
    p = params_from_cfg("none")
    t = np.linspace(0, 4.5, 200)
    E = energy(simulate(p, t), p.g)
    assert np.ptp(E) < 1e-6


def test_drag_reduces_range_and_time():
    q, n = truth_metrics(params_from_cfg("quad")), truth_metrics(params_from_cfg("none"))
    assert q["range"] < n["range"] and q["T"] < n["T"] and q["hmax"] < n["hmax"]


def test_flight_time_about_4s():
    assert 3.8 < flight_time(params_from_cfg("quad")) < 4.6


def test_observations_regimes():
    r1 = make_observations("R1", 0.0, 0)
    assert len(r1["t"]) == 200 and np.allclose(r1["x"], r1["x_clean"])
    r2 = make_observations("R2", 0.2, 0)
    assert len(r2["t"]) == 15 and not np.any((r2["t"] > 1.5 + 1e-9) & (r2["t"] < 2.5 - 1e-9))
    assert r2["t"][0] == 0 and abs(r2["t"][-1] - r2["T"]) < 1e-9
    r3 = make_observations("R3", 0.2, 0)
    assert r3["t"].max() <= 1.5 + 1e-12 and len(r3["t"]) == 20
    assert np.std(r3["x"] - r3["x_clean"]) > 0.05


@pytest.mark.parametrize("sigma", [0.05, 0.5])
def test_noise_level(sigma):
    o = make_observations("R1", sigma, 3)
    assert abs(np.std(o["x"] - o["x_clean"]) - sigma) < 0.3 * sigma
