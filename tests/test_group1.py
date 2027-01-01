"""Group 1 tests: the simulator obeys basic physics.

Requirements R1.1 to R1.3 in docs/system-requirements.txt. R1.4 to
R1.6 need the aerodynamics and the trim solver, so they come later.

The rotation matrix below is built from three single axis rotations,
on purpose a different route from the written out matrix in
src/eom.py, so the tests do not just repeat the code they check.
"""

import numpy as np
import pytest

from src.data import G, load_navion
from src.simulate import no_forces, simulate


def params_with(g):
    """Navion data with gravity set to g (0 turns gravity off)."""
    p = load_navion()
    p["g"] = g
    return p


def body_to_ned(phi, theta, psi):
    """Body axes to north, east, down, as three single rotations:
    heading about z, then pitch about y, then bank about x."""
    cf, sf = np.cos(phi), np.sin(phi)
    ct, st = np.cos(theta), np.sin(theta)
    cp, sp = np.cos(psi), np.sin(psi)
    Rz = np.array([[cp, -sp, 0], [sp, cp, 0], [0, 0, 1]])
    Ry = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]])
    Rx = np.array([[1, 0, 0], [0, cf, -sf], [0, sf, cf]])
    return Rz @ Ry @ Rx


def test_R1_1_straight_flight_with_no_forces():
    """No gravity, no aerodynamics, no thrust: 176 ft/s, wings level,
    nose 10 deg up, heading 30 deg, no rotation. After 60 s the speed
    and attitude are unchanged and the airplane has moved 176 x 60 ft
    along its nose direction."""
    theta0, psi0 = np.radians(10.0), np.radians(30.0)
    state0 = [176.0, 0, 0, 0, 0, 0, 0.0, theta0, psi0, 0, 0, 0]
    out = simulate(state0, 60.0, no_forces, params_with(0.0))
    end = out.y[:, -1]

    assert end[0:3] == pytest.approx([176.0, 0, 0], abs=1e-6)   # u, v, w
    assert end[3:6] == pytest.approx([0, 0, 0], abs=1e-9)       # p, q, r
    assert end[6:9] == pytest.approx([0, theta0, psi0], abs=1e-6)

    direction = body_to_ned(0.0, theta0, psi0) @ np.array([1.0, 0, 0])
    north, east, down = 176.0 * 60.0 * direction
    assert end[9] == pytest.approx(north, abs=1e-3)
    assert end[10] == pytest.approx(east, abs=1e-3)
    assert end[11] == pytest.approx(-down, abs=1e-3)   # h = minus down


def test_R1_2_rotation_with_no_moments():
    """No forces, no moments, spinning mostly about the roll axis (the
    smallest inertia, which is a stable spin) with small pitch and yaw
    rates, so pitch stays far from 90 deg (assumptions log 3.11). The
    angular momentum seen from the ground and the rotational kinetic
    energy must not change."""
    p = params_with(0.0)
    I = np.array([p["Ix"], p["Iy"], p["Iz"]])
    state0 = [176.0, 0, 0, 1.0, 0.05, 0.05, 0, 0, 0, 0, 0, 0]
    out = simulate(state0, 60.0, no_forces, p,
                   t_eval=np.linspace(0, 60, 601))

    theta = out.y[7]
    assert np.max(np.abs(theta)) < np.radians(45), "pitch came too near 90 deg"

    H0 = KE0 = None
    for k in range(out.y.shape[1]):
        rates = out.y[3:6, k]
        phi, th, psi = out.y[6:9, k]
        H = body_to_ned(phi, th, psi) @ (I * rates)   # angular momentum, ground axes
        KE = 0.5 * np.sum(I * rates**2)
        if k == 0:
            H0, KE0 = H, KE
        assert np.linalg.norm(H - H0) / np.linalg.norm(H0) < 1e-6
        assert abs(KE - KE0) / KE0 < 1e-6


def test_R1_3_free_fall():
    """Gravity only, starting from rest, level: after 10 s the
    vertical speed is g t and the height lost is g t^2 / 2."""
    t = 10.0
    out = simulate([0.0] * 12, t, no_forces, params_with(G))
    end = out.y[:, -1]
    w, h = end[2], end[11]
    assert w == pytest.approx(G * t, rel=1e-6)            # down is positive w
    assert -h == pytest.approx(0.5 * G * t**2, rel=1e-6)
