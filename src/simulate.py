"""Time simulation: steps the equations of motion forward in time.

Uses scipy's solve_ivp with the DOP853 method (an 8th order Runge
Kutta method with automatic step size control).
"""

import numpy as np
from scipy.integrate import solve_ivp

from src.eom import equations_of_motion


def simulate(state0, t_end, forces_moments, params,
             rtol=1e-11, atol=1e-11, t_eval=None):
    """Run the simulation from t = 0 to t_end (s).

    state0          12 starting numbers, in the order of STATE_NAMES
    forces_moments  function (t, state) -> (forces, moments), where
                    forces = (X, Y, Z) in lb and moments = (L, M, N)
                    in ft lb, both in body axes, gravity not included
    params          dict from load_navion(), plus an optional "g"
    rtol, atol      integrator tolerances (relative and absolute)
    t_eval          times to save the solution at (default: the
                    integrator's own steps)

    Returns the solve_ivp result: result.t (times) and result.y
    (states, one row per state, one column per time).
    """
    def rate(t, state):
        forces, moments = forces_moments(t, state)
        return equations_of_motion(state, forces, moments, params)

    result = solve_ivp(rate, (0.0, t_end), np.asarray(state0, dtype=float),
                       method="DOP853", rtol=rtol, atol=atol, t_eval=t_eval)
    if not result.success:
        raise RuntimeError(f"Simulation failed: {result.message}")
    return result


def no_forces(t, state):
    """Forces and moments all zero, for the group 1 tests."""
    return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
