"""Tests for src/data.py and for the Navion data file itself.

The last two tests repeat the consistency checks in
docs/assumptions-log.txt items 1.8 and 2.1, so they run on every
commit instead of only once by hand.
"""

import pytest

from src.data import G, load_navion, load_navion_table

d = load_navion()


def test_file_loads_every_entry():
    table = load_navion_table()
    assert len(table) == 77
    for name, (value, units, source) in table.items():
        assert units, f"{name} has no units"
        assert source, f"{name} has no source"


def test_key_values():
    assert d["S"] == 184.0            # Fig. X 1, not the 180 in Table X A
    assert d["Iz"] == 3530.0
    assert d["Cm_q"] == -9.96
    assert d["Cm_de"] == -0.869       # derived, assumptions log 1.8
    assert d["omega_sp"] == 3.6083


def test_dynamic_pressure():
    qbar = 0.5 * d["rho"] * d["VTo"] ** 2
    assert qbar == pytest.approx(d["qbar"], rel=2e-3)


def test_mass_from_weight():
    assert d["W"] / G == pytest.approx(d["m"], rel=1e-3)


def test_dimensional_derivatives_match_teper():
    """Rebuild all 20 dimensional derivatives in Tables X D and X E
    from the nondimensional ones, with the formulas on Teper p. A 9.
    In stability axes U0 = VTo and W0 = 0. Ixz = 0, so primed and
    unprimed lateral derivatives are equal."""
    rho, V, S, c, b, m = d["rho"], d["VTo"], d["S"], d["c"], d["b"], d["m"]
    Ix, Iy, Iz = d["Ix"], d["Iy"], d["Iz"]
    k = rho * S * V / (2 * m)

    rebuilt = {
        "Xu": -2 * k * d["CD"],
        "Xw": k * (d["CL"] - d["CD_alpha"]),
        "Zu": -2 * k * d["CL"],
        "Zw": -k * (d["CL_alpha"] + d["CD"]),
        "Z_de": -rho * S * V**2 / (2 * m) * d["CL_de"],
        "Mw": rho * S * c * V / (2 * Iy) * d["Cm_alpha"],
        "Mwdot": rho * S * c**2 / (4 * Iy) * d["Cm_alphadot"],
        "Mq": rho * S * c**2 * V / (4 * Iy) * d["Cm_q"],
        "Yv": k * d["CY_beta"],
        "Ystar_dr": k * d["CY_dr"],
        "Lp_beta": rho * S * V**2 * b / (2 * Ix) * d["Cl_beta"],
        "Lp_p": rho * S * V * b**2 / (4 * Ix) * d["Cl_p"],
        "Lp_r": rho * S * V * b**2 / (4 * Ix) * d["Cl_r"],
        "Lp_da": rho * S * V**2 * b / (2 * Ix) * d["Cl_da"],
        "Lp_dr": rho * S * V**2 * b / (2 * Ix) * d["Cl_dr"],
        "Np_beta": rho * S * V**2 * b / (2 * Iz) * d["Cn_beta"],
        "Np_p": rho * S * V * b**2 / (4 * Iz) * d["Cn_p"],
        "Np_r": rho * S * V * b**2 / (4 * Iz) * d["Cn_r"],
        "Np_da": rho * S * V**2 * b / (2 * Iz) * d["Cn_da"],
        "Np_dr": rho * S * V**2 * b / (2 * Iz) * d["Cn_dr"],
    }
    assert len(rebuilt) == 20
    for name, value in rebuilt.items():
        assert value == pytest.approx(d[name], rel=1e-3), name


def test_cm_de_backed_out_from_m_de():
    """Cm_de is not in Teper Table X B. It was backed out from M_de
    (Table X D) with M_de = rho S c VTo^2 Cm_de / (2 Iy)."""
    cm_de = d["M_de"] * 2 * d["Iy"] / (d["rho"] * d["S"] * d["c"] * d["VTo"] ** 2)
    assert cm_de == pytest.approx(d["Cm_de"], rel=1e-3)
