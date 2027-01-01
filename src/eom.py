"""Rigid body equations of motion for the Navion.

Flat, nonrotating Earth, constant mass, body axes equal to Teper's
body fixed stability axes, so Ixz = 0 (assumptions log 3.3).
Attitude as Euler angles, 3 2 1 order (assumptions log 3.11).
English units: ft, slug, lb, s, rad.
"""

import numpy as np

from src.data import G

# Order of the 12 numbers in the state vector.
STATE_NAMES = ["u", "v", "w", "p", "q", "r",
               "phi", "theta", "psi", "x_N", "y_E", "h"]


def equations_of_motion(state, forces, moments, params):
    """Return how fast each of the 12 state numbers is changing.

    state    12 numbers: u, v, w (ft/s); p, q, r (rad/s);
             phi, theta, psi (rad); x_N, y_E, h (ft)
    forces   X, Y, Z in body axes (lb), aerodynamics plus thrust,
             not including gravity (gravity is added here)
    moments  L, M, N in body axes (ft lb)
    params   dict from load_navion(); uses m, Ix, Iy, Iz
    """
    u, v, w, p, q, r, phi, theta, psi, x_N, y_E, h = state
    X, Y, Z = forces
    L, M, N = moments
    m, Ix, Iy, Iz = params["m"], params["Ix"], params["Iy"], params["Iz"]

    # 1. Forces -> change in velocity (include gravity, G)

    u_dot = r*v - q*w + X/m - G*np.sin(theta)
    v_dot = p*w - r*u + Y/m + G*np.cos(theta)*np.sin(phi)
    w_dot = q*u - p*v + Z/m + G*np.cos(theta)*np.cos(phi)

    # 2. Moments -> change in rotation rates (Ixz = 0)

    p_dot = (L + (Iy - Iz)*q*r)/Ix
    q_dot = (M + (Iz - Ix)*p*r)/Iy
    r_dot = (N + (Ix - Iy)*p*q)/Iz

    # 3. Rotation rates -> change in attitude (Euler angles)

    phi_dot = p + (q*np.sin(phi) + r*np.cos(phi))*np.tan(theta)
    theta_dot = q*np.cos(phi) - r*np.sin(phi)
    psi_dot = (q*np.sin(phi) + r*np.cos(phi)) / np.cos(theta)

    # 4. Velocity -> change in position (body axes to north, east, down;
    #    altitude rate is minus the down rate)
    # TODO: x_N_dot, y_E_dot, h_dot

    x_N_dot = (u*np.cos(theta)*np.cos(psi) + 
               v*(np.sin(phi)*np.sin(theta)*np.cos(psi) - np.cos(phi)*np.sin(psi)) + 
               w*(np.cos(phi)*np.sin(theta)*np.cos(psi) + np.sin(phi)*np.sin(psi)))
    y_E_dot = (u*np.cos(theta)*np.sin(psi) + 
                   v*(np.sin(phi)*np.sin(theta)*np.sin(psi) + np.cos(phi)*np.cos(psi)) + 
                   w*(np.cos(phi)*np.sin(theta)*np.sin(psi) - np.sin(phi)*np.cos(psi)))
    z_D_dot = -u*np.sin(theta) + v*np.sin(phi)*np.cos(theta) + w*np.cos(phi)*np.cos(theta)
    h_dot = -z_D_dot
    
    return np.array([u_dot, v_dot, w_dot,
                     p_dot, q_dot, r_dot,
                     phi_dot, theta_dot, psi_dot,
                     x_N_dot, y_E_dot, h_dot])
