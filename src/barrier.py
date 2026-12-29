"""Physical path: 1-D heat flow from a burning rack, through a barrier, into the next rack."""
import numpy as np

FIRE_C, AMBIENT, HOURS = 800.0, 30.0, 1.0
NEXT_RACK = 60000.0      # J/m2K, heat capacity of the exposed face of the next rack (assumed)


def neighbour_temp(thickness_mm, minutes=60, k=0.20, rho=130.0, cp=1100.0, nodes=21):
    """Temperature of the next rack's face. thickness 0 = bare air gap, radiation only."""
    h_air, face, trace = 10.0, AMBIENT, []
    if thickness_mm == 0:
        dt = 1.0
        for _ in range(int(minutes * 60)):
            q = 0.5 * 5.67e-8 * ((FIRE_C + 273) ** 4 - (face + 273) ** 4) - h_air * (face - AMBIENT)
            face += q * dt / NEXT_RACK; trace.append(face)
        return face, trace
    dx = thickness_mm / 1000 / (nodes - 1); a = k / (rho * cp); dt = min(0.4 * dx * dx / a, 1.0)
    x = np.full(nodes, AMBIENT); x[0] = FIRE_C
    for _ in range(int(minutes * 60 / dt)):
        q = k * (x[-2] - x[-1]) / dx
        x[1:-1] += a * dt / dx ** 2 * (x[2:] - 2 * x[1:-1] + x[:-2])
        x[-1] += (q - h_air * (x[-1] - AMBIENT)) * dt / NEXT_RACK
        trace.append(x[-1])
    return float(x[-1]), trace
