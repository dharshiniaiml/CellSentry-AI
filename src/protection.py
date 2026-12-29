"""Fast path: a 1,500 V rack short circuit cleared by a solid-state breaker or a contactor."""
VOLT, R_LOOP, L_LOOP = 1500.0, 0.12, 15e-6
RATED, TRIP, CLAMP = 280.0, 840.0, 2400.0     # trip at 3x rated current
SENSE_DELAY = 5e-6                             # comparator + gate driver
CONTACTOR_OPEN = 20e-3


def clear_fault(solid_state=True, dt=1e-7):
    """Returns time to reach zero current (s), peak current (A) and the waveform."""
    i, t, trip_at, peak, wave = RATED, 0.0, None, RATED, []
    while t < 0.1:
        if trip_at is None and i >= TRIP:
            trip_at = t
        off = trip_at is not None and t >= trip_at + (SENSE_DELAY if solid_state else CONTACTOR_OPEN)
        back = CLAMP if off else 0.0           # surge arrester / arc voltage opposing the current
        i += (VOLT - back - i * R_LOOP) / L_LOOP * dt
        t += dt; peak = max(peak, i); wave.append((t, max(i, 0)))
        if off and i <= 0:
            return t, peak, wave
    return t, peak, wave
