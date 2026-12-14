import numpy as np


def memberships(distance):
    d = max(0., float(distance))
    return np.array([np.clip(1.5-d, 0, 1), max(0, 1-abs(d-1.5)), np.clip(d-1.5, 0, 1)])


def sugeno(distance):
    weights = memberships(distance)
    return float(np.sum(weights * [0.2, 0.6, 1.0]) / weights.sum())


def mamdani(distance):
    weights = memberships(distance)
    x = np.linspace(0, 1, 1001)
    sets = np.maximum(0, 1-np.abs(x[None,:]-np.array([.2,.6,1.])[:,None])/.4)
    aggregated = np.max(np.minimum(weights[:,None], sets), axis=0)
    return float(np.sum(x * aggregated) / aggregated.sum()), x, aggregated


def safe_speed(distance, method='Sugeno'):
    if distance <= .5:
        return 0.
    return sugeno(distance) if method == 'Sugeno' else mamdani(distance)[0]
