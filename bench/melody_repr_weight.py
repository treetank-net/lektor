import numpy as np


def weight(db, t, near=0.15, fade=14.0):
    """0-1: loudness against the loudest moment within +-0.15 s."""
    top = np.array([db[np.abs(t - x) <= near].max() for x in t])
    return np.clip(1 + (db - top) / fade, 0, 1)
