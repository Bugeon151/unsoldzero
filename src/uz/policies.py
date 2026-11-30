"""Order rules a store can run from its own sales sheet, each swept by one scalar."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

MULT = np.round(np.arange(0.5, 3.001, 0.05), 2)
SAFETY = np.round(np.arange(-1.0, 5.001, 0.1), 2)

Rule = Callable[[dict[str, np.ndarray], float], np.ndarray]

BASELINES: dict[str, tuple[np.ndarray, Rule]] = {
    # same weekday last week, scaled
    "last_week": (MULT, lambda f, k: k * f["lag7"]),
    # trailing 7-day average, scaled
    "ma7": (MULT, lambda f, k: k * f["mean7"]),
    # average of the last four same weekdays, scaled
    "dow4": (MULT, lambda f, k: k * f["dow4"]),
    # textbook safety stock: trailing mean plus z trailing standard deviations
    "ma7_safety": (SAFETY, lambda f, z: f["mean7"] + z * f["std14"]),
}
PRACTICE = ("last_week", "ma7", "dow4")  # heuristics; ma7_safety is the statistical reference
