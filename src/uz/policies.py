"""Order rules a store can run from a sales sheet, each swept by one scalar."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

MULT = np.round(np.arange(0.5, 3.001, 0.05), 2)
SAFETY = np.round(np.arange(-1.0, 5.001, 0.1), 2)

Rule = Callable[[dict[str, np.ndarray], float], np.ndarray]


def _rules(prefix: str, tag: str) -> dict[str, tuple[np.ndarray, Rule]]:
    lag7, mean7, dow4, std14, promo = (
        prefix + c for c in ("lag7", "mean7", "dow4", "std14", "promo_base")
    )
    return {
        # same weekday last week, scaled
        f"last_week{tag}": (MULT, lambda f, k: k * f[lag7]),
        # trailing 7-day average, scaled
        f"ma7{tag}": (MULT, lambda f, k: k * f[mean7]),
        # average of the last four same weekdays, scaled
        f"dow4{tag}": (MULT, lambda f, k: k * f[dow4]),
        # textbook safety stock: trailing mean plus z trailing standard deviations
        f"ma7_safety{tag}": (SAFETY, lambda f, z: f[mean7] + z * f[std14]),
        # promotion-aware: what sold on recent days like tomorrow (discounted or regular)
        f"promo{tag}": (MULT, lambda f, k: k * f[promo]),
        f"promo_safety{tag}": (SAFETY, lambda f, z: f[promo] + z * f[std14]),
    }


RECORDED = _rules("r_", "")  # on recorded sales: what a store can do today
RECOVERED = _rules("", "_recovered")  # same rules fed with recovered demand
BASELINES = {**RECORDED, **RECOVERED}
PRACTICE = ("last_week", "ma7", "dow4", "promo")
