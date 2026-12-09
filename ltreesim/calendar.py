"""Calendar of the growth model: the monotone map between the phenological time ``t`` and calendar days.

A season has four key stages at the integers of ``t`` (``tree.STAGES``). ``Calendar`` places them on calendar days
with a monotone cubic (Fritsch-Carlson) through the knots ``(t_k, day_k)`` and inverts it by bisection. It gives
the day a tree file stands for (``Tree.day``) and the days after bloom that size the fruit.

The default days of one season (``DEFAULT_SEASON_DAYS``) count from late dormancy (about March 25 in Geneva, NY).
Season n adds 365 (n - 1). The bud-break and bloom days can instead come from a daily temperature series as degree
days (``Calendar.from_degree_days``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .tree import STEPS_PER_SEASON

#: Days of the key stages of one season, from late dormancy in Geneva, NY. The fifth is the next season's dormant.
DEFAULT_SEASON_DAYS = (0.0, 21.0, 46.0, 180.0, 365.0)
#: Degree days (base 43 F, from January 1) at bud break (green tip) and bloom, from Cornell's McIntosh tables for Geneva, NY.
DEFAULT_DEGREE_DAYS = {"bud_break": 101.0, "bloom": 439.0}
DEGREE_DAY_BASE_F = 43.0
DAYS_PER_YEAR = 365.0


def pchip(x, y):
    """Fritsch-Carlson monotone cubic through ``(x, y)``, with ``x`` increasing and ``y`` non-decreasing. Returns f(xq)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    h = np.diff(x)
    delta = np.diff(y) / h
    n = len(x)
    d = np.zeros(n)
    if n == 2:
        d[:] = delta[0]
    else:
        for i in range(1, n - 1):
            if delta[i - 1] * delta[i] <= 0:
                d[i] = 0.0
            else:
                w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
                d[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])
        d[0] = _end_slope(h[0], h[1], delta[0], delta[1])
        d[-1] = _end_slope(h[-1], h[-2], delta[-1], delta[-2])

    def f(xq):
        xq = np.asarray(xq, float)
        k = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, n - 2)
        t = (xq - x[k]) / h[k]
        h00 = (1 + 2 * t) * (1 - t) ** 2
        h10 = t * (1 - t) ** 2
        h01 = t * t * (3 - 2 * t)
        h11 = t * t * (t - 1)
        return h00 * y[k] + h10 * h[k] * d[k] + h01 * y[k + 1] + h11 * h[k] * d[k + 1]
    return f


def _end_slope(h0, h1, d0, d1):
    s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if np.sign(s) != np.sign(d0):
        return 0.0
    if np.sign(d0) != np.sign(d1) and abs(s) > abs(3 * d0):
        return 3 * d0
    return s


@dataclass
class Calendar:
    """``day(t)`` and ``t(day)`` over ``seasons`` seasons. ``season_days`` are the knots of one season."""

    seasons: int = 3
    season_days: tuple = DEFAULT_SEASON_DAYS
    #: Per-season knot overrides, e.g. from degree days: {season (1-based): (d0, d1, d2, d3, d4)}.
    overrides: dict = field(default_factory=dict)

    def knots(self) -> tuple:
        ts, days = [], []
        for n in range(1, self.seasons + 1):
            sd = self.overrides.get(n, self.season_days)
            base = DAYS_PER_YEAR * (n - 1)
            for i in range(STEPS_PER_SEASON):
                ts.append(STEPS_PER_SEASON * (n - 1) + i)
                days.append(base + float(sd[i]))
        ts.append(STEPS_PER_SEASON * self.seasons)
        days.append(DAYS_PER_YEAR * (self.seasons - 1) + float(self.overrides.get(self.seasons, self.season_days)[4]))
        return np.array(ts, float), np.array(days, float)

    def day(self, t) -> float:
        ts, days = self.knots()
        return float(pchip(ts, days)(float(t)))

    def t(self, day: float, tol: float = 1e-6) -> float:
        """The inverse by bisection (the curve is monotone)."""
        ts, days = self.knots()
        lo, hi = float(ts[0]), float(ts[-1])
        if day <= days[0]:
            return lo
        if day >= days[-1]:
            return hi
        f = pchip(ts, days)
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if f(mid) < day:
                lo = mid
            else:
                hi = mid
            if hi - lo < tol:
                break
        return 0.5 * (lo + hi)

    @classmethod
    def from_degree_days(cls, daily_max_f, daily_min_f, seasons: int = 1, thresholds: dict | None = None,
                         dormant_day: float = DEFAULT_SEASON_DAYS[0], harvest_day: float = DEFAULT_SEASON_DAYS[3],
                         day_of_year_offset: int = 83) -> "Calendar":
        """A calendar whose bud-break and bloom days come from a daily temperature series of one year.

        ``daily_max_f``/``daily_min_f`` are the days of the year from January 1 in Fahrenheit. Degree days accumulate
        as ``max((max + min) / 2 - 43, 0)``. A stage's day is the first day the sum reaches its threshold, counted
        from the season origin (``day_of_year_offset``, March 25 = day 83 by default). Harvest has no threshold and
        keeps ``harvest_day``.
        """
        thresholds = dict(DEFAULT_DEGREE_DAYS, **(thresholds or {}))
        tmax, tmin = np.asarray(daily_max_f, float), np.asarray(daily_min_f, float)
        dd = np.cumsum(np.maximum(0.5 * (tmax + tmin) - DEGREE_DAY_BASE_F, 0.0))
        days = list(DEFAULT_SEASON_DAYS)
        days[0] = float(dormant_day)
        for name, idx in (("bud_break", 1), ("bloom", 2)):
            hit = np.where(dd >= thresholds[name])[0]
            if len(hit):
                days[idx] = float(hit[0] - day_of_year_offset)
        days[3] = float(harvest_day)
        days = _monotone(days)
        return cls(seasons=seasons, overrides={n: tuple(days) for n in range(1, seasons + 1)})


def _monotone(days: list) -> list:
    out = list(days)
    for i in range(1, len(out)):
        if out[i] <= out[i - 1]:
            out[i] = out[i - 1] + 1.0
    return out
