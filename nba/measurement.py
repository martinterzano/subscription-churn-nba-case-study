"""Treated versus control comparison for one playbook or segment."""

from dataclasses import dataclass
from math import sqrt


@dataclass
class Comparison:
    treated_rate: float
    control_rate: float
    difference: float
    low: float
    high: float

    @property
    def conclusive(self) -> bool:
        return self.low > 0 or self.high < 0


def compare_churn(treated_churned: int, treated_n: int, control_churned: int, control_n: int) -> Comparison:
    """Difference in churn rate (treated minus control) with a 95% interval.

    Newcombe's method on Wilson intervals, which holds up with small groups
    and rates close to zero.
    """
    if min(treated_n, control_n) == 0:
        raise ValueError("both groups need accounts")

    def wilson(x: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
        p = x / n
        center = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return p, center - half, center + half

    pt, lt, ut = wilson(treated_churned, treated_n)
    pc, lc, uc = wilson(control_churned, control_n)
    diff = pt - pc
    low = diff - sqrt((pt - lt) ** 2 + (uc - pc) ** 2)
    high = diff + sqrt((ut - pt) ** 2 + (pc - lc) ** 2)
    return Comparison(pt, pc, diff, low, high)
