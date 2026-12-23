"""Deterministic decision layer. It runs before any agent and calls no LLM."""

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

CATALOG = Path(__file__).resolve().parent.parent / "config" / "playbooks.toml"
CONTROL_SHARE = 0.10
MIN_DAYS_BETWEEN_CONTACTS = 14


@dataclass(frozen=True)
class Playbook:
    id: str
    reasons: tuple[str, ...]
    min_mrr: float
    max_discount_pct: int
    channel: str
    min_days_between_uses: int
    brief: str


def load_catalog(path: Path = CATALOG) -> list[Playbook]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return [Playbook(**{**p, "reasons": tuple(p["reasons"])}) for p in data["playbook"]]


def in_control(account_id: str, share: float = CONTROL_SHARE, salt: str = "nba-v1") -> bool:
    """Stable assignment: an account stays in the same group every week."""
    digest = hashlib.sha256(f"{salt}:{account_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < share


def weekly_queue(accounts: pd.DataFrame, capacity: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (queue, control).

    Both groups come from the same ranked list. `control` holds the accounts
    that would have been contacted and are left alone, which is what makes the
    comparison fair.
    """
    eligible = accounts[
        ~accounts["open_critical_ticket"]
        & (accounts["days_since_contact"] >= MIN_DAYS_BETWEEN_CONTACTS)
    ].copy()
    eligible["expected_loss"] = eligible["churn_risk"] * eligible["value_if_retained"]
    eligible = eligible.sort_values(["expected_loss", "account_id"], ascending=[False, True])

    held_out = eligible["account_id"].map(in_control).astype(bool)
    position = (~held_out).cumsum()
    queue = eligible[~held_out & (position <= capacity)]
    control = eligible[held_out & (position < capacity)]
    return queue, control


def eligible_playbooks(
    catalog: list[Playbook], reason: str, mrr: float, days_since_use: dict[str, int] | None = None
) -> list[Playbook]:
    """Closed list the selector must choose from."""
    used = days_since_use or {}
    return [
        p for p in catalog
        if reason in p.reasons
        and mrr >= p.min_mrr
        and used.get(p.id, 10**6) >= p.min_days_between_uses
    ]
