"""Synthetic account-month panel. Every number here is invented.

Each account has a hidden churn reason that moves both its features and its
support messages, so the model and the agents have something real to find.
"""

import numpy as np
import pandas as pd

REASONS = ("healthy", "low_adoption", "support", "price")

MESSAGES = {
    "healthy": ["Thanks, the last update works well for us."],
    "low_adoption": [
        "Only two people on the team log in, we have not found time to set up the rest.",
        "We are still using spreadsheets for most of this.",
    ],
    "support": [
        "This is the third ticket about the same export error.",
        "We have been waiting for an answer since last week.",
    ],
    "price": [
        "The renewal price is higher than we budgeted.",
        "We are comparing the cost with another vendor.",
    ],
}


def generate(n_accounts: int = 3000, n_months: int = 24, seed: int = 7) -> pd.DataFrame:
    """One row per active account and month. `churned` marks the last month."""
    rng = np.random.default_rng(seed)
    reason = rng.choice(len(REASONS), size=n_accounts, p=[0.64, 0.14, 0.11, 0.11])
    onset = rng.integers(1, n_months + 6, size=n_accounts)
    mrr = np.round(rng.lognormal(5.6, 0.7, n_accounts), 2)
    seats = np.maximum(1, (mrr / 35 * rng.uniform(0.6, 1.4, n_accounts)).astype(int))
    tenure = rng.integers(1, 48, n_accounts)
    base_usage = rng.gamma(9, 1.3, n_accounts)
    contacted = rng.integers(0, 120, n_accounts)
    active = np.ones(n_accounts, dtype=bool)

    frames = []
    for month in range(n_months):
        progress = np.clip((month - onset + 1) / 4, 0, 1) * (reason > 0)
        low, support, price = (progress * (reason == k) for k in (1, 2, 3))

        usage = base_usage * (1 - 0.6 * low - 0.2 * support - 0.15 * price)
        usage = np.maximum(0, usage * rng.normal(1, 0.15, n_accounts))
        tickets = rng.poisson(0.5 + 3.0 * support)
        delay = np.maximum(0, rng.normal(2 + 12 * price, 4, n_accounts))
        critical = rng.random(n_accounts) < 0.01 + 0.08 * support
        mrr = mrr * rng.normal(1.004, 0.01, n_accounts)
        contacted = np.where(rng.random(n_accounts) < 0.2, 0, contacted + 30)

        logit = -4.9 + 2.4 * progress - 0.012 * np.minimum(tenure + month, 60)
        churned = active & (rng.random(n_accounts) < 1 / (1 + np.exp(-logit)))

        speaks = np.where(progress > 0.3, reason, 0)
        text = [MESSAGES[REASONS[k]][i % len(MESSAGES[REASONS[k]])] for i, k in enumerate(speaks)]
        frame = pd.DataFrame({
            "account_id": [f"A{i:05d}" for i in range(n_accounts)],
            "month": month,
            "tenure_months": tenure + month,
            "mrr": mrr,
            "seats": seats,
            "logins_per_seat": usage,
            "tickets_30d": tickets,
            "payment_delay_days": delay,
            "open_critical_ticket": critical,
            "days_since_contact": contacted,
            "last_message": text,
            "churned": churned,
        })
        frames.append(frame[active])
        active = active & ~churned

    return pd.concat(frames, ignore_index=True)
