"""Features and labels, one row per account and month.

Features only look back. The churn label looks `HORIZON` months ahead.
"""

import pandas as pd

HORIZON = 3
VALUE_MONTHS = 12
GROSS_MARGIN = 0.75

FEATURES = [
    "tenure_months", "mrr", "seats", "logins_per_seat", "logins_change_3m",
    "tickets_30d", "tickets_3m", "payment_delay_days", "payment_delay_3m",
]


def build(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.sort_values(["account_id", "month"]).reset_index(drop=True)
    by = df.groupby("account_id", sort=False)

    past_usage = by["logins_per_seat"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    df["logins_change_3m"] = (df["logins_per_seat"] / past_usage.clip(lower=0.1) - 1).fillna(0.0)
    df["tickets_3m"] = by["tickets_30d"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["payment_delay_3m"] = by["payment_delay_days"].transform(lambda s: s.rolling(3, min_periods=1).mean())

    # A row whose own month is the churn month is already lost: never scored.
    last_month = by["month"].transform("max")
    ever_churns = by["churned"].transform("any")
    months_left = last_month - df["month"]
    df["label"] = (ever_churns & (months_left >= 1) & (months_left <= HORIZON)).astype(int)
    df = df[~df["churned"]].copy()

    # The label is only known when the full horizon has been observed.
    df["label_known"] = df["month"] + HORIZON <= panel["month"].max()

    # Margin over the next year IF the account stays. The churn risk is not in
    # this number, so risk * value counts the loss once.
    df["value_if_retained"] = df["mrr"] * GROSS_MARGIN * VALUE_MONTHS
    return df
