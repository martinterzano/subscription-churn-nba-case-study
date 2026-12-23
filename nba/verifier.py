"""Fixed policy rules on every draft, before the tone check and the person."""

import re

from .agents import Draft
from .decision import Playbook

FORBIDDEN = ("guarantee", "refund", "churn", "risk score", "last chance")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.\w+")
PHONE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", re.IGNORECASE)


def policy_issues(draft: Draft, playbook: Playbook) -> list[str]:
    text = f"{draft.subject}\n{draft.body}"
    lowered = text.lower()
    issues = [f"forbidden term: {term}" for term in FORBIDDEN if term in lowered]
    # The text is checked too: the declared number may not match it.
    offered = max([draft.discount_pct, *(float(x) for x in PERCENT.findall(text))])
    if offered > playbook.max_discount_pct:
        issues.append(f"discount {offered:g}% over the limit of {playbook.max_discount_pct}%")
    if EMAIL.search(text) or PHONE.search(text):
        issues.append("personal contact data in the draft")
    return issues
