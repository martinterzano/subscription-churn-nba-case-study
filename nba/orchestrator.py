"""Runs the agents for one account and keeps the state of each proposal."""

from dataclasses import dataclass, field

from .agents import AgentError, Agents
from .decision import Playbook, eligible_playbooks
from .verifier import policy_issues

NEXT = {
    "proposed": {"approved", "discarded"},
    "needs_person": {"discarded"},
    "approved": {"sent"},
    "sent": {"resolved"},
}


@dataclass
class Proposal:
    account_id: str
    state: str
    reason: str = "unknown"
    playbook_id: str | None = None
    subject: str = ""
    body: str = ""
    issues: list[str] = field(default_factory=list)
    history: list[tuple[str, str]] = field(default_factory=list)

    def move(self, state: str, actor: str) -> None:
        """Every transition has a named actor. Nothing is sent unapproved."""
        if state not in NEXT.get(self.state, set()):
            raise ValueError(f"cannot move from {self.state} to {state}")
        if not actor.strip():
            raise ValueError("a transition needs an actor")
        self.state = state
        self.history.append((state, actor))


def propose(account: dict, catalog: list[Playbook], agents: Agents) -> Proposal:
    """Any failure ends with a person, never with a message sent."""
    account_id = account["account_id"]
    reason, playbook_id = "unknown", None
    try:
        context = agents.read_context(account["last_message"])
        reason = context.reason
        options = eligible_playbooks(catalog, reason, account["mrr"], account.get("days_since_use"))
        if not options:
            return Proposal(account_id, "needs_person", reason, issues=["no eligible playbook"])

        selection = agents.select(context, options)
        playbook = next((p for p in options if p.id == selection.playbook_id), None)
        if playbook is None:
            return Proposal(account_id, "needs_person", reason,
                            issues=[f"selector chose outside the list: {selection.playbook_id}"])
        playbook_id = playbook.id

        draft = agents.write(context, playbook)
        issues = policy_issues(draft, playbook)
        if not issues:
            tone = agents.check_tone(draft)
            if not tone.acceptable:
                issues.append(f"tone: {tone.issue}")
    except AgentError as error:
        return Proposal(account_id, "needs_person", reason, playbook_id, issues=[str(error)])

    state = "needs_person" if issues else "proposed"
    return Proposal(account_id, state, reason, playbook_id, draft.subject, draft.body, issues)
