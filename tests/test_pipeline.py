import pandas as pd
import pytest

from nba import decision, features, model, synthetic
from nba.agents import AgentError, Draft, OfflineAgents, Selection
from nba.measurement import compare_churn
from nba.orchestrator import propose
from nba.verifier import policy_issues

CATALOG = decision.load_catalog()
BY_ID = {p.id: p for p in CATALOG}


@pytest.fixture(scope="module")
def panel():
    return synthetic.generate(1500)


@pytest.fixture(scope="module")
def table(panel):
    return features.build(panel)


def test_features_do_not_change_when_the_future_is_removed(panel, table):
    cut = 12
    past = features.build(panel[panel["month"] <= cut])
    keys = ["account_id", "month"]
    a = table[table["month"] <= cut].set_index(keys)[features.FEATURES]
    b = past.set_index(keys)[features.FEATURES]
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())


def test_training_labels_resolve_before_the_test_period(table):
    train, test = model.temporal_split(table)
    assert train["month"].max() + features.HORIZON < test["month"].min()


def test_model_beats_the_usage_rule_out_of_time(table):
    train, test = model.temporal_split(table)
    result = model.evaluate(model.train(train), test)
    assert result.average_precision > result.baseline_average_precision
    assert result.lift_top_decile > 1.5


def accounts(n=400):
    return pd.DataFrame({
        "account_id": [f"T{i:04d}" for i in range(n)],
        "churn_risk": [0.5 - i / 1000 for i in range(n)],
        "value_if_retained": 1000.0,
        "open_critical_ticket": [i == 0 for i in range(n)],
        "days_since_contact": [3 if i == 1 else 60 for i in range(n)],
    })


def test_queue_respects_capacity_exclusions_and_control():
    queue, control = decision.weekly_queue(accounts(), capacity=50)
    assert len(queue) == 50
    assert not set(queue["account_id"]) & {"T0000", "T0001"}
    assert len(control) > 0
    assert not queue["account_id"].map(decision.in_control).any()
    assert control["account_id"].map(decision.in_control).all()
    assert control["expected_loss"].min() >= queue["expected_loss"].min()


def test_control_share_is_close_to_target():
    share = sum(decision.in_control(f"X{i}") for i in range(20000)) / 20000
    assert abs(share - decision.CONTROL_SHARE) < 0.01


def test_discount_playbook_needs_minimum_revenue_and_rest_period():
    small = decision.eligible_playbooks(CATALOG, "price", mrr=100)
    recent = decision.eligible_playbooks(CATALOG, "price", mrr=900, days_since_use={"annual_discount": 20})
    large = decision.eligible_playbooks(CATALOG, "price", mrr=900)
    assert "annual_discount" not in {p.id for p in small}
    assert "annual_discount" not in {p.id for p in recent}
    assert "annual_discount" in {p.id for p in large}


@pytest.mark.parametrize("body,discount", [
    ("We can offer 25% off.", 0),
    ("We can offer a better price.", 25),
    ("We guarantee it will work.", 0),
    ("Write to ana@example.com.", 0),
    ("Call +1 555 010 9999.", 0),
])
def test_verifier_blocks_policy_violations(body, discount):
    draft = Draft(subject="Your plan", body=body, discount_pct=discount)
    assert policy_issues(draft, BY_ID["annual_discount"])


def test_verifier_accepts_a_discount_inside_the_limit():
    draft = Draft(subject="Your plan", body="We can offer 10% on an annual plan.", discount_pct=10)
    assert policy_issues(draft, BY_ID["annual_discount"]) == []


ACCOUNT = {"account_id": "A1", "mrr": 500.0, "last_message": "The renewal price is higher than we budgeted."}


def test_proposal_cannot_be_sent_without_approval():
    proposal = propose(ACCOUNT, CATALOG, OfflineAgents())
    assert proposal.state == "proposed"
    with pytest.raises(ValueError):
        proposal.move("sent", "system")
    proposal.move("approved", "account owner")
    proposal.move("sent", "crm")
    assert proposal.history[0] == ("approved", "account owner")


def test_choice_outside_the_catalog_goes_to_a_person():
    class Inventive(OfflineAgents):
        def select(self, context, options):
            return Selection(playbook_id="free_year", why="generous")

    assert propose(ACCOUNT, CATALOG, Inventive()).state == "needs_person"


def test_agent_failure_goes_to_a_person():
    class Broken(OfflineAgents):
        def write(self, context, playbook):
            raise AgentError("no usable output (refusal)")

    assert propose(ACCOUNT, CATALOG, Broken()).state == "needs_person"


def test_comparison_reports_uncertainty():
    small = compare_churn(2, 40, 4, 40)
    large = compare_churn(200, 4000, 400, 4000)
    assert not small.conclusive
    assert large.conclusive and large.difference == pytest.approx(-0.05)
