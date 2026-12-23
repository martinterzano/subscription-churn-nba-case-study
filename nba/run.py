"""End-to-end weekly run on synthetic data.

python -m nba.run                          offline agents, no key needed
python -m nba.run --agents claude --capacity 5
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from . import decision, features, model, synthetic
from .agents import ClaudeAgents, OfflineAgents
from .orchestrator import propose


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agents", choices=("offline", "claude"), default="offline")
    parser.add_argument("--capacity", type=int, default=25)
    parser.add_argument("--accounts", type=int, default=3000)
    parser.add_argument("--out", type=Path, default=Path("out/proposals.jsonl"))
    args = parser.parse_args()

    table = features.build(synthetic.generate(args.accounts))
    train, test = model.temporal_split(table)
    result = model.evaluate(model.train(train), test)
    print("Out-of-time test on synthetic data")
    print(f"  rows {result.n_test}, base rate {result.base_rate:.3f}, mean predicted {result.mean_predicted:.3f}")
    print(f"  average precision {result.average_precision:.3f} (usage-drop rule {result.baseline_average_precision:.3f})")
    print(f"  lift in the top decile {result.lift_top_decile:.1f}x")

    # Scoring uses every resolved label, then ranks the current month.
    final = model.train(table[table["label_known"]])
    current = table[table["month"] == table["month"].max()].copy()
    current["churn_risk"] = final.predict_proba(current[features.FEATURES])[:, 1]
    queue, control = decision.weekly_queue(current, args.capacity)
    print(f"Queue: {len(queue)} accounts, {len(control)} held out as control")

    agents = ClaudeAgents() if args.agents == "claude" else OfflineAgents()
    catalog = decision.load_catalog()
    proposals = [propose(row, catalog, agents) for row in queue.to_dict("records")]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for p in proposals:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")
    print("States:", dict(Counter(p.state for p in proposals)))
    print("Playbooks:", dict(Counter(p.playbook_id for p in proposals)))
    if isinstance(agents, ClaudeAgents):
        tokens = {m: [sum(u[k] for u in agents.usage if u["model"] == m) for k in ("input_tokens", "output_tokens")]
                  for m in {u["model"] for u in agents.usage}}
        print("Tokens [input, output]:", tokens)
    print(f"Written to {args.out}. Nothing is sent: each proposal waits for a person.")


if __name__ == "__main__":
    main()
