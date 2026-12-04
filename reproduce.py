"""Reproduce release decisions from archived paired grades on CPU."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from gate import Gate, UNKNOWN

DATA = Path(__file__).resolve().parent / "data"


def load(name):
    with gzip.open(DATA / name, "rt", encoding="utf-8") as file:
        return json.load(file)


def inputs(panel, order):
    items = [panel["items"][i] for i in order]
    gate = Gate(panel["suite"], [r[1] for r in items])
    scores = np.array([r[2:] for r in items], dtype=np.int32).T
    return gate, scores


def example(panels):
    panel = panels["GPT5.2 native to prompt"]
    gate, (old, new) = inputs(panel, range(len(panel["items"])))
    retained = int((old * new)[gate.crit].sum())
    old_critical = int(old[gate.crit].sum())
    return {
        "incumbent": panel["old"], "candidate": panel["new"],
        "overall_passes": [int(old.sum()), int(new.sum())],
        "critical_passes": [old_critical, int(new[gate.crit].sum())],
        "critical_old_passes_lost": old_critical - retained,
        "critical_retention": retained / old_critical,
        "release": "ACCEPT" if gate.census(old, new) else "REJECT",
    }


def audit(panels, traces):
    totals, costs = Counter(), Counter()
    seen = set()
    for trace in traces:
        panel = panels[trace["change"]]
        n = len(panel["items"])
        if sorted(trace["order"]) != list(range(n)):
            raise ValueError("Invalid item permutation")
        gate, truth = inputs(panel, trace["order"])
        census = gate.census(*truth)
        width = trace["batch"]
        for policy, events, charged, new_scores, recorded in trace["runs"]:
            key = (trace["change"], trace["scenario"], policy)
            if key in seen:
                raise ValueError(f"Duplicate trace: {key}")
            seen.add(key)
            observed = np.full(truth.shape, UNKNOWN, dtype=np.int32)
            cache = trace["cache"]
            observed[0, cache] = truth[0, cache]
            counts = gate.score_counts(*observed)
            slots = learned = 0
            for event in events:
                if gate.decide_counts(counts)[0] != -1:
                    raise ValueError(f"Continued after a conclusive decision: {key}")
                block, arm = divmod(event, 2)
                span = slice(block * width, (block + 1) * width)
                fresh = gate.observe(counts, observed, arm, span, truth[arm, span])
                if not fresh:
                    raise ValueError(f"Empty or fully cached batch: {key}")
                learned += fresh
                slots += truth[arm, span].size
            if (slots, learned) != (charged, new_scores):
                raise ValueError(f"Cost mismatch: {key}")
            if gate.decide_counts(counts)[0] != census or recorded != census:
                raise ValueError(f"Decision mismatch: {key}")
            totals["replays"] += 1
            totals["early"] += int(np.any(observed == UNKNOWN))
            totals["batch_commits"] += len(events)
            if panel["resource_panel"] and trace["scenario"] == "base":
                costs[policy] += slots
    return dict(totals, releases=len(panels), resource32_slots=dict(costs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["example","audit"])
    args = parser.parse_args()
    panels = {p["change"]: p for p in load("paired_scores.json.gz")}
    result = example(panels) if args.command == "example" else audit(panels, load("policy_traces.json.gz"))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
