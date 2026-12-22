#!/usr/bin/env python3
# Description: Checks the decisions.jsonl written by the unified scheduler (run_stress.py
# --decision-log): did the load it saw move as models were placed?

"""For every run folder (or decisions.jsonl) given, reads what the unified scheduler saw at each
placement and prints:

  * how many decisions, per role and per device chosen;
  * per device: how many distinct load values it showed, and where the value came from
    ("placed": the models alive, "exporter": a live reading, "none": no load);
  * the check on the static load: within a burst of placements (decisions less than --burst
    seconds apart), the load seen on the device chosen by the previous decision must be at least
    what that decision expected after placing its model (u_after). If it is lower, the model just
    placed was not counted yet by the next decision: the load is stale. The share of such
    decisions is the figure to watch (0% is what a correct count gives);
  * the check for the live load: it is never below what the models placed on the device in the
    last --recent seconds (30, the live window) are known to add, which is fps * s each, that
    is u_after - u_seen of the decisions that chose it. This is what the live scheduler
    promises (the young models are counted from the profile); "short" counts the decisions that saw
    less.

Usage: python scripts/check_decisions.py RUN_DIR... [--burst 10] [--recent 30]
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load(path):
    path = Path(path)
    if path.is_dir():
        path = path / "decisions.jsonl"
    if not path.exists():
        return None
    records = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]
    return sorted(records, key=lambda r: r["t"])


def recent_check(records, window):
    """(decisions short, decisions compared): a decision is short if the load it saw on a device
    is less than what the models chosen on that device in the previous `window` seconds add."""
    short, compared = 0, 0
    chosen = []  # (time, key, what the model adds)
    for record in records:
        chosen = [c for c in chosen if record["t"] - c[0] <= window]
        for cand in record["candidates"]:
            owed = sum(add for _, key, add in chosen if key == cand["key"])
            if owed > 0:
                compared += 1
                short += cand["u_seen"] + 1e-6 < owed
        pick = next(c for c in record["candidates"] if c["key"] == record["chosen"])
        chosen.append((record["t"], record["chosen"], pick["u_after"] - pick["u_seen"]))
    return short, compared


def check(records, burst):
    """Return a dict of the figures described in the module docstring."""
    out = {"decisions": len(records), "state": records[0]["state"] if records else None}
    out["by_role"] = Counter(r["role"] for r in records)
    out["chosen"] = Counter(r["chosen"] for r in records)
    values, sources = defaultdict(set), defaultdict(Counter)
    for record in records:
        for cand in record["candidates"]:
            values[cand["key"]].add(cand["u_seen"])
            sources[cand["key"]][cand["source"]] += 1
    out["distinct_u"] = {key: len(vals) for key, vals in sorted(values.items())}
    out["sources"] = {key: dict(src) for key, src in sorted(sources.items())}
    # The load seen by a decision against what the previous one expected after its placement
    stale, compared, deficits = 0, 0, []
    expected = {}  # key -> (time, u_after) of the last decision that chose it
    for record in records:
        seen = {c["key"]: c for c in record["candidates"]}
        for key, (when, after) in list(expected.items()):
            if record["t"] - when > burst:
                del expected[key]
                continue
            if key in seen:
                compared += 1
                if seen[key]["u_seen"] + 1e-6 < after:
                    stale += 1
                    deficits.append(after - seen[key]["u_seen"])
        chosen = seen[record["chosen"]]
        expected[record["chosen"]] = (record["t"], chosen["u_after"])
    out["compared"], out["stale"] = compared, stale
    out["mean_deficit"] = sum(deficits) / len(deficits) if deficits else 0.0
    return out


def report(name, records, burst, recent=30.0):
    if not records:
        print(f"{name}: no decisions")
        return
    r = check(records, burst)
    print(f"== {name}  state={r['state']}  decisions={r['decisions']} {dict(r['by_role'])}")
    print("  chosen:", dict(sorted(r["chosen"].items())))
    print("  distinct load values seen per device:", r["distinct_u"])
    print("  source of the load seen:", r["sources"])
    share = 100.0 * r["stale"] / r["compared"] if r["compared"] else 0.0
    print(
        f"  stale: {r['stale']}/{r['compared']} ({share:.0f}%) of the comparisons within "
        f"{burst:g} s saw less load than the previous decision had added "
        f"(mean shortfall {r['mean_deficit']:.3f})"
    )
    # Chosen, and seen again afterwards, with the load still the same: not updated. A device
    # chosen only by the last decisions has not been seen after its choice and is not reported.
    short, compared = recent_check(records, recent)
    share_short = 100.0 * short / compared if compared else 0.0
    print(
        f"  short of the recent models: {short}/{compared} ({share_short:.0f}%) of the devices "
        f"saw less load than the models chosen on them in the last {recent:g} s add"
    )
    frozen = []
    for key in r["chosen"]:
        first = next(i for i, rec in enumerate(records) if rec["chosen"] == key)
        later = {
            c["u_seen"]
            for rec in records[first + 1 :]
            for c in rec["candidates"]
            if c["key"] == key
        }
        before = next(c["u_seen"] for c in records[first]["candidates"] if c["key"] == key)
        if later and later == {before}:
            frozen.append(key)
    if frozen:
        print("  WARNING: chosen but the load never moved:", ", ".join(frozen))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", help="run folders or decisions.jsonl files")
    parser.add_argument("--burst", type=float, default=10.0, help="seconds that make a burst")
    parser.add_argument("--recent", type=float, default=30.0, help="the live window, seconds")
    args = parser.parse_args(argv)
    for path in args.paths:
        report(Path(path).name, load(path), args.burst, args.recent)
    return 0


if __name__ == "__main__":
    sys.exit(main())
