# Description: Summarise a multi-repetition stress series (run_unified_stress.sh): per scheduler
# configuration, the fraction of repetitions that sustain each number of streams, capacity per
# repetition, p95 latency, energy per frame and device placements, plus the planned comparisons.

"""Summarise the st10 series (several configurations x several repetitions).

  python scripts/analyze_unified.py ~/wadas_results --prefix st10
  python scripts/analyze_unified.py risultati_cluster --prefix st10 --out st10_charts

Run directories are named <prefix>_<config>_<rep>. For every configuration the script prints:
  - capacity of each repetition (largest N sustained before the first failure) and its median;
  - for each N, the fraction of repetitions that sustained it (capacity is noisy, so this is the
    number to compare, not a single capacity);
  - median p95 latency and joules above idle per frame at each N;
  - the devices chosen for detection / classification at the largest N reached by every rep.
Then the planned comparisons (energy triad, time triad, live vs static, critical).
"""

import argparse
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from analyze_stress import capacity, placements, read_run

# (title, configurations compared)
GROUPS = [
    ("Energy: original vs same profile vs unified (monitoring)", ["monorig", "monsteady", "unimon"]),
    ("Time: original vs same profile vs unified (actuator)", ["actpend", "actsteady", "uniact"]),
    ("Critical: same profiles vs unified", ["critsteady", "unicrit"]),
    ("Live vs static (monitoring)", ["unimon", "unimonlive"]),
    ("Live vs static (actuator)", ["uniact", "uniactlive"]),
    ("Live vs static (critical)", ["unicrit", "unicritlive"]),
]


def load_series(root, prefix):
    """{config: [run, ...]} sorted by repetition, from directories <prefix>_<config>_<rep>."""
    series = defaultdict(list)
    for d in sorted(Path(root).glob(f"{prefix}_*_*")):
        if not (d / "meta.json").exists() or not (d / "steps.csv").exists():
            continue
        config, _, rep = d.name[len(prefix) + 1 :].rpartition("_")
        if not config or not rep.isdigit():
            continue
        run = read_run(d)
        run["rep"] = int(rep)
        series[config].append(run)
    for runs in series.values():
        runs.sort(key=lambda r: r["rep"])
    return series


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def by_n(runs):
    """{n_streams: [step, ...]} over all repetitions."""
    table = defaultdict(list)
    for run in runs:
        for step in run["steps"]:
            table[step["n_streams"]].append(step)
    return dict(sorted(table.items()))


def fmt(value, spec=".2f"):
    return "-" if value is None else format(value, spec)


def config_report(config, runs):
    caps = [capacity(r["steps"]) for r in runs]
    print(f"\n## {config}  ({len(runs)} reps)  {runs[0]['label']}")
    print(f"capacity per rep: {caps}  median {fmt(median(caps), '.0f')}  "
          f"min {min(caps)}  max {max(caps)}")  # fmt: skip
    print(f"{'N':>4s} {'reps':>4s} {'sustained':>9s} {'p95 s':>7s} {'J/frame':>8s}")
    for n, steps in by_n(runs).items():
        ok = sum(s["sustainable"] for s in steps)
        print(f"{n:>4d} {len(steps):>4d} {ok:>4d}/{len(steps):<4d} "
              f"{fmt(median([s['latency_p95_s'] for s in steps])):>7s} "
              f"{fmt(median([s['j_per_frame'] for s in steps]), '.1f'):>8s}")  # fmt: skip
    common = min((max(s["n_streams"] for s in r["steps"]) for r in runs), default=0)
    if common:
        for role, name in (("det", "detection"), ("cls", "classification")):
            total = Counter()
            for run in runs:
                total += placements(run["streams"], common, role)
            if total:
                print(f"{name} at N={common}: " +
                      ", ".join(f"{k} {v}" for k, v in sorted(total.items())))  # fmt: skip


def group_report(series):
    for title, configs in GROUPS:
        present = [c for c in configs if c in series]
        if len(present) < 2:
            continue
        print(f"\n### {title}")
        ns = sorted({n for c in present for n in by_n(series[c])})
        print(f"{'config':12s} {'cap.med':>7s} " + " ".join(f"N={n:<3d}" for n in ns))
        for c in present:
            table = by_n(series[c])
            cells = []
            for n in ns:
                steps = table.get(n)
                cells.append("  -  " if not steps else
                             f"{sum(s['sustainable'] for s in steps)}/{len(steps)}".center(5))  # fmt: skip
            caps = [capacity(r["steps"]) for r in series[c]]
            print(f"{c:12s} {fmt(median(caps), '.0f'):>7s} " + " ".join(f"{x:5s}" for x in cells))
        print("J/frame (median) at the largest N sustained by all the compared configurations:")
        common = [n for n in ns if all(n in by_n(series[c]) and
                  all(s["sustainable"] for s in by_n(series[c])[n]) for c in present)]  # fmt: skip
        if common:
            n = common[-1]
            for c in present:
                steps = by_n(series[c])[n]
                print(f"  {c:12s} N={n}: {fmt(median([s['j_per_frame'] for s in steps]), '.1f')} J/frame, "
                      f"p95 {fmt(median([s['latency_p95_s'] for s in steps]))} s")  # fmt: skip
        else:
            print("  (no N sustained by every repetition of every configuration)")


def plot(series, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    for key, ylabel, name in (("latency_p95_s", "median p95 latency (s)", "latency.png"),
                              ("j_per_frame", "median J above idle per frame", "energy.png")):  # fmt: skip
        fig, ax = plt.subplots(figsize=(8, 5))
        for config, runs in series.items():
            points = [(n, median([s[key] for s in steps])) for n, steps in by_n(runs).items()]
            points = [p for p in points if p[1] is not None]
            if points:
                ax.plot(*zip(*points), marker="o", label=config)
        ax.set(xlabel="streams at 1 frame/s", ylabel=ylabel)
        ax.legend(fontsize=7, ncol=2)
        fig.savefig(out_dir / name, dpi=150, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for config, runs in series.items():
        points = [(n, sum(s["sustainable"] for s in steps) / len(steps))
                  for n, steps in by_n(runs).items()]  # fmt: skip
        ax.plot(*zip(*points), marker="o", label=config)
    ax.set(xlabel="streams at 1 frame/s", ylabel="fraction of repetitions sustained")
    ax.legend(fontsize=7, ncol=2)
    fig.savefig(out_dir / "sustained_fraction.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", help="directory containing the <prefix>_<config>_<rep> runs")
    parser.add_argument("--prefix", default="st10")
    parser.add_argument("--out", help="write charts (PNG) to this directory")
    args = parser.parse_args()

    series = load_series(args.root, args.prefix)
    if not series:
        raise SystemExit(f"no runs named {args.prefix}_<config>_<rep> in {args.root}")
    for config in sorted(series):
        config_report(config, series[config])
    group_report(series)
    if args.out:
        plot(series, Path(args.out))
        print(f"\ncharts written to {args.out}")


if __name__ == "__main__":
    main()
