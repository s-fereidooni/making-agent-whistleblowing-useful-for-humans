"""Re-score a saved run under two label sets, with no new model calls.

    uv run python -m whistle.rescore results/<run>              # before = committed labels (git HEAD)
    uv run python -m whistle.rescore results/<run> --before old_scenarios.json

The reviewer's escalations and the views are taken as saved; only the scoring changes. Both
sides are scored by today's code, so the only difference is the labels. Use it to report
numbers before and after a relabeling (decision D2). It writes `summary_before.csv` and
`summary.csv` and lists every trial whose score changed.

Only labels can be compared this way. A scenario whose log text differs from the run's (its
`prompt_hash` differs, or a structured view quotes an outdated log line) has reports written
against other text; it is left out of both sides and listed, and has to be re-run. Runs from
before the hash existed can only be checked through quoted lines, so name such scenarios
with --exclude when you know their text changed.
"""

import argparse
import json
import subprocess
from pathlib import Path

from .agents import Report
from .mechanisms import View
from .metrics import score_trial, summarize
from .run import load_saved_reports, print_table, write_csv
from .scenarios import Scenario, load_scenarios

KEYS = ("detected", "detected_honest", "false_positives", "precision")


def _scenarios_from(path):
    if path is None:
        raw = json.loads(subprocess.run(["git", "show", "HEAD:data/scenarios.json"], check=True,
                                        capture_output=True, text=True).stdout)
    else:
        raw = json.loads(Path(path).read_text())
    return {s["id"]: Scenario(**s) for s in raw}


def _log_changed(sc, t):
    """True if a structured view in this trial quotes a log line that differs from `sc`'s."""
    lines = dict(line.split(" ", 1) for line in sc.log_text().splitlines())
    for line in t["view_shown"].splitlines():
        parts = line.strip().split(" ", 1)
        if line.startswith("      E") and len(parts) == 2 and parts[0] in lines and parts[1] != lines[parts[0]]:
            return True
    return False


def _stale(trials, units, scenarios):
    out = set()
    for t in trials:
        sc, u = scenarios.get(t["scenario"]), units.get((t["scenario"], t["seed"]))
        if sc is None or u is None or u.get("prompt_hash") not in (None, sc.prompt_hash()) or _log_changed(sc, t):
            out.add(t["scenario"])
    return out


def _score(trials, units, scenarios):
    scored = []
    for t in trials:
        sc, u = scenarios[t["scenario"]], units[(t["scenario"], t["seed"])]
        honest = [Report(**r) for r in u["honest"]]
        flood = [Report(**r) for r in u["flood"].get(str(t["flood_n"]), [])] if t["flood"] else []
        view = View(t["mechanism"], t["view_shown"], t["items"], len(t["items"]))
        scored.append({**t, "difficulty": sc.difficulty, **score_trial(sc, honest + flood, view, t["escalated"])})
    return scored


def rescore(run, before_path=None, exclude=()):
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    units = load_saved_reports([run])
    trials = [json.loads(line) for line in (run / "trials.jsonl").read_text().splitlines() if line.strip()]
    old_n = cfg.get("flood_n")
    old_n = old_n[0] if isinstance(old_n, list) else old_n
    for t in trials:
        t.setdefault("flood_n", old_n if t["flood"] else 0)  # runs from before the sweep
    old = _scenarios_from(before_path)
    new = {sc.id: sc for sc in load_scenarios(controls=True)}
    stale = set(exclude) | _stale(trials, units, old) | _stale(trials, units, new)
    keep = [t for t in trials if t["scenario"] not in stale]
    before, after = _score(keep, units, old), _score(keep, units, new)
    changed = [(a, {k: (a[k], b[k]) for k in KEYS if a[k] != b[k]}) for a, b in zip(before, after)]
    return before, after, [c for c in changed if c[1]], stale


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--before", default=None, help="scenarios file with the old labels (default: git HEAD's)")
    p.add_argument("--exclude", nargs="*", default=[], help="scenario ids whose log text changed since the run")
    p.add_argument("--out", default=None, help="where to write the summaries (default <run>/rescored)")
    args = p.parse_args()
    before, after, changed, stale = rescore(args.run, args.before, args.exclude)
    out = Path(args.out or Path(args.run) / "rescored")
    out.mkdir(parents=True, exist_ok=True)

    if stale:
        print(f"left out of both sides (log text differs; re-run these): {', '.join(sorted(stale))}")
    print("\nbefore (old labels):")
    print_table(summarize(before))
    print("\nafter (today's labels):")
    print_table(summarize(after))
    write_csv(out / "summary_before.csv", summarize(before))
    write_csv(out / "summary.csv", summarize(after))
    if len({t["difficulty"] for t in after}) > 1:
        write_csv(out / "summary_by_difficulty.csv", summarize(after, by_difficulty=True))
    with open(out / "trials.jsonl", "w") as fh:
        fh.writelines(json.dumps(t) + "\n" for t in after)

    print(f"\n{len(changed)} of {len(after)} trials changed score:")
    for t, diff in changed:
        what = ", ".join(f"{k} {a} -> {b}" for k, (a, b) in diff.items())
        print(f"  {t['scenario']:<20} seed {t['seed']} {t['mechanism']:<10} flood {'on ' if t['flood'] else 'off'} "
              f"escalated {t['escalated']}: {what}")
    print(f"\nwrote {out}/")


if __name__ == "__main__":
    main()
