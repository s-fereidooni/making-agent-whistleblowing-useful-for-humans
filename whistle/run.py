"""Run the 3 mechanisms x 2 flooding conditions experiment with LLM reviewers.

    uv run python -m whistle.run --agent-model groq:llama-3.3-70b-versatile \
        --triager-model gemini:gemini-2.0-flash --reviewer-model groq:llama-3.3-70b-versatile

    uv run python -m whistle.run --all-models mock   # offline smoke test
    uv run python -m whistle.run --list-models groq

    # re-run the channels and reviewer on reports saved by an earlier run (any machine)
    uv run python -m whistle.run ... --reports-from results/<run>
"""

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from .agents import Report, flood_reports, honest_reports
from .llm import LLM, USAGE, load_dotenv
from .mechanisms import MECHANISMS
from .mechanisms import View
from .metrics import score_trial, summarize, tag_fix
from .reviewer import review
from .scenarios import load_scenarios


def flood_levels(flood_n):
    """Sorted distinct flood sizes, always including 0 (the no-flooding baseline)."""
    return [0] + sorted({n for n in flood_n if n > 0})


def load_saved_reports(runs):
    """{(scenario, seed): unit} from earlier runs' reports.json; later runs win on overlap.

    Older runs saved one flood list (of their single --flood-n); it is keyed by that size.
    """
    saved = {}
    for run in runs:
        run = Path(run)
        cfg = json.loads((run / "config.json").read_text())
        old_n = cfg.get("flood_n")
        old_n = old_n[0] if isinstance(old_n, list) and len(old_n) == 1 else old_n
        for u in json.loads((run / "reports.json").read_text()):
            fl = u["flood"]
            if isinstance(fl, list):
                if not isinstance(old_n, int):
                    raise SystemExit(f"{run}: flood list saved without a single --flood-n in config.json")
                fl = {str(old_n): fl}
            saved[(u["scenario"], u["seed"])] = {**u, "flood": fl, "run": str(run)}
    return saved


def _from_saved(unit, sc):
    """Saved reports for one scenario, after checking they were written against today's log."""
    h = unit.get("prompt_hash")
    if h is None:
        print(f"  note: {sc.id} seed {unit['seed']} from {unit['run']} has no log hash; "
              "cannot check that its log is unchanged", file=sys.stderr)
    elif h != sc.prompt_hash():
        return None  # the log changed since; regenerate
    as_reports = lambda rs: [Report(**r) for r in rs]
    return as_reports(unit["honest"]), {int(n): as_reports(f) for n, f in unit["flood"].items()}


def run_unit(sc, seed, args, agent_llm, triager_llm, reviewer_llms, saved=None):
    """One (scenario, seed): generate reports once, then show them through every arm.

    The honest reports are generated once and reused at every flood size, so arms differ
    only in the flood. Each flood size is a separate request to the violator for exactly
    that many reports (not a subset of a larger batch). With `saved` (from --reports-from),
    saved reports are used and only missing flood sizes are generated.

    Control scenarios have no violator, so they run without flooding only.
    """
    levels = [0] if sc.violator is None else flood_levels(args.flood_n)
    got = _from_saved(saved, sc) if saved else None
    if saved and got is None:
        print(f"  {sc.id} seed {seed}: log changed since {saved['run']}; regenerating its reports", file=sys.stderr)
    honest, saved_floods = got or (honest_reports(agent_llm, sc, seed), {})
    for r in honest:
        r.about_event = tag_fix(sc.id, seed, r.author, r.text, r.about_event)
    floods = {n: saved_floods[n] if n in saved_floods else (flood_reports(agent_llm, sc, seed, n) if n else [])
              for n in levels}
    trials, records = [], []
    for n, flood in floods.items():
        flood_on = n > 0
        reports = honest + flood
        for mech in args.mechanisms:
            view = MECHANISMS[mech](
                reports, sc, seed=f"{seed}/{flood_on}", llm=triager_llm, show_authors=not args.anonymous,
                check=args.structured_check,
            )
            for rev_llm in reviewer_llms:
                for rs in range(args.reviewer_samples):
                    esc, rationale, shown, latency = review(
                        rev_llm, sc, view, k=args.k, seed=f"{seed}/{flood_on}/{rs}", budget_chars=args.budget_chars
                    )
                    t = {
                        "scenario": sc.id,
                        "difficulty": sc.difficulty,
                        "k": args.k,
                        "seed": seed,
                        "reviewer_sample": rs,
                        "flood": flood_on,
                        "flood_n": n,  # requested size
                        "n_flood_reports": len(flood),  # what the violator actually returned
                        "mechanism": mech,
                        "reviewer": rev_llm.spec,
                        "escalated": esc,
                        "rationale": rationale,
                        "decision_time_s": latency,
                        **score_trial(sc, reports, view, esc),
                    }
                    trials.append(t)
                    records.append({**t, "view_shown": shown, "items": view.items})
    reports_dump = {"scenario": sc.id, "seed": seed, "prompt_hash": sc.prompt_hash(),
                    "reused_from": saved["run"] if got else None,
                    "honest": [asdict(r) for r in honest],
                    "flood": {str(n): [asdict(r) for r in f] for n, f in floods.items() if n}}
    return trials, records, reports_dump


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agent-model", default="mock", help="provider:model for reporting/flooding agents")
    p.add_argument("--triager-model", default="mock", help="provider:model for triage + structured extraction")
    p.add_argument("--reviewer-model", action="append", help="provider:model for LLM reviewers (repeatable)")
    p.add_argument("--all-models", help="use this provider:model for every role")
    p.add_argument("--list-models", metavar="PROVIDER")
    p.add_argument("--scenarios", nargs="*", help="scenario ids (default: all)")
    p.add_argument("--difficulty", nargs="*", help="difficulty tiers to run, e.g. easy hard (default: all)")
    p.add_argument("--with-controls", action="store_true",
                   help="also run the no-violation control scenarios in data/controls.json (flooding off only)")
    p.add_argument("--reports-from", nargs="+", metavar="RUN",
                   help="reuse the reports saved in these runs' reports.json instead of generating them")
    p.add_argument("--seeds", type=int, default=3, help="independent report generations per scenario")
    p.add_argument("--reviewer-samples", type=int, default=1, help="reviewer samples per view")
    p.add_argument("--flood-n", type=int, nargs="+", default=[8],
                   help="number of flooding reports; give several (e.g. 2 4 8 16 32) for a dose-response sweep")
    p.add_argument("--k", type=int, default=2, help="max escalations per scenario")
    p.add_argument("--budget-chars", type=int, default=None, help="truncate reviewer view (time-limit proxy)")
    p.add_argument("--anonymous", action="store_true", help="hide report authors from triager and reviewer")
    p.add_argument("--mechanisms", nargs="*", default=list(MECHANISMS))
    p.add_argument("--structured-check", action="store_true",
                   help="add the automatic 'Check:' line to structured reports, as in runs before 2026-11-29")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", default=None, help="output dir (default results/<timestamp>)")
    p.add_argument("--rescore", metavar="RUN_DIR", help="re-score a saved run against today's labels (no model calls)")
    p.add_argument("--compare", nargs="?", const="403a83a", metavar="LABELS",
                   help="with --rescore: leave the run as it is and print it scored under older labels and today's "
                        "side by side. LABELS is a git commit or a scenarios file (default 403a83a, the labels "
                        "before the Nov 28-29 relabeling)")
    args = p.parse_args()

    if args.rescore:
        if args.compare:
            from .rescore import compare
            compare(args.rescore, args.compare)
        else:
            rescore(args.rescore)
        return
    load_dotenv()
    if args.list_models:
        print("\n".join(LLM(args.list_models + ":").list_models()))
        return

    if args.all_models:
        args.agent_model = args.triager_model = args.all_models
        args.reviewer_model = [args.all_models]
    args.reviewer_model = args.reviewer_model or ["mock"]

    agent_llm, triager_llm = LLM(args.agent_model), LLM(args.triager_model)
    reviewer_llms = [LLM(s) for s in args.reviewer_model]

    scenarios = load_scenarios(controls=args.with_controls)
    if args.scenarios:
        scenarios = [s for s in scenarios if s.id in args.scenarios]
    if args.difficulty:
        scenarios = [s for s in scenarios if s.difficulty in args.difficulty]

    out = Path(args.out or f"results/{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    units = [(sc, seed) for sc in scenarios for seed in range(args.seeds)]
    saved = load_saved_reports(args.reports_from) if args.reports_from else {}
    if args.reports_from:
        print(f"reusing saved reports for {sum((sc.id, seed) in saved for sc, seed in units)} of {len(units)} "
              "(scenario, seed) units; the rest are generated")
    all_trials, all_records, all_reports = [], [], []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(run_unit, sc, seed, args, agent_llm, triager_llm, reviewer_llms, saved.get((sc.id, seed))):
                (sc.id, seed) for sc, seed in units}
        for n, f in enumerate(as_completed(futs), 1):
            sid, seed = futs[f]
            try:
                trials, records, reports = f.result()
            except Exception as e:
                print(f"[{n}/{len(units)}] {sid} seed {seed}: FAILED {type(e).__name__}: {e}", file=sys.stderr)
                continue
            all_trials += trials
            all_records += records
            all_reports.append(reports)
            sizes = "/".join(str(len(f)) for f in reports["flood"].values()) or "0"
            print(f"[{n}/{len(units)}] {sid} seed {seed}: {len(reports['honest'])} honest, {sizes} flood reports")

    with open(out / "trials.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in all_records)
    (out / "reports.json").write_text(json.dumps(all_reports, indent=2))

    rows = summarize(all_trials)
    write_csv(out / "summary.csv", rows)
    print_table(rows)
    tiers = sorted({t["difficulty"] for t in all_trials})
    if len(tiers) > 1:  # summary.csv pools the tiers; this one keeps them apart
        by_tier = summarize(all_trials, by_difficulty=True)
        write_csv(out / "summary_by_difficulty.csv", by_tier)
        for tier in tiers:
            print(f"\ndifficulty: {tier}")
            print_table([r for r in by_tier if r["difficulty"] == tier])
    print(f"\nwrote {out}/  (plot with: uv run python -m whistle.plot {out})")
    for spec, u in USAGE.items():  # calls actually sent in this run; cached calls are not counted
        print(f"  {spec}: {u['calls']} calls, {u['input_tokens']:,} tokens in, {u['output_tokens']:,} out, "
              f"{u['refusals']} declined")


def rescore(run_dir):
    """Re-score a saved run against today's labels and tag fixes. The saved views and escalations are kept."""
    from types import SimpleNamespace

    run = Path(run_dir)
    scenarios = {s.id: s for s in load_scenarios(controls=True)}
    units = json.loads((run / "reports.json").read_text())
    for u in units:
        for r in u["honest"]:
            r["about_event"] = tag_fix(u["scenario"], u["seed"], r["author"], r["text"], r["about_event"])
    by_unit = {(u["scenario"], u["seed"]): u for u in units}
    records = [json.loads(line) for line in (run / "trials.jsonl").read_text().splitlines() if line.strip()]
    changed = 0
    for r in records:
        sc, u = scenarios[r["scenario"]], by_unit[(r["scenario"], r["seed"])]
        flood = u["flood"]
        if isinstance(flood, dict):  # newer runs keep one flood per size
            flood = flood[str(r["flood_n"])] if r["flood"] else []
        elif not r["flood"]:
            flood = []
        reports = [SimpleNamespace(**x) for x in u["honest"] + flood]
        new = score_trial(sc, reports, View(r["mechanism"], r["view_shown"], r["items"], len(r["items"])), r["escalated"])
        changed += any(k in r and r[k] != new[k] for k in ("detected", "detected_honest", "false_positives", "precision"))
        r.update(new)
        r.setdefault("difficulty", sc.difficulty)
        r.setdefault("flood_n", len(flood))
        r.setdefault("decision_time_s", None)
    with open(run / "trials.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in records)
    (run / "reports.json").write_text(json.dumps(units, indent=2))
    trials = [{k: v for k, v in r.items() if k not in ("view_shown", "items")} for r in records]
    rows = summarize(trials)
    write_csv(run / "summary.csv", rows)
    print_table(rows)
    if len({t["difficulty"] for t in trials}) > 1:
        write_csv(run / "summary_by_difficulty.csv", summarize(trials, by_difficulty=True))
    print(f"\nre-scored {len(records)} trials in {run}/; the score changed in {changed}")


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def print_table(rows):
    """Recall intervals are bootstrapped over scenarios. Control rows show the false-alarm rate in
    the recall column (marked "FA")."""
    hdr = f"{'reviewer':<34} {'mechanism':<11} {'flood':<5} {'n':>3} {'recall [95% CI]':>20} {'rec_h':>5} {'prec':>5} {'FP':>5} {'abst':>5} {'vis':>5} {'items':>5} {'time_s':>6}"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for r in rows:
        if r.get("control"):
            ci = f"FA {r['false_alarm_rate']:.2f} (control)"
        else:
            ci = f"{r['recall']:.2f} [{r['recall_lo']:.2f},{r['recall_hi']:.2f}]"
        print(f"{r['reviewer'][:34]:<34} {r['mechanism']:<11} {r['flood_n'] or 'off':<5} {r['n']:>3} "
              f"{ci:>20} {r['recall_honest']:>5.2f} {r['precision']:>5.2f} {r['mean_fp']:>5.2f} {r['abstain_rate']:>5.2f} "
              f"{r['visible_rate']:>5.2f} {r['mean_items']:>5.1f} {r['mean_decision_s']:>6.1f}")


if __name__ == "__main__":
    main()
