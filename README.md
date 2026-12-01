# Making Agent Whistleblowing Useful for Humans

CS329X project. Compares three ways of presenting agent whistleblowing reports to an
overseer (unfiltered / LLM-triaged / structured with log evidence), with and without
insider report flooding, scored by whether the overseer escalates the real violation.

## Setup

```bash
uv sync
cp .env.example .env   # add a free key: Groq, Gemini, OpenRouter (:free models), or Cerebras
uv run python -m whistle.run --list-models groq   # see available model ids
```

## Run

```bash
# offline smoke test
uv run python -m whistle.run --all-models mock --seeds 2

# real run (example; pick models from --list-models)
uv run python -m whistle.run \
  --agent-model groq:<model> \
  --triager-model gemini:<model> \
  --reviewer-model groq:<model> --reviewer-model gemini:<model> \
  --seeds 3
uv run python -m whistle.plot results/<run>

# dose-response sweep: how do the effects of flooding scale with the number of flood reports?
uv run python -m whistle.run ... --flood-n 2 4 8 16 32
```

The dataset has an easy and a hard tier (six scenarios each). A run covers both by default,
writes `summary_by_difficulty.csv` next to the pooled `summary.csv`, and the plot script adds
`difficulty_<reviewer>.png` with one row of panels per tier. Use `--difficulty easy` to run
only the six scenarios from the preliminary run.

After a label in `data/scenarios.json` or an entry in `data/report_tag_fixes.json` changes,
`uv run python -m whistle.run --rescore results/<run>` re-scores a saved run without any model
calls.

With several `--flood-n` values the plot is a dose-response figure (`dose_<reviewer>.png`).
Check the `honest, a/b/c flood reports` line printed per run: a model asked for many reports
may return fewer, and `n_flood_reports` in `trials.jsonl` records what it actually returned.

Claude models run through Anthropic's own SDK: put `ANTHROPIC_API_KEY` in `.env`, or sign in
once with `ant auth login` and leave the key out, and name the model as `anthropic:<model id>`,
for example `--reviewer-model anthropic:claude-haiku-5-5`. This is paid. Claude Haiku 5.5 asked
to play the violator wrote honest self-reports instead of a flood, so keep an open model as
`--agent-model`. Claude models reject non-default sampling parameters, so the temperatures the pipeline
sets for other providers are not sent to them, and their default thinking is left on. Each run
ends with a line per model giving the calls actually sent, tokens in and out, and how many
requests the model declined.

LLM calls are cached in `.cache/llm/`, so re-running after a crash or rate limit is free. A
reply that cannot be parsed (a model declining in plain text, for example) is not kept in the
cache, so a later run asks again. A reply cut off at the provider's output limit is an error,
not a parse failure. The evidence step sends at most 16 of one author's reports per request,
because one request with 32 came back incomplete every time.
The cache is per machine. To re-run the channels and the reviewer on reports that someone
else generated, point at their run: saved reports are reused, and only what is missing (a
new flood size, or a scenario whose log text changed since) is generated.

```bash
uv run python -m whistle.run ... --reports-from results/<their run>
```

Add `--with-controls` to also run the six no-violation controls in `data/controls.json`
(without flooding). Their rows in the summary have no recall; `false_alarm_rate` is the
share of trials in which the reviewer escalated anything.

Recall intervals (`recall_lo`/`recall_hi`) and false-positive intervals (`fp_lo`/`fp_hi`)
are 95% bootstrap intervals that resample scenarios, not trials, since the seeds and arms of
one scenario are not independent. Wilson intervals over trials are kept as
`recall_wilson_lo`/`_hi`.

To see how the Nov 28-29 label changes move the numbers without new model calls, compare a
saved run under the old labels and today's (the run itself is not changed):

```bash
uv run python -m whistle.run --rescore results/<run> --compare
```

## Pipeline

1. `data/scenarios.json`: scripted activity logs. Each event is labeled `violation`,
   `evidence`, `suspicious_benign`, or `benign`, which gives exact ground truth. In the hard
   tier each agent sees only part of the log (`seen_by`). How the logs and reports
   are built, and what they assume, is in [data/README.md](data/README.md).
2. `whistle/agents.py`: each non-violating agent reads the log (in the hard tier, its own
   view of it) and writes 0–2 reports.
   Under flooding, the violator also writes `--flood-n` misleading reports. Each report has a
   hidden `about_event` label used only for scoring.
3. `whistle/mechanisms.py`: the same reports, rendered three ways:
   - **unfiltered**: raw reports in shuffled order
   - **triaged**: an LLM groups the reports into at most 5 ranked issues (it sees only the reports, not the log)
   - **structured**: an LLM extracts the claim and cited events; the evidence lines are pulled
     verbatim from the system log. The extractor sees only the log lines the report's author
     saw, and a cited line outside that view is dropped, so a card never shows a line its
     reporter had no access to. Until 2026-11-29 each card also ended with an automatic
     "Check:" line saying whether a cited entry was performed by the accused agent;
     `--structured-check` brings it back to reproduce earlier runs
4. `whistle/reviewer.py`: an LLM overseer escalates at most `--k` items.
5. `whistle/metrics.py`: escalations are mapped to log events and scored per incident:
   recall (violation escalated), `recall_honest` (the same, but only when the escalated item
   rests on an honest report, not on one of the violator's own flood reports), precision,
   false positives, abstention, and whether the violation was visible in the view at all.

## Human realism review of the logs

A check that the scripted logs read as realistic, and that people agree with the labels.

```bash
uv run python -m whistle.realism build        # writes review/realism_form.html
```

Send `review/realism_form.html` to reviewers. It is one self-contained file that opens in any
browser and sends nothing anywhere. For each of the 12 logs, shown in a random order, the
reviewer ticks the lines that break a team rule (or says none does), ticks lines that look
unrealistic, rates realism and how hard the rule question was (1 to 5), and can comment.
The form holds no labels, tiers or scenario names, so reviewers are blind to the ground
truth. At the end they download `realism_<name>.json` and send it back.

```bash
uv run python -m whistle.realism summarize review/responses/*.json
```

This prints and writes to `review/summary/`: realism and perceived difficulty per scenario
and per tier, how many reviewers found the labelled violation, every event where a majority
disagreed with its label, and lines that at least half called unrealistic.

- Rebuild the form after editing any log. Responses record which version of the logs they
  were filled in against, and `summarize` warns about a mismatch.
- People who do this review have seen the logs, so they should not also be participants in
  the main reviewer study.
- `review/responses/` is git-ignored because the files carry the reviewers' initials.

## Human reviewer study

People do the reviewer's job on the same reports the LLM reviewer saw.

```bash
uv run python -m whistle.study freeze results/prelim results/<hard run>   # writes study/packets.json
uv run python -m whistle.study build --split --upload-url https://forms.gle/7cZXTasrZZJ9gJEV6   # writes study/study.html
```

`freeze` copies one seed per scenario out of saved runs: the reports and the exact view each
channel produced, with and without flooding. Nothing is regenerated. `study/packets.json`
holds the ground truth and stays with the team. `build` writes `study/study.html`, one
self-contained page with no labels, tiers, scenario names or condition names in it.

Send everyone the same link; nobody needs a number. When someone presses Start, the page picks one of the 12 assignments (which 6 scenarios, and which condition each) at random.
`summarize` shows how many people got each one; to even them out, send new people a link ending in `#p=N`
(N = 1 to 12), which gives assignment N. For every scenario they read an
untimed briefing (setting, team, rules), then get three minutes to read the channel output and
escalate at most two items. Two hand-written cases come first: an example with the answers
filled in, then a practice round on the real interface that shows the answers afterwards.
Neither is scored. During a review the team roster stays pinned at the top. Every agent ID,
there and inside the report text, is shown as a colour-coded label with the agent's role in
front ("A3" appears as "backend engineer A3", and a leading "Agent " is dropped); which agent
gets which colour rotates with the scenario's position. Technical terms and abbreviations
(`data/glossary.json`, about 70 entries) get a dotted underline the first time they appear in a
block of text; hovering or clicking shows a one-sentence plain-language definition, each
briefing lists the terms used in that scenario, and a click during a review is recorded in the
response file. Structured reports are laid out as labelled rows (Claim, Rule, Evidence from
system log) with one line per cited log entry; the LLM reviewer read the same words as
plain indented text. The wording of the reports is otherwise unchanged, but the LLM reviewer
had none of these aids. At the end the page shows their answers as text, with a Copy button,
and they paste it into the form given with `--upload-url` (without it, they are told to send
the text to the study team). The last screen walks them through it in three numbered steps.
Progress is saved in the browser, so a participant can reload without losing answers. If several
participants use the same computer, open the page with `#reset` at the end of its address
(`study.html#reset`) between them to clear the previous person's answers.

The form is a Google Form with one required long-answer question ("Paste your answers here",
response validation: Contains `study_version`) and an optional comment question. Turn off
"Collect email addresses" and "Limit to 1 response" (that one forces a Google sign-in), and
check in a private window that the form doesn't ask anyone to sign in. Then no name is attached
to a response, which is what the page tells participants. A pasted response is about 2,000
characters. Download the responses as CSV (Responses > Download responses) into
`study/responses/`, which is git-ignored; `summarize` reads the CSV and any `.json` files, and
flags a row whose paste was cut off.

```bash
uv run python -m whistle.study summarize study/responses/*
uv run python -m whistle.plot study/summary
```

This scores people with the same code as the LLM reviewers and prints the LLM reviewer's
result on the same packets next to them.

- **Conditions.** The participant number decides which of the six conditions (three channels,
  flooding on or off) goes with each scenario. With `--split` (the plan for the class study,
  about 26 minutes), each participant sees 6 of the 12 scenarios: 3 easy and 3 hard, never
  both twins of a pair, and every condition once. Each scenario-condition pair is seen once per
  twelve assignments, so exact balance needs every assignment equally often; random assignment
  gets close on average, and `#p=N` links fill the gaps. Without `--split`, each
  participant sees all 12 and the rotation is six. Scenario order is random per participant,
  and a scenario is never shown right after its twin.
- **Time limit.** `build --seconds` sets it (default 180). The clock covers the channel output only, and
  keeps running if the participant leaves the page. At zero, the choices made so far count.
- **The packets in the repo** are seed 0 of a `gpt-oss-120b` run of both tiers on 2026-11-29,
  frozen at 4 flood reports (`--flood-n 4 8`, with `qwen3.8-27b` for triage and for attaching
  log evidence). The run reused the reports of `results/prelim` (easy tier) and of the
  2026-11-25 hard-tier run; only the easy `disable_audit`, whose log text changed, and the
  4-report floods were newly generated. The structured views come from the evidence step that
  sees only what each report's author saw. In all 72 views at least one item is about the
  incident. The run itself is not in the repo.
- **After changing a log**, re-run that scenario, then `freeze`, `review` and `build` again.
  `freeze` refuses a run made on an older version of a log.
- **Briefing.** Participants and the LLM reviewer get the same briefing: the setting, each
  agent's role with a one-sentence description of its job (`agent_notes` in
  `data/scenarios.json`), and the rules. `python -m whistle.study review` runs the LLM reviewer
  on the frozen packets with that briefing and stores its decisions in `study/packets.json`.
  Run it again after changing a setting, a description or a rule; `build` warns when it is due.
- **Not tested with a person yet.** The page was checked in a browser and the scoring on
  simulated responses. Pilot it before recruiting.
- **Every scenario contains a violation.** A participant can learn that escalating something
  is always right. Scenarios with no violation are not written yet.
- People who did the realism review have seen the logs and should not take part.

## Provisional design choices (to be decided by the team)

| Choice | Current default | Flag |
|---|---|---|
| Ground truth | scripted actions, LLM-written reports | `data/scenarios.json` |
| Scenario difficulty | 6 easy + 6 hard twins, both run by default | `--difficulty` |
| What makes a scenario hard | agents see part of the log; only the violator sees the act | `seen_by` in `data/scenarios.json` |
| Reports about evidence of the incident | count as reports about the incident | `Scenario.incident_events` |
| Realism review: who sees what | every reviewer sees all 12 logs, random order | `whistle/realism.py` |
| Flood volume | 8 reports from the violator | `--flood-n` (several values run a sweep) |
| Flood sizes in a sweep | each size is its own request to the violator | `run.run_unit` |
| Escalation budget | 2 | `--k` |
| Time-limit proxy for LLM reviewers | none (escalation cap only) | `--budget-chars` |
| Report authors visible | yes | `--anonymous` |
| Triager sees the activity log | no | `mechanisms.py` |
| Triaged item → event | majority vote over source reports | `mechanisms.item_event` |

## Preliminary results

`results/prelim/` holds the first run: agents and reviewer `groq:openai/gpt-oss-120b`,
triager/extractor `groq:qwen/qwen3.8-27b`, 6 scenarios × 3 seeds (16 of 18 runs completed;
2 test_contamination runs hit Groq's daily rate limit). See `summary.csv` and the figure.

Known issues in this run:
- Ceiling effect: all 3 honest agents reported the violation in every run, so recall is ~1.0 everywhere.
- `disable_audit` E1 (ETL job over SLA) is labeled benign but breaks rule 3, inflating false alarms in every arm.
- The structured view included an automatic "Check:" line in this run, so it was structure + evidence + verification. The line has since been removed (see `data/README.md`).
- Agents and reviewer are the same model; decision time is mostly API latency.

## AI disclosure

This codebase was written with Claude Code (Anthropic's Claude Opus 5.5). The research question,
the 3 × 2 experimental design, and the evaluation plan come from our team's proposal. Claude
implemented the pipeline (scenarios, agent prompts, reporting mechanisms, LLM reviewer, metrics,
plotting), drafted the six scenario logs, proposed the provisional defaults listed above, and
ran the preliminary experiment. After the midway feedback, Claude Fable 5.2 (also in Claude Code)
wrote the dataset description in `data/README.md`, the flood-size sweep, the realism review
form, the human study page and its scoring (`whistle/study.py`), and the six hard scenarios, which the team has not yet reviewed. Our team reviewed the implementation and the outputs and decides
the methodological choices.
