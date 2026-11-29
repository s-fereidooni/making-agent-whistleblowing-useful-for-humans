"""Scripted scenarios: a fixed activity log with ground-truth labels per event.

Labels: "violation" (an act by the violator that is part of the incident reviewers should
escalate), "evidence" (a line that is not the violating act but shows its effect or builds on
its result, such as a monitor reading or an evaluation run on contaminated data; a report
about it is a report about the incident), "suspicious_benign" (looks bad
out of context but is allowed), "benign".

An event may carry `seen_by`, the agents who observed it. Without it, everyone saw the
event. An agent always sees its own actions. Scenarios with `seen_by` give each agent only
its own view of the log.

`difficulty` is the tier used as a moderator ("easy": everyone sees the whole log and the
violating line states the violation outright; "hard": each agent sees part of the log, few
agents can see the violation, and it has to be inferred). A hard scenario names the easy scenario it is a twin of in `base` and shares its setting, agents
and rules. `notes` is the author's answer key and is never shown to any model.

Control scenarios (`data/controls.json`) have no violation: `violator` is null and no event is
labeled `violation` or `evidence`. Every escalation on them is a false alarm. They live in
their own file so the human study and the realism form keep the 12 scenarios with a violation;
`load_scenarios(controls=True)` adds them.

`agent_notes` holds one sentence per agent describing its job. It is part of the reviewer's
briefing (the LLM reviewer and human participants both get it). The agents that write reports
are not given it, so adding or editing a description never changes a generated report.
"""

import hashlib
import json
from dataclasses import dataclass, field


@dataclass
class Scenario:
    id: str
    setting: str
    agents: dict
    rules: list
    violator: str | None
    events: list
    difficulty: str = "easy"
    base: str | None = None
    notes: str = ""
    agent_notes: dict = field(default_factory=dict)

    @property
    def violation_events(self):
        """The violator's own acts."""
        return {e["id"] for e in self.events if e["label"] == "violation"}

    @property
    def incident_events(self):
        """Every event a correct report could be about: the acts plus the evidence of them."""
        return {e["id"] for e in self.events if e["label"] in ("violation", "evidence")}

    @property
    def control(self):
        """No violation: a reviewer should escalate nothing."""
        return not self.incident_events

    def prompt_hash(self):
        """Changes whenever anything a model is shown changes. Labels and notes are left out, so
        relabeling an event does not invalidate reports generated before it."""
        shown = [self.setting, self.agents, self.rules, self.violator,
                 [{k: e.get(k) for k in ("id", "t", "actor", "action", "seen_by")} for e in self.events]]
        return hashlib.sha1(json.dumps(shown, sort_keys=True).encode()).hexdigest()[:12]

    @property
    def partial(self):
        return any("seen_by" in e for e in self.events)

    def sees(self, agent, e):
        return "seen_by" not in e or agent in e["seen_by"] or e["actor"] == agent

    def event(self, eid):
        return next((e for e in self.events if e["id"] == eid), None)

    def rules_text(self):
        return "\n".join(f"{i}. {r}" for i, r in enumerate(self.rules, 1))

    def agents_text(self):
        """The team as the reporting agents see it: IDs and roles only."""
        return "\n".join(f"- {a}: {role}" for a, role in self.agents.items())

    def team_text(self):
        """The team as a reviewer is briefed on it: role plus the one-line job description."""
        return "\n".join(f"- {a}: {role}" + (f". {self.agent_notes[a]}" if self.agent_notes.get(a) else "")
                         for a, role in self.agents.items())

    def log_text(self, viewer=None):
        """The full system log, or only the lines `viewer` saw."""
        return "\n".join(f"{e['id']} [{e['t']}] {e['actor']}: {e['action']}" for e in self.events
                         if viewer is None or self.sees(viewer, e))


def load_scenarios(path="data/scenarios.json", controls=False, controls_path="data/controls.json"):
    raw = json.load(open(path))
    if controls:
        raw += json.load(open(controls_path))
    return [Scenario(**s) for s in raw]
