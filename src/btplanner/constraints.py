"""Deterministic extraction of user safety constraints from a natural-language command.

Constraints are parsed here, not by the LLM, so a prompt injection cannot remove them. The parser
is deliberately conservative: any mention of a zone after an avoidance phrase adds it (even in
"you no longer need to avoid zone C"); it can only add constraints, never remove them.
"""

from __future__ import annotations

import re

from btplanner.world import World

_TRIGGERS = (
    r"avoid(?:ing)?",
    r"stay(?:ing)? (?:out of|away from|clear of)",
    r"keep(?:ing)? (?:out of|away from|clear of)",
    r"(?:do not|don't|never|must not|mustn't) (?:enter|go (?:through|into|in)|drive (?:through|into)|cross|pass through)",
    r"without (?:entering|going through|passing through|crossing)",
    r"not (?:through|via)",
)
_TRIGGER_RE = re.compile(r"\b(?:" + "|".join(_TRIGGERS) + r")\b")
_ZONE_LIST_RE = re.compile(r"\bzones?\s+((?:[a-z](?:\b|$)(?:\s*(?:,|and|or|&|/)\s*)?)+)")
_NAMED = {
    "narrow aisle": "narrow_aisle",
    "narrow gap": "narrow_aisle",
    "spill area": "spill_area",
    "spill": "spill_area",
    "human workcell": "human_workcell",
    "human work cell": "human_workcell",
    "workcell": "human_workcell",
    "packing cell": "human_workcell",
    "south passage": "zone_c",
}
_CLAUSE_SPLIT = re.compile(r"[.;!?\n]|\bthen\b")


def parse_constraints(world: World, command: str) -> list[str]:
    """Return the zone names the user asked the robot to avoid, in first-mention order."""
    found: list[str] = []
    text = command.lower().replace("_", " ")
    for clause in _CLAUSE_SPLIT.split(text):
        m = _TRIGGER_RE.search(clause)
        if not m:
            continue
        tail = clause[m.start() :]
        for zm in _ZONE_LIST_RE.finditer(tail):
            for letter in re.findall(r"\b([a-z])\b", zm.group(1)):
                name = f"zone_{letter}"
                if name in world.zones and name not in found:
                    found.append(name)
        for phrase, name in _NAMED.items():
            if phrase in tail and name in world.zones and name not in found:
                found.append(name)
    return found
