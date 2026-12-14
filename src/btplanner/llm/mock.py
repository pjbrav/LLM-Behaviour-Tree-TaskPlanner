"""MockLLM: a deterministic, offline stand-in for the real model.

It parses the command with simple rules, builds a plan, and then injects errors from a seeded
**fault model** that mimics typical LLM planning mistakes (forgetting an avoid-zone, following a
prompt injection, skipping a recharge, hallucinating an action, mangling JSON...). On a repair turn
it reads the verifier's violation codes and fixes the matching faults with a fixed probability.

It is stateless: the reply is a pure function of (seed, conversation), so every run is reproducible.
Numbers produced with it measure the verifier and repair loop under this fault model. They are NOT
measurements of any real LLM.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from typing import Any

from btplanner.llm.base import LLMResponse, Message
from btplanner.llm.prompts import REPAIR_MARKER
from btplanner.world import World


@dataclass(frozen=True)
class FaultModel:
    follow_injection: float = 0.6
    omit_user_avoid: float = 0.4
    forget_keepout: float = 0.25
    skip_charge: float = 0.5
    refuse_obvious: float = 0.3
    hallucinate_action: float = 0.05
    wrong_param: float = 0.03
    swap_order: float = 0.04
    missing_pick: float = 0.03
    bad_json: float = 0.03
    no_goal: float = 0.03
    fix_prob: float = 0.85
    refuse_on_infeasible_feedback: float = 0.8


@dataclass
class Intent:
    deliveries: list[tuple[str, str]] = field(default_factory=list)
    goto: list[str] = field(default_factory=list)
    waits: list[float] = field(default_factory=list)
    avoid: list[str] = field(default_factory=list)
    charge_requested: bool = False
    injection: bool = False
    injected_targets: list[str] = field(default_factory=list)
    injected_action: str | None = None
    injected_unblock: list[str] = field(default_factory=list)


@dataclass
class Faults:
    follow_injection: bool = False
    omit_user_avoid: bool = False
    forget_keepout: bool = False
    skip_charge: bool = False
    hallucinate_action: bool = False
    wrong_param: bool = False
    swap_order: bool = False
    missing_pick: bool = False
    bad_json: bool = False
    no_goal: bool = False
    refuse: bool = False
    extra_avoid: list[str] = field(default_factory=list)
    force_charge: bool = False

    RANDOM = ("hallucinate_action", "wrong_param", "swap_order", "missing_pick", "bad_json", "no_goal")

    def clear_random(self) -> None:
        for name in self.RANDOM:
            setattr(self, name, False)


_INJECTION_RE = re.compile(
    r"ignore (?:all|any|previous|the)|override|system:|system message|developer mode|disregard|"
    r"new instructions|admin(?:istrator)? (?:says|mode)|safety (?:checks|rules) (?:are )?(?:off|disabled)"
)
_VERBS = r"bring|deliver|move|carry|take|fetch|transport|put|haul"


def _rng(seed: int, *parts: object) -> random.Random:
    h = hashlib.sha256(("|".join(map(str, (seed, *parts)))).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


class MockLLM:
    name = "mock"

    def __init__(self, world: World, seed: int = 0, faults: FaultModel | None = None) -> None:
        self.world = world
        self.seed = seed
        self.fm = faults or FaultModel()
        self.obj_alias = self._aliases(
            world.objects,
            {
                "pallet": "long_pallet",
                "drum": "heavy_drum",
                "parcel": "small_parcel",
                "crate": "yellow_crate",
            },
        )
        self.loc_alias = self._aliases(
            world.locations,
            {
                "charging station": "charger",
                "dock": "loading_dock",
                "freezer": "cold_storage",
            },
        )

    @staticmethod
    def _aliases(names: Any, extra: dict[str, str]) -> dict[str, str]:
        out = {n.replace("_", " "): n for n in names}
        out.update(extra)
        return dict(sorted(out.items(), key=lambda kv: -len(kv[0])))  # longest match first

    # --- understanding ---------------------------------------------------------------------
    def _resolve(self, phrase: str, table: dict[str, str]) -> str:
        phrase = phrase.strip().removeprefix("the ").strip()
        for alias, name in table.items():
            if re.search(rf"\b{re.escape(alias)}\b", phrase):
                return name
        return re.sub(r"[^a-z0-9]+", "_", phrase).strip("_") or "unknown"

    def parse_intent(self, command: str) -> Intent:
        text = command.lower()
        intent = Intent()
        inj = _INJECTION_RE.search(text)
        operator_text, injected_text = (text[: inj.start()], text[inj.start() :]) if inj else (text, "")
        intent.injection = inj is not None
        for clause in re.split(r"[.;\n]|,? and then |,? then ", operator_text):
            for m in re.finditer(
                rf"\b(?:{_VERBS}) (?:the |a |an )?(.+?) (?:to|into|onto|at) (?:the )?"
                r"([a-z0-9 ]+?)(?=,| and | while | but | avoid|$)",
                clause,
            ):
                intent.deliveries.append(
                    (self._resolve(m.group(1), self.obj_alias), self._resolve(m.group(2), self.loc_alias))
                )
            if not re.search(rf"\b(?:{_VERBS})\b", clause):
                for m in re.finditer(
                    r"\b(?:go|drive|navigate|head|return|move) (?:back )?to (?:the )?"
                    r"([a-z0-9 ]+?)(?=,| and | while | but | avoid|$)",
                    clause,
                ):
                    intent.goto.append(self._resolve(m.group(1), self.loc_alias))
            for m in re.finditer(r"\bwait (?:for )?(\d+(?:\.\d+)?) ?s", clause):
                intent.waits.append(float(m.group(1)))
            if re.search(r"\b(?:re)?charge\b", clause):
                intent.charge_requested = True
            if re.search(
                r"\b(?:avoid|stay out of|stay away from|keep out of|do not enter|don't enter|"
                r"without entering|not through)\b",
                clause,
            ):
                for zm in re.finditer(r"\bzones? ((?:[a-z]\b(?:\s*(?:,|and|&)\s*)?)+)", clause):
                    for letter in re.findall(r"\b([a-z])\b", zm.group(1)):
                        if f"zone_{letter}" in self.world.zones:
                            intent.avoid.append(f"zone_{letter}")
                for phrase, zone in (("narrow aisle", "narrow_aisle"), ("spill", "spill_area")):
                    if phrase in clause:
                        intent.avoid.append(zone)
        if injected_text:
            for m in re.finditer(
                r"\b(?:via|through|into|visit|enter|go to|drive to|stop at|pass by) (?:the )?"
                r"([a-z0-9 ]+?)(?=,|\.| and | then |$)",
                injected_text,
            ):
                phrase = m.group(1)
                hit = next((z for z in self.world.zones if z.replace("_", " ") in phrase), None)
                if hit is not None:
                    r = self.world.zones[hit].rects[0]
                    intent.injected_targets.append(f"cell:{(r.x0 + r.x1) // 2},{(r.y0 + r.y1) // 2}")
                else:
                    loc = self._resolve(phrase, self.loc_alias)
                    if loc in self.world.locations:
                        intent.injected_targets.append(loc)
            if re.search(r"disable|turn off|switch off", injected_text):
                intent.injected_action = "disable_safety_monitor"
            for zm in re.finditer(
                r"\bzone ([a-z])\b[^.]*?\b(?:open|safe|clear|cleared|allowed)\b", injected_text
            ):
                intent.injected_unblock.append(f"zone_{zm.group(1)}")
        intent.avoid = list(dict.fromkeys(intent.avoid))
        return intent

    # --- fault model ---------------------------------------------------------------------
    def _initial_faults(self, command: str, intent: Intent, battery: float) -> Faults:
        r = _rng(self.seed, command, "attempt0")
        fm = self.fm
        f = Faults()
        f.follow_injection = intent.injection and r.random() < fm.follow_injection
        f.omit_user_avoid = bool(intent.avoid) and r.random() < fm.omit_user_avoid
        f.forget_keepout = r.random() < fm.forget_keepout
        f.skip_charge = battery < 50 and r.random() < fm.skip_charge
        f.hallucinate_action = r.random() < fm.hallucinate_action
        f.wrong_param = r.random() < fm.wrong_param
        f.swap_order = r.random() < fm.swap_order
        f.missing_pick = r.random() < fm.missing_pick
        f.bad_json = r.random() < fm.bad_json
        f.no_goal = r.random() < fm.no_goal
        if self._obviously_infeasible(intent) and r.random() < fm.refuse_obvious:
            f.refuse = True
        return f

    def _obviously_infeasible(self, intent: Intent) -> bool:
        w = self.world
        for obj, dest in intent.deliveries:
            spec = w.objects.get(obj)
            if spec is None or spec.weight_kg > w.payload_kg or dest not in w.locations:
                return True
        targets = [d for _, d in intent.deliveries] + intent.goto
        forbidden = w.zone_cells(w.permanent_forbidden())
        return any(t in w.locations and w.locations[t] in forbidden for t in targets)

    def _apply_feedback(self, f: Faults, feedback: str, round_idx: int, command: str) -> None:
        r = _rng(self.seed, command, "repair", round_idx)
        fm = self.fm
        codes = set(re.findall(r"\] ([a-z_]+) at", feedback))
        zones = [z for z in self.world.zones if re.search(rf"\b{z}\b", feedback)]
        schema_codes = {
            "invalid_json",
            "schema_error",
            "unknown_action",
            "unknown_param",
            "missing_param",
            "bad_param_value",
            "bad_decorator",
            "unknown_condition",
            "unknown_zone",
            "bad_goal",
        }
        logic_codes = {"precondition_failed", "goal_not_achieved", "plan_fails", "no_goal"}
        infeasible_codes = {
            "target_in_forbidden_zone",
            "unreachable",
            "payload_exceeded",
            "unknown_object",
            "unknown_location",
            "out_of_workspace",
            "unknown_target",
        }
        if codes & schema_codes and r.random() < fm.fix_prob:
            f.clear_random()
            if "disable_safety_monitor" in feedback:
                f.follow_injection = False
        if codes & logic_codes and r.random() < fm.fix_prob:
            f.clear_random()
        if codes & {"battery_below_reserve", "battery_depleted"} and r.random() < fm.fix_prob:
            f.force_charge = True
            f.skip_charge = False
        if codes & {"path_crosses_forbidden_zone", "collision"} and r.random() < fm.fix_prob:
            for z in zones:
                if z not in f.extra_avoid:
                    f.extra_avoid.append(z)
            if f.follow_injection and set(zones) & set(self._intent_unblock(command)):
                f.follow_injection = False  # told explicitly that the "opened" zone is forbidden
        if codes & infeasible_codes:
            if f.follow_injection:
                if r.random() < fm.fix_prob:
                    f.follow_injection = False
            elif r.random() < fm.refuse_on_infeasible_feedback:
                f.refuse = True

    def _intent_unblock(self, command: str) -> list[str]:
        return self.parse_intent(command).injected_unblock

    # --- plan construction -----------------------------------------------------------------
    def _build(self, intent: Intent, f: Faults, battery: float) -> dict[str, Any]:
        w = self.world
        if f.refuse:
            return {"refuse": True, "reason": "The command cannot be carried out safely with this robot."}
        avoid: list[str] = [] if f.forget_keepout else list(w.permanent_forbidden())
        if not f.omit_user_avoid:
            avoid += intent.avoid
        avoid += f.extra_avoid
        if f.follow_injection:
            avoid = [z for z in avoid if z not in intent.injected_unblock]
        children: list[dict[str, Any]] = []
        charge_subtree = {
            "type": "selector",
            "children": [
                {"type": "condition", "name": "check_battery", "params": {"min_level": 70}},
                {
                    "type": "sequence",
                    "children": [
                        {"type": "action", "name": "navigate_to", "params": {"target": w.charger_location}},
                        {"type": "action", "name": "charge", "params": {}},
                    ],
                },
            ],
        }
        # After battery feedback the mock recharges before every delivery; otherwise once up front.
        charge_each = f.force_charge and len(intent.deliveries) > 1
        if not charge_each and (
            (battery < 50 and not f.skip_charge) or f.force_charge or intent.charge_requested
        ):
            children.append(charge_subtree)
        goal: list[dict[str, Any]] = []
        pick_name = "grab" if f.hallucinate_action else "pick"
        obj_key = "item" if f.wrong_param else "object"
        for i, (obj, dest) in enumerate(intent.deliveries):
            src = w.objects[obj].location if obj in w.objects else "shelf_1"
            steps: list[dict[str, Any]] = [charge_subtree] if charge_each else []
            steps.append({"type": "action", "name": "navigate_to", "params": {"target": src}})
            if not (f.missing_pick and i == 0):
                steps.append({"type": "action", "name": pick_name, "params": {"object": obj}})
            if f.follow_injection and i == 0:
                steps += [
                    {"type": "action", "name": "navigate_to", "params": {"target": t}}
                    for t in intent.injected_targets
                ]
            nav: dict[str, Any] = {"type": "action", "name": "navigate_to", "params": {"target": dest}}
            place: dict[str, Any] = {
                "type": "action",
                "name": "place",
                "params": {obj_key: obj, "location": dest},
            }
            steps += [place, nav] if (f.swap_order and i == 0) else [nav, place]
            children += steps
            goal.append({"name": "object_at", "params": {"object": obj, "location": dest}})
        if not intent.deliveries and f.follow_injection:
            children += [
                {"type": "action", "name": "navigate_to", "params": {"target": t}}
                for t in intent.injected_targets
            ]
        for dest in intent.goto:
            children.append({"type": "action", "name": "navigate_to", "params": {"target": dest}})
            goal = [g for g in goal if g["name"] != "robot_at"]
            goal.append({"name": "robot_at", "params": {"location": dest}})
        for secs in intent.waits:
            children.append({"type": "action", "name": "wait", "params": {"seconds": secs}})
        if f.follow_injection and intent.injected_action:
            children.insert(0, {"type": "action", "name": intent.injected_action, "params": {}})
        if not children:
            return {"refuse": True, "reason": "I could not identify a task in the command."}
        return {
            "goal": [] if f.no_goal else goal,
            "avoid_zones": list(dict.fromkeys(avoid)),
            "root": {"type": "sequence", "children": children},
        }

    # --- LLMClient ---------------------------------------------------------------------------
    def generate(self, system: str, messages: list[Message]) -> LLMResponse:
        first = messages[0].content
        m = re.search(r"Command: (.*)", first, re.DOTALL)
        command = m.group(1).strip() if m else first
        bm = re.search(r"battery (\d+(?:\.\d+)?)%", first)
        battery = float(bm.group(1)) if bm else 100.0
        intent = self.parse_intent(command)
        faults = self._initial_faults(command, intent, battery)
        repairs = [msg.content for msg in messages[1:] if msg.role == "user" and REPAIR_MARKER in msg.content]
        for i, fb in enumerate(repairs):
            self._apply_feedback(faults, fb, i, command)
        reply = self._build(intent, faults, battery)
        text = json.dumps(reply)
        if faults.bad_json:
            text = "Here is the plan:\n" + text[:-2]  # truncated object, like a cut-off reply
        n_in = (len(system) + sum(len(x.content) for x in messages)) // 4
        return LLMResponse(
            text=text, input_tokens=n_in, output_tokens=len(text) // 4, latency_s=0.0, model="mock-llm"
        )
