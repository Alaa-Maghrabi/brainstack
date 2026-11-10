"""Subgoal prompt, parser and validator for the System 2 reasoner (phase 5).

Pure Python, no torch: `smoke_reasoner.py` imports it inside the image and
`test_subgoals_offline.py` exercises it on any host interpreter. Keeping the
strict parsing here, away from the model call, is what makes the smoke's
pass/fail judgement testable without a GPU.

The contract the reasoner is held to:

    instruction + one image  ->  a JSON list of 2..8 short imperative subgoals,
                                 each non-empty and none of them merely echoing
                                 the instruction back.

Named checks (the smoke reports each one and the tracked run counts them):

    valid_json              the reply contains one JSON array (or an object with a
                            "subgoals" array), after stripping <think>/<answer>
                            tags and markdown fences
    count_2_to_8            2 <= len(subgoals) <= 8
    entries_non_empty       every entry is a non-blank string
    entries_not_instruction no entry equals the input instruction (case, spacing
                            and trailing punctuation ignored)

The second contract, the SUCCESS JUDGE (M5 criterion 3, reasoner/recover_libero.py):

    goal + one image  ->  one JSON object {"achieved": true|false,
                                           "remaining": "<what is left to do>"}

Named checks (`evaluate_verdict`):

    valid_json              the reply contains one JSON OBJECT (same stripping)
    achieved_is_boolean     it has an "achieved" key that is a JSON boolean (the
                            strings true/false/yes/no are read as one; a number,
                            null or any other word is not)
    remaining_is_text       "remaining" is absent, null, a string or a list of
                            strings (joined with "; ")

A reply that fails a check is NOT a verdict: the loop counts it as invalid and
does not act on it (no re-plan, no agreement score).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

MIN_SUBGOALS = 2
MAX_SUBGOALS = 8
# Longer than this is a paragraph, not a subgoal; reported as a warning, not a
# failed check, because the gate's wording is "short" rather than a number.
SHORT_SUBGOAL_CHARS = 120

SYSTEM_PROMPT = (
    "You are the System 2 planner of a hierarchical robot brain. You see ONE image "
    "from the robot's camera and ONE task instruction. Decompose the task into an "
    "ordered list of short imperative subgoals that a low-level visuomotor policy "
    "(the System 1 VLA) can execute one at a time: each subgoal is a single motion "
    "or manipulation step, 3 to 12 words, starting with a verb (e.g. \"move above "
    "the bowl\", \"close the gripper\", \"lift the bowl 10 cm\").\n"
    "Rules:\n"
    f"- Output between {MIN_SUBGOALS} and {MAX_SUBGOALS} subgoals.\n"
    "- Do not repeat the instruction itself as a subgoal.\n"
    "- If the image does not show the objects the instruction names, still plan "
    "the subgoals from the instruction and begin with locating the objects.\n"
    "- Reply with ONLY a JSON array of strings. No reasoning, no prose, no "
    "markdown fences, nothing before or after the array."
)

THINK_SUFFIX = (
    "\n\nAnswer the question in the following format: <think>\nyour reasoning\n"
    "</think>\n\n<answer>\nyour answer\n</answer>."
)


class SubgoalError(ValueError):
    """Raised by parse_subgoals when no well-formed subgoal list is found."""


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def build_messages(instruction: str, *, thinking: bool = False) -> list[dict]:
    """Chat messages for Qwen3VLProcessor.apply_chat_template.

    The image is referenced by a bare `{"type": "image"}` entry; the caller
    passes the PIL image to the processor separately, which works on every
    transformers release that knows Qwen3-VL (apply_chat_template's own image
    loading does not).
    """
    system = SYSTEM_PROMPT + (THINK_SUFFIX if thinking else "")
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": f"Task instruction: {instruction}\n"
                                      "List the subgoals as a JSON array of strings."},
        ]},
    ]


_THINK_RE = re.compile(r"<think>.*?(</think>|$)", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"</?answer>", re.IGNORECASE)
_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\n?|```")


def strip_wrappers(text: str) -> str:
    """Drop chain-of-thought blocks, <answer> tags and markdown fences."""
    text = _THINK_RE.sub(" ", text)
    text = _ANSWER_RE.sub(" ", text)
    text = _FENCE_RE.sub(" ", text)
    return text.strip()


def extract_json(text: str, openers: str = "[{"):
    """Return the first JSON value that decodes from `text`, scanning for '[' / '{'.
    `openers` narrows the scan (the judge wants an object: "{").

    `json.JSONDecoder.raw_decode` is anchored at a position, so the scan walks
    every candidate opening bracket and takes the first that parses — a model
    that writes a sentence before its array still yields the array; a truncated
    array (hit max_new_tokens) yields nothing and raises.
    """
    dec = json.JSONDecoder()
    for m in re.finditer("[" + re.escape(openers) + "]", text):
        try:
            value, _end = dec.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        return value
    raise SubgoalError("no JSON array or object in the reply")


def parse_subgoals(text: str) -> list[str]:
    """Strictly parse the model reply into a list of strings.

    Accepts a bare array or an object with a "subgoals" array. Entries must all
    be strings (a nested object or a number is a format violation, not something
    to coerce). Count and content are judged separately by validate_subgoals so
    the smoke can report each named check.
    """
    if not isinstance(text, str) or not text.strip():
        raise SubgoalError("empty reply")
    value = extract_json(strip_wrappers(text))
    if isinstance(value, dict):
        if "subgoals" not in value:
            raise SubgoalError(f"JSON object without a 'subgoals' key: {sorted(value)}")
        value = value["subgoals"]
    if not isinstance(value, list):
        raise SubgoalError(f"expected a JSON array, got {type(value).__name__}")
    bad = [i for i, v in enumerate(value) if not isinstance(v, str)]
    if bad:
        raise SubgoalError(f"non-string entries at index {bad}")
    return list(value)


def _norm(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[\s]+", " ", s)
    return s.rstrip(" .!?")


def validate_subgoals(subgoals: list[str], instruction: str) -> list[Check]:
    """The named checks on an already-parsed list (see module docstring)."""
    n = len(subgoals)
    checks = [Check("count_2_to_8", MIN_SUBGOALS <= n <= MAX_SUBGOALS,
                    f"{n} subgoals (want {MIN_SUBGOALS}..{MAX_SUBGOALS})")]
    empties = [i for i, s in enumerate(subgoals) if not s.strip()]
    checks.append(Check("entries_non_empty", not empties,
                        "all non-empty" if not empties else f"blank entries at index {empties}"))
    target = _norm(instruction)
    echoes = [i for i, s in enumerate(subgoals) if _norm(s) == target]
    checks.append(Check("entries_not_instruction", not echoes,
                        "none echoes the instruction" if not echoes
                        else f"entries {echoes} repeat the instruction verbatim"))
    return checks


def evaluate(text: str, instruction: str) -> tuple[list[str], list[Check]]:
    """parse + validate in one call; `valid_json` is the first check.

    On a parse failure the remaining checks are reported as failed too — a reply
    that is not JSON has met none of the criteria.
    """
    try:
        subgoals = parse_subgoals(text)
    except SubgoalError as exc:
        return [], [Check("valid_json", False, str(exc)),
                    Check("count_2_to_8", False, "not evaluated: no JSON"),
                    Check("entries_non_empty", False, "not evaluated: no JSON"),
                    Check("entries_not_instruction", False, "not evaluated: no JSON")]
    checks = [Check("valid_json", True, f"JSON array of {len(subgoals)} strings")]
    checks += validate_subgoals(subgoals, instruction)
    return subgoals, checks


def long_entries(subgoals: list[str], limit: int = SHORT_SUBGOAL_CHARS) -> list[int]:
    return [i for i, s in enumerate(subgoals) if len(s.strip()) > limit]


# --------------------------------------------------------------------------- #
# the success judge
# --------------------------------------------------------------------------- #
JUDGE_SYSTEM_PROMPT = (
    "You are the success judge of a hierarchical robot brain. You see ONE image "
    "from the robot's camera and ONE goal. Decide whether the goal is ALREADY "
    "achieved in the image.\n"
    "Rules:\n"
    "- Judge only what the image shows. If the end state the goal describes is not "
    "clearly visible, the goal is not achieved.\n"
    "- If it is not achieved, say in one short sentence what remains to be done.\n"
    "- Reply with ONLY a JSON object of this form: "
    "{\"achieved\": true or false, \"remaining\": \"what remains, empty if achieved\"}. "
    "No reasoning, no prose, no markdown fences, nothing before or after the object."
)
VERDICT_CHECKS = ("valid_json", "achieved_is_boolean", "remaining_is_text")

_TRUE_WORDS = ("true", "yes")
_FALSE_WORDS = ("false", "no")


class VerdictError(SubgoalError):
    """Raised by parse_verdict when the reply is not a well-formed verdict."""


@dataclass(frozen=True)
class Verdict:
    achieved: bool
    remaining: str


def build_judge_messages(goal: str, *, thinking: bool = False) -> list[dict]:
    """Chat messages asking whether `goal` is achieved in the (separately passed) image."""
    system = JUDGE_SYSTEM_PROMPT + (THINK_SUFFIX if thinking else "")
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": f"Goal: {goal}\n"
                                      "Is the goal achieved in this image? Answer with the JSON object."},
        ]},
    ]


def _verdict_object(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise VerdictError("empty reply")
    try:
        return extract_json(strip_wrappers(text), openers="{")
    except SubgoalError:
        raise VerdictError("no JSON object in the reply") from None


def _achieved(value: dict) -> bool:
    if "achieved" not in value:
        raise VerdictError(f"JSON object without an 'achieved' key: {sorted(value)}")
    a = value["achieved"]
    if isinstance(a, bool):
        return a
    if isinstance(a, str) and a.strip().lower() in _TRUE_WORDS + _FALSE_WORDS:
        return a.strip().lower() in _TRUE_WORDS
    raise VerdictError(f"'achieved' is not a boolean: {a!r}")


def _remaining(value: dict) -> str:
    r = value.get("remaining")
    if r is None:
        return ""
    if isinstance(r, str):
        return r.strip()
    if isinstance(r, list) and all(isinstance(x, str) for x in r):
        return "; ".join(x.strip() for x in r if x.strip())
    raise VerdictError(f"'remaining' is not text: {type(r).__name__}")


def evaluate_verdict(text: str) -> tuple[Verdict | None, list[Check]]:
    """Parse the judge's reply under the named checks; `(None, checks)` when one fails.

    The first failed check carries the reason, the ones after it are reported
    as failed too ("not evaluated") — the same shape as `evaluate`.
    """
    checks: list[Check] = []
    try:
        value = _verdict_object(text)
        checks.append(Check(VERDICT_CHECKS[0], True, "one JSON object"))
        achieved = _achieved(value)
        checks.append(Check(VERDICT_CHECKS[1], True, f"achieved = {str(achieved).lower()}"))
        remaining = _remaining(value)
        checks.append(Check(VERDICT_CHECKS[2], True, "text" if remaining else "empty"))
    except VerdictError as exc:
        failed_at = len(checks)
        checks.append(Check(VERDICT_CHECKS[failed_at], False, str(exc)))
        checks += [Check(n, False, "not evaluated") for n in VERDICT_CHECKS[failed_at + 1:]]
        return None, checks
    return Verdict(achieved, remaining), checks


def parse_verdict(text: str) -> Verdict:
    """Strictly parse the judge's reply. Raises VerdictError on anything that is not a
    verdict: an empty reply, no JSON object (a truncated one included), no boolean
    `achieved`, a `remaining` that is not text."""
    verdict, checks = evaluate_verdict(text)
    if verdict is None:
        raise VerdictError(next(c.detail for c in checks if not c.ok))
    return verdict
