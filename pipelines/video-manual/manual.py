"""Prompts, reply parsing and plan repair for Video to Manual (standard library only).

The pipeline talks to the vision-language model in six stages; everything that decides
what is asked and how a reply is turned into data is here, so it is testable without a GPU.

  scene     one call: the work object, tools and parts that appear (names for later stages)
  observe   one call per short window (a few seconds): what do the hands do, what changed
  task      one call: a title for the whole video
  plan      one text-only call over the whole observation log: group windows into steps
  write     one call per step with frames of that step: title, instruction, tools, check
  japanese  text-only calls: the finished English manual → Japanese

The model never gets audio (the video has none after transcoding) and is told not to rely
on printed text; the sample clips have no captions (see samples.json for masked regions).
"""

from __future__ import annotations

import json
import re

# ---------------------------------------------------------------- prompts

OBSERVE_PROMPT = """These {n} images are consecutive frames, in time order, covering about {span} seconds of a silent video in which a person carries out a manual task.
Look closely at what the hands hold and touch, and compare the first image with the last one.
Reply with JSON only:
{{"working": <true if the hands change, move, open, attach, remove, pour or operate something in these frames; false if they only rest, point, gesture, show something or are not there>, "action": "<one sentence: what the hands do, to which part, with which tool>", "objects": ["<each object or tool being handled>"], "change": "<what is different at the end of these frames compared with the start, or 'nothing'>"}}
Rules: describe only what is visible in these frames. Do not read out printed text or labels. No brand names."""

SCENE_PROMPT = """These {n} images are frames, in time order, spread over one silent video of a person carrying out a manual task at a workplace.
Name the work object and every tool, part and container that is handled in the video, with a short generic name and how to recognise it (colour, shape). At most 10 items. Do not read out printed text. No brand names.
Reply with JSON only:
{{"scene": "<one sentence: where this is and what is being worked on>", "items": ["<name> (<how to recognise it>)"]}}"""

TASK_PROMPT = """These {n} images are frames, in time order, spread over one silent video of a person carrying out a task.
Notes taken while watching it, in order:
{log}
What task does the whole video show? Answer with a short manual title (at most 8 words). No brand names.
Reply with JSON only:
{{"task": "<title>"}}"""

PLAN_PROMPT = """You are turning a silent work video into a step-by-step instruction. Task: "{task}".
The video was watched in {count} short windows. One note per window, in time order:
{log}

Group the windows into the steps of the procedure.
Rules:
- A step is one meaningful operation with a result (for example "remove all screws of the cover" is one step, not one step per screw).
- Consecutive windows that continue the same operation belong to the same step. Start a new step when the part being worked on, the tool or the goal changes.
- Windows marked (idle) — hands away, pointing, a still view — are not steps: they join the step before them. Never make a step called "no action", "wait", "point" or "show".
- A step usually spans two to four windows. Removing or fitting two different parts are two steps, even when the same tool is used. Use between {min_steps} and {max_steps} steps. Every window belongs to exactly one step, steps are in order and do not overlap.
Reply with JSON only:
{{"steps": [{{"first": <number of the first window>, "last": <number of the last window>, "what": "<the operation, in a few words>"}}]}}"""

WRITE_PROMPT = """You are writing one step of a work instruction from a silent video. Task: "{task}".
Outline of all steps (the current one is marked with >>):
{outline}
Things that appear somewhere in this video: {items}
These {n} images are frames, in time order, from step {index} only ({seconds} seconds).
Rough notes taken while watching this step (they may be wrong; trust the images): {notes}
Write step {index} for a worker who has never done this task.
Rules:
- Describe only what is visible in these frames; name a thing from the list above only if you see it here. Do not invent quantities, torque, times or temperatures. Do not rely on printed text. No brand names.
- title: a short label (at most 6 words).
- instruction: one or two sentences in the imperative: what to do, to which part, where it is, with which tool, in which direction.
- tools: the tools and parts handled in this step (generic names, at most 4, may be empty). Never list hands, fingers or gloves.
- check: one short sentence saying what the worker should see when this step is done correctly, taken from the last frames; "" if the frames do not show it.
- Do not repeat another step of the outline; say what is specific to this one.
Reply with JSON only:
{{"title": "...", "instruction": "...", "tools": ["..."], "check": "..."}}"""

JAPANESE_PROMPT = """Translate this work instruction from English into Japanese, as it would be written in a Japanese factory or maintenance manual.
Rules:
- Natural, plain Japanese. Instructions and checks are polite sentences ending in 「〜します。」「〜を確認します。」 or similar. Titles are short noun phrases or plain verb phrases (at most 20 characters), without a full stop.
- Use the usual Japanese word for each tool and part (for example screwdriver → ドライバー, screw → ネジ, tweezers → ピンセット, cover → カバー, connector → コネクタ, pry tool or spudger → ヘラ, pliers → ペンチ, shield → シールド板, laptop → ノートPC, memory or RAM module → メモリ, pipette → ピペット, tray → トレイ, well → ウェル, bench → 作業台). Use everyday verbs: transfer → 移す, load a sample → 注入する, remove → 取り外す, not 転送 or 搭載. Write loan words in correct katakana. Use the same word for the same thing in every step.
- Translate everything; keep the meaning exactly; add nothing and leave nothing out. Keep the number and the order of the steps and of the tools.
Reply with JSON only, in exactly this structure:
{{"task": "...", "steps": [{{"title": "...", "instruction": "...", "tools": ["..."], "check": "..."}}]}}

English work instruction:
{manual}"""

JAPANESE_NOTES_PROMPT = """Translate these observation notes about a work video from English into natural, plain Japanese (one sentence each, ending in 「〜している。」 or 「〜する。」 style, no polite form needed).
Use the usual Japanese words for tools and parts (pry tool or spudger → ヘラ, pliers → ペンチ, laptop → ノートPC, well → ウェル, bench → 作業台; transfer → 移す), in correct katakana for loan words, and the same word for the same thing in every note. Keep the meaning exactly.
Glossary to follow (English → Japanese): {glossary}
Reply with JSON only: {{"notes": ["<note 1 in Japanese>", "<note 2 in Japanese>", ...]}} with exactly {count} entries, in the same order.

Notes:
{notes}"""


# ---------------------------------------------------------------- replies


def extract_json(text: str) -> dict:
    """The JSON object in a model reply (models like to wrap it in ```json fences)."""
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"no JSON object in model reply: {text!r}")
    obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError(f"model reply is not a JSON object: {text!r}")
    return obj


def clean(v: object) -> str:
    """A model string as one line of text; anything else becomes ''."""
    return " ".join(v.split()) if isinstance(v, str) else ""


def required(obj: dict, key: str) -> str:
    s = clean(obj.get(key))
    if not s:
        raise ValueError(f"model reply lacks '{key}': {obj!r}")
    return s


def string_list(v: object, max_items: int) -> list[str]:
    """Short list of distinct non-empty strings (order kept); a non-list becomes []."""
    out: list[str] = []
    if isinstance(v, list):
        for item in v:
            s = clean(item)
            if s and s.lower() not in {o.lower() for o in out}:
                out.append(s)
    return out[:max_items]


NOTHING = {"", "nothing", "none", "n/a", "no change", "nothing."}


def optional(v: object) -> str:
    """A free-text field the model may leave empty ("", "nothing", "none" …)."""
    s = clean(v)
    return "" if s.lower() in NOTHING else s


def parse_observation(text: str) -> dict:
    obj = extract_json(text)
    return {
        "working": obj.get("working") is not False and str(obj.get("working")).lower() != "false",
        "action": required(obj, "action"),
        "objects": string_list(obj.get("objects"), 6),
        "change": optional(obj.get("change")),
    }


def parse_scene(text: str) -> dict:
    obj = extract_json(text)
    return {"scene": clean(obj.get("scene")), "items": string_list(obj.get("items"), 10)}


def parse_step(text: str) -> dict:
    obj = extract_json(text)
    return {
        "title": required(obj, "title").rstrip("."),
        "instruction": required(obj, "instruction"),
        "tools": string_list(obj.get("tools"), 4),
        "check": optional(obj.get("check")),
    }


def parse_japanese(text: str, english: dict) -> dict:
    """The Japanese manual; it must mirror the English one (same number of steps and tools,
    a check exactly where the English step has one). Raises ValueError otherwise."""
    obj = extract_json(text)
    steps = obj.get("steps")
    if not isinstance(steps, list) or len(steps) != len(english["steps"]):
        raise ValueError("Japanese manual has a different number of steps")
    out = {"task": required(obj, "task"), "steps": []}
    for ja, en in zip(steps, english["steps"], strict=True):
        if not isinstance(ja, dict):
            raise ValueError("Japanese step is not an object")
        tools = string_list(ja.get("tools"), 4)
        if len(tools) != len(en["tools"]):
            raise ValueError("Japanese step has a different number of tools")
        check = optional(ja.get("check"))
        if bool(check) != bool(en["check"]):
            raise ValueError("Japanese step and English step disagree on having a check")
        out["steps"].append(
            {
                "title": required(ja, "title").rstrip("。."),
                "instruction": required(ja, "instruction"),
                "tools": tools,
                "check": check,
            }
        )
    for s in [out["task"], *(x for st in out["steps"] for x in (st["title"], st["instruction"]))]:
        if not has_japanese(s):
            raise ValueError(f"not Japanese: {s!r}")
    return out


def parse_notes(text: str, count: int) -> list[str]:
    notes = extract_json(text).get("notes")
    if not isinstance(notes, list) or len(notes) != count:
        raise ValueError("wrong number of translated notes")
    out = [clean(n) for n in notes]
    if not all(has_japanese(n) for n in out):
        raise ValueError("a translated note is not Japanese")
    return out


def has_japanese(s: str) -> bool:
    return bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", s))


# ---------------------------------------------------------------- windows and plan


def split_windows(n: int, cuts: list[int], target: int, minimum: int) -> list[tuple[int, int]]:
    """Half-open sample ranges covering [0, n): first split at `cuts` (hard scene changes),
    then every shot into equal parts of about `target` samples. A shot shorter than
    `minimum` is not kept on its own — it joins the shot before it (or after, at the start)."""
    edges = [0]
    for c in sorted(set(cuts)):
        if c - edges[-1] >= minimum and n - c >= minimum:
            edges.append(c)
    edges.append(n)
    out: list[tuple[int, int]] = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        parts = max(1, round((b - a) / target))
        for i in range(parts):
            out.append((a + (b - a) * i // parts, a + (b - a) * (i + 1) // parts))
    return [w for w in out if w[1] > w[0]]


def clock(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 60}:{s % 60:02d}"


def observation_log(observations: list[dict], times: list[tuple[float, float]]) -> str:
    lines = []
    for i, (o, (a, b)) in enumerate(zip(observations, times, strict=True)):
        change = f" Result: {o['change']}" if o["change"] else ""
        idle = "" if o["working"] else "(idle) "
        lines.append(f"[{i + 1}] {clock(a)}-{clock(b)} {idle}{o['action']}{change}")
    return "\n".join(lines)


def repair_plan(raw: object, count: int, max_steps: int) -> list[tuple[int, int, str]]:
    """Turn the model's plan into contiguous, ordered, non-overlapping window ranges.

    raw: the reply's "steps" — objects with 1-based inclusive `first`/`last` and `what`.
    Returns [(first, last_exclusive, what)] 0-based, covering [0, count). Only the *first*
    window of each step is trusted (a step runs until the next one starts), so gaps and
    overlaps in the reply cannot break the output. Entries that are not usable, start out
    of range or do not move forward are dropped; the first step always starts at window 0.
    Raises ValueError when nothing usable is left.
    """
    if not isinstance(raw, list):
        raise ValueError("plan has no list of steps")
    starts: list[tuple[int, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        first = item.get("first")
        if isinstance(first, str) and first.strip().isdigit():
            first = int(first)
        if not isinstance(first, int) or isinstance(first, bool) or not (1 <= first <= count):
            continue
        if starts and first - 1 <= starts[-1][0]:
            continue
        starts.append((first - 1, clean(item.get("what"))))
    if not starts:
        raise ValueError("plan has no usable step")
    starts[0] = (0, starts[0][1])
    starts = starts[:max_steps]
    ends = [s for s, _ in starts[1:]] + [count]
    return [(a, b, what) for (a, what), b in zip(starts, ends, strict=True)]


def merge_idle_steps(
    plan: list[tuple[int, int, str]], working: list[bool], min_windows: int = 1
) -> list[tuple[int, int, str]]:
    """Fold steps in which nothing is being done into a neighbour.

    A step whose windows are all idle (the observation said the hands only rest, point or are
    away), or that has fewer than `min_windows` windows, joins the step before it; at the very
    start it joins the step after it. The result still covers the same windows, in order.
    If every step would disappear, the plan becomes a single step.
    """
    out: list[tuple[int, int, str]] = []
    pending_start: int | None = None  # idle windows at the start, waiting for the first real step
    for a, b, what in plan:
        if any(working[a:b]) and (b - a) >= min_windows:
            out.append((a if pending_start is None else pending_start, b, what))
            pending_start = None
        elif out:
            pa, _, pw = out[-1]
            out[-1] = (pa, b, pw)
        elif pending_start is None:
            pending_start = a
    if not out:
        return [(plan[0][0], plan[-1][1], plan[0][2])]
    return out


def outline(whats: list[str], current: int) -> str:
    return "\n".join(
        f"{'>>' if i == current else '  '} {i + 1}. {w or '(no description)'}" for i, w in enumerate(whats)
    )


def english_manual_json(task: str, steps: list[dict]) -> str:
    doc = {
        "task": task,
        "steps": [{k: s[k] for k in ("title", "instruction", "tools", "check")} for s in steps],
    }
    return json.dumps(doc, ensure_ascii=False, indent=1)


def glossary(english: dict, japanese: dict) -> str:
    """Tool names of the manual as "english = 日本語" pairs, for the notes translation."""
    pairs: dict[str, str] = {}
    for en, ja in zip(english["steps"], japanese["steps"], strict=True):
        for a, b in zip(en["tools"], ja["tools"], strict=True):
            pairs.setdefault(a.lower(), b)
    return "; ".join(f"{a} = {b}" for a, b in pairs.items()) or "(none)"
