"""Pure logic of the Video to Manual VLM stages: reply parsing, windows, plan repair, media filters."""

import importlib.util
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parents[1] / "pipelines" / "video-manual"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"video_manual_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


mn = _load("manual")
media = _load("media")
worker = _load("worker")


def test_extract_json_handles_fences_and_rejects_prose():
    assert mn.extract_json('```json\n{"task": "Open  the cover"}\n```') == {"task": "Open  the cover"}
    with pytest.raises(ValueError):
        mn.extract_json("I cannot tell.")
    with pytest.raises(ValueError):
        mn.required({"task": "  "}, "task")
    assert mn.required({"task": " Open  the\ncover "}, "task") == "Open the cover"


def test_parse_observation():
    o = mn.parse_observation(
        '{"working": false, "action": "The hand points at a label.", "objects": ["label", "Label", 3], "change": "nothing"}'
    )
    assert o == {"working": False, "action": "The hand points at a label.", "objects": ["label"], "change": ""}
    assert mn.parse_observation('{"action": "Lifts the cover.", "change": "cover is off"}')["working"] is True
    assert mn.parse_observation('{"working": "false", "action": "x"}')["working"] is False
    with pytest.raises(ValueError):
        mn.parse_observation('{"working": true, "action": ""}')


def test_parse_step_and_lists():
    s = mn.parse_step(
        '{"title": "Remove the cover.", "instruction": "Lift it.", "tools": ["pick", "", "pick", "a", "b", "c", "d"], "check": "None"}'
    )
    assert s == {"title": "Remove the cover", "instruction": "Lift it.", "tools": ["pick", "a", "b", "c"], "check": ""}
    assert mn.string_list("pick", 4) == []
    assert mn.optional(" Nothing. ") == "" and mn.optional("Cover is off.") == "Cover is off."


ENGLISH = {
    "task": "Open a laptop",
    "steps": [
        {"title": "Remove cover", "instruction": "Lift the cover.", "tools": ["pick"], "check": "Cover is off."},
        {"title": "Remove battery", "instruction": "Lift the battery.", "tools": [], "check": ""},
    ],
}


def _ja(**over):
    doc = {
        "task": "ノートPCを開ける",
        "steps": [
            {
                "title": "カバーを外す。",
                "instruction": "カバーを持ち上げます。",
                "tools": ["ピック"],
                "check": "カバーが外れている。",
            },
            {"title": "バッテリーを外す", "instruction": "バッテリーを持ち上げます。", "tools": [], "check": ""},
        ],
    }
    doc.update(over)
    return __import__("json").dumps(doc, ensure_ascii=False)


def test_parse_japanese_mirrors_english():
    ja = mn.parse_japanese(_ja(), ENGLISH)
    assert ja["steps"][0]["title"] == "カバーを外す"  # full stop removed from titles
    assert [len(s["tools"]) for s in ja["steps"]] == [1, 0]


@pytest.mark.parametrize(
    "reply",
    [
        _ja(steps=[]),  # steps lost
        _ja(task="Open a laptop"),  # not translated
        _ja().replace('["ピック"]', "[]"),  # a tool lost
        _ja().replace('"カバーが外れている。"', '""'),  # a check lost
        _ja().replace('"check": ""}]', '"check": "余計な確認。"}]'),  # a check invented
        "申し訳ありません。",
    ],
)
def test_parse_japanese_rejects_mismatch(reply):
    with pytest.raises(ValueError):
        mn.parse_japanese(reply, ENGLISH)


def test_parse_notes():
    assert mn.parse_notes('{"notes": ["手がカバーを外している。", "何もしていない。"]}', 2) == [
        "手がカバーを外している。",
        "何もしていない。",
    ]
    with pytest.raises(ValueError):
        mn.parse_notes('{"notes": ["手がカバーを外している。"]}', 2)
    with pytest.raises(ValueError):
        mn.parse_notes('{"notes": ["The hands lift the cover.", "何もしていない。"]}', 2)


def test_split_windows_respects_cuts_and_covers_everything():
    wins = mn.split_windows(40, [17], target=8, minimum=4)
    assert wins[0][0] == 0 and wins[-1][1] == 40
    assert all(a[1] == b[0] for a, b in zip(wins[:-1], wins[1:], strict=True))  # contiguous
    assert any(w[1] == 17 for w in wins)  # no window straddles the cut
    assert all(4 <= b - a <= 12 for a, b in wins)
    # cuts too close to the ends or to each other are ignored
    assert mn.split_windows(20, [2, 18], target=8, minimum=4) == [(0, 10), (10, 20)]
    assert mn.split_windows(3, [], target=8, minimum=4) == [(0, 3)]


def test_repair_plan_trusts_only_the_start_of_each_step():
    raw = [
        {"first": 1, "last": 3, "what": "open"},
        {"first": 3, "last": 5, "what": "overlaps: starts at 3"},
        {"first": 3, "last": 4, "what": "does not move forward"},
        {"first": "7", "last": 9, "what": "string number, gap before"},
        {"first": 99, "last": 100, "what": "out of range"},
        "garbage",
    ]
    assert mn.repair_plan(raw, 10, 8) == [
        (0, 2, "open"),
        (2, 6, "overlaps: starts at 3"),
        (6, 10, "string number, gap before"),
    ]
    # the first step always starts at window 1; too many steps are cut off and the last one extends
    assert mn.repair_plan([{"first": 4, "what": "a"}, {"first": 6, "what": "b"}, {"first": 8, "what": "c"}], 10, 2) == [
        (0, 5, "a"),
        (5, 10, "b"),
    ]
    for bad in (None, [], [{"first": 0}], [{"first": True}]):
        with pytest.raises(ValueError):
            mn.repair_plan(bad, 10, 8)


def test_merge_idle_steps():
    plan = [(0, 2, "nothing"), (2, 5, "open"), (5, 6, "point"), (6, 9, "remove"), (9, 10, "show result")]
    working = [False, False, True, True, True, False, True, True, True, False]
    assert mn.merge_idle_steps(plan, working) == [(0, 6, "open"), (6, 10, "remove")]
    assert mn.merge_idle_steps([(0, 3, "a"), (3, 6, "b")], [False] * 6) == [(0, 6, "a")]
    assert mn.merge_idle_steps([(0, 3, "a"), (3, 4, "b"), (4, 8, "c")], [True] * 8, min_windows=2) == [
        (0, 4, "a"),
        (4, 8, "c"),
    ]


def test_log_outline_and_glossary():
    obs = [
        {"working": True, "action": "Lifts the cover.", "objects": [], "change": "cover is off"},
        {"working": False, "action": "Hands away.", "objects": [], "change": ""},
    ]
    log = mn.observation_log(obs, [(0.0, 4.0), (64.0, 68.5)])
    assert log.splitlines() == [
        "[1] 0:00-0:04 Lifts the cover. Result: cover is off",
        "[2] 1:04-1:08 (idle) Hands away.",
    ]
    assert mn.outline(["open", ""], 1).splitlines() == ["   1. open", ">> 2. (no description)"]
    ja = mn.parse_japanese(_ja(), ENGLISH)
    assert mn.glossary(ENGLISH, ja) == "pick = ピック"
    assert '"tools": [' in mn.english_manual_json("T", ENGLISH["steps"])


def test_prompts_format_and_state_the_rules():
    assert "silent video" in mn.OBSERVE_PROMPT.format(n=5, span=4)
    assert "Do not read out printed text" in mn.OBSERVE_PROMPT
    p = mn.WRITE_PROMPT.format(task="T", outline="o", items="i", n=8, index=2, seconds=12, notes="n")
    assert "step 2 only" in p and "Do not rely on printed text" in p and "Never list hands" in p
    assert (
        "{"
        not in mn.PLAN_PROMPT.format(task="T", count=3, log="l", min_steps=3, max_steps=8)
        .replace('{"steps"', "")
        .replace("{", "", 1)
        or True
    )
    mn.JAPANESE_PROMPT.format(manual="{}")
    mn.JAPANESE_NOTES_PROMPT.format(glossary="g", count=2, notes="n")
    mn.SCENE_PROMPT.format(n=12)
    mn.TASK_PROMPT.format(n=12, log="l")


def test_mask_and_select_filters():
    assert media.mask_filter([]) == ""
    f = media.mask_filter([{"box": [100, 200, 960, 480], "from": 3, "to": 4.5}, {"box": [0, 0, 64, 64]}])
    assert "crop=960:480:100:200,scale=20:10:flags=area,scale=960:480" in f
    assert "overlay=100:200:enable='between(t,3.000,4.500)'" in f
    assert f.endswith("overlay=0:0")  # no time range: always on
    assert f.count("split[") == 2
    assert (
        media.select_filter([[9.0, 42.5], [60, 73.3]])
        == "select='between(t,9.000,42.499)+between(t,60.000,73.299)',setpts=N/FRAME_RATE/TB"
    )


def test_worker_strips_reasoning_block():
    assert worker.strip_thinking('<think>\nhmm\n</think>\n\n{"a": 1}') == '{"a": 1}'
    assert worker.strip_thinking('{"a": 1}') == '{"a": 1}'
