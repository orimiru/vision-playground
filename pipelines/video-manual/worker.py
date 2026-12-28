"""VLM worker for Video to Manual — runs in the isolated uv project next to this file.

    uv run --project pipelines/video-manual python pipelines/video-manual/worker.py job.json result.json

It is started by pipeline.py (which holds the machine-wide GPU lock) and must not be run
on the GPU by hand. It loads the vision-language model once, writes a task title and one
title + instruction per step (English and Japanese) from the frames listed in the job, and
records every raw reply plus its own peak VRAM, because the pipeline runner can only
measure torch memory in the parent process.

Job:    {"model": {"name", "revision", "quant"}, "taskImages": [path], "steps": [{"index", "images": [path]}]}
Result: {"task": {"en","ja"}, "steps": [{"title": {...}, "instruction": {...}}], "replies": [...],
         "peakVramMb", "loadSec", "generateSec"}

Only the prompt templates and `parse_json_reply` are imported elsewhere (tests); torch and
transformers are imported lazily so this file can be imported without them.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

TASK_PROMPT = """These {n} images are frames, in time order, spread over one video that shows a person carrying out a task.
What task does the whole video show? Answer with a short manual title (at most 8 words in English).
Describe only what is visible. Do not mention brand names.
Reply with JSON only:
{{"task_en": "<title in English>", "task_ja": "<the same title in natural Japanese>"}}"""

STEP_PROMPT = """You are writing a step-by-step work instruction from a video of this task: "{task}".
The video was split into {total} steps. These {n} images are frames, in time order, from step {index} only.
{previous}Write what the worker does in THIS step.
Rules:
- Describe only what is visible in these frames. Do not guess quantities, times or temperatures unless they are written in the frames.
- title: a short label for the step (English: at most 6 words; Japanese: at most 15 characters).
- instruction: exactly one sentence telling the worker what to do (English: imperative; Japanese: polite, ending with 「〜します。」).
- If the activity looks like an earlier step, say what is different now (which part, tool, direction or stage).
- The Japanese must say the same thing as the English, in natural Japanese as used in work manuals.
- Do not mention brand names.
Reply with JSON only:
{{"title_en": "...", "instruction_en": "...", "title_ja": "...", "instruction_ja": "..."}}"""


def parse_json_reply(text: str, keys: tuple[str, ...]) -> dict[str, str]:
    """Extract the JSON object from a model reply; every key must be a non-empty string."""
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"no JSON object in model reply: {text!r}")
    obj = json.loads(m.group(0))
    out = {}
    for k in keys:
        v = obj.get(k)
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"model reply lacks '{k}': {text!r}")
        out[k] = " ".join(v.split())
    return out


def step_prompt(*, task: str, total: int, n: int, index: int, previous: list[str]) -> str:
    prev = ""
    if previous:
        listed = "; ".join(f"{i + 1}. {t}" for i, t in enumerate(previous))
        prev = f"Earlier steps, already written (do not repeat them): {listed}.\n"
    return STEP_PROMPT.format(task=task, total=total, n=n, index=index, previous=prev)


def load_model(spec: dict):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    kw: dict = {"revision": spec["revision"], "dtype": torch.bfloat16, "device_map": {"": 0}}
    if spec["quant"] == "nf4":
        from transformers import BitsAndBytesConfig

        # 4-bit NF4 for the language model; the vision encoder stays in BF16.
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["visual"],
        )
    elif spec["quant"] != "bf16":
        raise ValueError(f"unknown quant {spec['quant']!r}")
    processor = AutoProcessor.from_pretrained(spec["name"], revision=spec["revision"])
    model = AutoModelForImageTextToText.from_pretrained(spec["name"], **kw).eval()
    return processor, model


def main(job_path: str, result_path: str) -> None:
    import torch
    from PIL import Image

    job = json.loads(Path(job_path).read_text())
    t0 = time.perf_counter()
    processor, model = load_model(job["model"])
    load_sec = time.perf_counter() - t0
    replies: list[dict] = []

    @torch.inference_mode()
    def ask(paths: list[str], prompt: str, keys: tuple[str, ...], max_new_tokens: int) -> dict[str, str]:
        content = [{"type": "image", "image": Image.open(p).convert("RGB")} for p in paths]
        content.append({"type": "text", "text": prompt})
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)  # greedy: reproducible
        text = processor.batch_decode(ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0]
        replies.append({"prompt": prompt, "images": [Path(p).name for p in paths], "reply": text})
        return parse_json_reply(text, keys)

    t1 = time.perf_counter()
    r = ask(job["taskImages"], TASK_PROMPT.format(n=len(job["taskImages"])), ("task_en", "task_ja"), 120)
    task = {"en": r["task_en"], "ja": r["task_ja"]}
    steps, titles = [], []
    for s in job["steps"]:
        prompt = step_prompt(
            task=task["en"], total=len(job["steps"]), n=len(s["images"]), index=s["index"], previous=titles
        )
        r = ask(s["images"], prompt, ("title_en", "instruction_en", "title_ja", "instruction_ja"), 320)
        titles.append(r["title_en"])
        steps.append(
            {
                "title": {"en": r["title_en"], "ja": r["title_ja"]},
                "instruction": {"en": r["instruction_en"], "ja": r["instruction_ja"]},
            }
        )
    result = {
        "task": task,
        "steps": steps,
        "replies": replies,
        "peakVramMb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "peakVramReservedMb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        "loadSec": round(load_sec, 1),
        "generateSec": round(time.perf_counter() - t1, 1),
        "device": torch.cuda.get_device_name(0),
    }
    Path(result_path).write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
