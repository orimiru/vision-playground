"""VLM worker for Video to Manual — runs in the isolated uv project next to this file.

    uv run --project pipelines/video-manual python pipelines/video-manual/worker.py

It is started by adapter.Vlm (the pipeline holds the machine-wide GPU lock) and must not be
run on the GPU by hand. It is deliberately dumb: it loads one vision-language model and
answers requests, one JSON object per line on stdin, one JSON object per line on the
protocol pipe (the original stdout; everything libraries print goes to stderr):

    → {"op": "load", "model": {"name", "revision", "quant"}}        ← {"ok": true, "loadSec", "device": "cuda"}
    → {"op": "ask", "images": [path], "prompt": str, "max_new_tokens": int}   ← {"text": str, "sec": float}
    → {"op": "stats"}                                               ← {"peakVramMb", "peakVramReservedMb"}
    → {"op": "quit"}

All prompts, parsing and decisions live in manual.py / pipeline.py, so they can be tested
without a GPU. Decoding is greedy, so the same request gives the same reply.
"""

from __future__ import annotations

import json
import os
import sys
import time

# Sub-modules that stay in BF16 when the language model is quantised (names differ between model families).
VISION_MODULES = ["visual", "vision_tower", "vision_model", "multi_modal_projector", "lm_head"]


def strip_thinking(text: str) -> str:
    """Drop a leading <think>…</think> block (models with a reasoning mode)."""
    return text.split("</think>", 1)[1].lstrip() if "</think>" in text else text


def load_model(spec: dict):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    kw: dict = {"revision": spec["revision"], "dtype": torch.bfloat16, "device_map": {"": 0}}
    if spec["quant"] in ("nf4", "int8"):
        from transformers import BitsAndBytesConfig

        # Quantise the language model only; the vision encoder stays in BF16.
        if spec["quant"] == "nf4":
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=VISION_MODULES,
            )
        else:
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=VISION_MODULES)
    elif spec["quant"] != "bf16":
        raise ValueError(f"unknown quant {spec['quant']!r}")
    processor = AutoProcessor.from_pretrained(spec["name"], revision=spec["revision"])
    model = AutoModelForImageTextToText.from_pretrained(spec["name"], **kw).eval()
    return processor, model


def main() -> None:
    # Keep the protocol channel clean: libraries may print to stdout.
    proto = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)

    def reply(obj: dict) -> None:
        proto.write(json.dumps(obj, ensure_ascii=False) + "\n")
        proto.flush()

    import torch
    from PIL import Image

    processor = model = None
    spec: dict = {}
    for line in sys.stdin:
        req = json.loads(line)
        op = req.get("op")
        try:
            if op == "load":
                t0 = time.perf_counter()
                spec = req["model"]
                processor, model = load_model(spec)
                reply({"ok": True, "loadSec": round(time.perf_counter() - t0, 1), "device": str(model.device.type)})
            elif op == "ask":
                t0 = time.perf_counter()
                content = [{"type": "image", "image": Image.open(p).convert("RGB")} for p in req["images"]]
                content.append({"type": "text", "text": req["prompt"]})
                with torch.inference_mode():
                    inputs = processor.apply_chat_template(
                        [{"role": "user", "content": content}],
                        tokenize=True,
                        add_generation_prompt=True,
                        return_dict=True,
                        return_tensors="pt",
                        enable_thinking=bool(spec.get("thinking", False)),
                    ).to(model.device)
                    ids = model.generate(**inputs, max_new_tokens=req["max_new_tokens"], do_sample=False)
                text = processor.batch_decode(ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0]
                reply(
                    {
                        "text": strip_thinking(text),
                        "sec": round(time.perf_counter() - t0, 2),
                        "promptTokens": int(inputs["input_ids"].shape[1]),
                    }
                )
            elif op == "stats":
                reply(
                    {
                        "peakVramMb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                        "peakVramReservedMb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
                    }
                )
            elif op == "quit":
                break
            else:
                reply({"error": f"unknown op {op!r}"})
        except Exception as e:  # report and keep serving; the parent decides what to do
            reply({"error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
