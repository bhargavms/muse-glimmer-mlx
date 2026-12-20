#!/usr/bin/env python3
"""Continue oQ5e production-readiness: text, image, KV headroom, vs oQ6e."""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

import mlx.core as mx
from mlx_vlm import generate, load
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(os.environ.get("MUSE_MODELS_DIR", str(Path.home() / "Models")))
OQ5E = MODELS / "Muse-Glimmer-1.5-30B-oQ5e"
OQ6E = MODELS / "Muse-Glimmer-1.5-30B-oQ6e"
OUT = ROOT / "results" / "oq5e_continue_results.json"
IMAGE = ROOT / "assets" / "hello_mlx_42.png"

TEXT_PROMPT = "Explain in three short sentences why the sky appears blue during the day."
IMAGE_PROMPT = "What text is written in this image, and what shapes and colors do you see? Answer concisely."
JSON_PROMPT = (
    "Return only valid JSON with keys city, country, and population_millions "
    "for Tokyo. No markdown."
)


def make_image() -> None:
    img = Image.new("RGB", (896, 640), "white")
    draw = ImageDraw.Draw(img)
    draw.ellipse((80, 180, 320, 420), fill="red")
    draw.rectangle((520, 180, 780, 440), fill="blue")
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 64)
    except Exception:
        font = ImageFont.load_default()
    draw.text((180, 40), "HELLO MLX 42", fill="black", font=font)
    img.save(IMAGE)


def tokenizer_of(processor):
    return getattr(processor, "tokenizer", processor)


def render(processor, content, image=False):
    tok = tokenizer_of(processor)
    messages = [{"role": "user", "content": content}]
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, reasoning_effort="low"
    )


def n_tokens(processor, prompt: str) -> int:
    tok = tokenizer_of(processor)
    ids = tok.encode(prompt)
    return len(ids)


def long_prompt(processor, target_tokens: int) -> str:
    unit = (
        "Apple Silicon inference notes: keep the vision tower in BF16, use greedy decoding, "
        "and measure peak memory after a short warmup. "
    )
    text = unit
    while True:
        prompt = render(processor, [{"type": "text", "text": text + " Summarize the notes in one sentence."}])
        n = n_tokens(processor, prompt)
        if n >= target_tokens:
            return prompt
        text += unit * 8


def run_generate(model, processor, prompt, image=None, max_tokens=160, kv_bits=None):
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    kwargs = dict(max_tokens=max_tokens, temperature=0.0)
    if kv_bits is not None:
        kwargs["kv_bits"] = kv_bits
    result = generate(model, processor, prompt, image=image, verbose=False, **kwargs)
    elapsed = time.perf_counter() - t0
    return {
        "text": result.text,
        "prompt_tokens": result.prompt_tokens,
        "generation_tokens": result.generation_tokens,
        "prompt_tps": round(result.prompt_tps, 2),
        "generation_tps": round(result.generation_tps, 2),
        "peak_memory_gb": round(result.peak_memory, 2),
        "elapsed_s": round(elapsed, 2),
        "finish_reason": result.finish_reason,
        "kv_bits": kv_bits,
    }


def unload(model, processor):
    del model
    del processor
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()


def bench_model(path: Path, include_kv: bool) -> dict:
    print(f"\n=== LOAD {path.name} ===", flush=True)
    t0 = time.perf_counter()
    model, processor = load(str(path), trust_remote_code=False)
    load_s = round(time.perf_counter() - t0, 2)
    print(f"loaded in {load_s}s", flush=True)

    # warmup
    warm = render(processor, [{"type": "text", "text": "Say hi in one word."}])
    run_generate(model, processor, warm, max_tokens=8)

    text_prompt = render(processor, [{"type": "text", "text": TEXT_PROMPT}])
    print("text...", flush=True)
    text = run_generate(model, processor, text_prompt, max_tokens=160)
    print(json.dumps({k: text[k] for k in text if k != "text"}), flush=True)
    print(text["text"][:400], flush=True)

    image_prompt = render(
        processor,
        [{"type": "image"}, {"type": "text", "text": IMAGE_PROMPT}],
        image=True,
    )
    print("image...", flush=True)
    image = run_generate(model, processor, image_prompt, image=[str(IMAGE)], max_tokens=160)
    print(json.dumps({k: image[k] for k in image if k != "text"}), flush=True)
    print(image["text"][:400], flush=True)

    json_prompt = render(processor, [{"type": "text", "text": JSON_PROMPT}])
    print("json...", flush=True)
    js = run_generate(model, processor, json_prompt, max_tokens=80)
    print(js["text"][:400], flush=True)

    kv = {}
    if include_kv:
        for target in (4096, 8192):
            prompt = long_prompt(processor, target)
            print(f"kv fp16 ~{target} tokens (actual {n_tokens(processor, prompt)})...", flush=True)
            kv[f"fp16_{target}"] = run_generate(
                model, processor, prompt, max_tokens=32, kv_bits=None
            )
            print(json.dumps({k: kv[f"fp16_{target}"][k] for k in kv[f"fp16_{target}"] if k != "text"}), flush=True)
            print(f"kv 8bit ~{target}...", flush=True)
            kv[f"q8_{target}"] = run_generate(
                model, processor, prompt, max_tokens=32, kv_bits=8
            )
            print(json.dumps({k: kv[f"q8_{target}"][k] for k in kv[f"q8_{target}"] if k != "text"}), flush=True)

    unload(model, processor)
    return {
        "path": path.name,
        "load_s": load_s,
        "text": text,
        "image": image,
        "json": js,
        "kv": kv,
    }


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    IMAGE.parent.mkdir(parents=True, exist_ok=True)
    make_image()
    results = {
        "oq5e": bench_model(OQ5E, include_kv=True),
        "oq6e": bench_model(OQ6E, include_kv=False),
    }
    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nWROTE {OUT}", flush=True)


if __name__ == "__main__":
    main()
