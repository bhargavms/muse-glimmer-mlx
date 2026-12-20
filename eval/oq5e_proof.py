#!/usr/bin/env python3
"""oQ5e proof and usability evals that fit a 48 GB Mac.

BF16 weights are ~55-60 GB and are not loaded. Fidelity is WikiText / code
perplexity plus teacher-forced agreement and KL against oQ6e.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from datasets import load_dataset
from mlx_vlm import generate, load
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(os.environ.get("MUSE_MODELS_DIR", str(Path.home() / "Models")))
BENCH = ROOT / "results"
ASSETS = ROOT / "assets"
OQ5E = MODELS / "Muse-Glimmer-1.5-30B-oQ5e"
OQ6E = MODELS / "Muse-Glimmer-1.5-30B-oQ6e"
OUT = BENCH / "oq5e_proof_results.json"
WIKI_TOKENS = 8192
CODE_TOKENS = 2048
WINDOW = 1024

CODE_TEXT = '''
def merge_sorted(left, right):
    i = j = 0
    out = []
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out

class TokenBucket:
    def __init__(self, rate, burst):
        self.rate = float(rate)
        self.burst = float(burst)
        self.tokens = float(burst)
        self.updated = 0.0

    def allow(self, now, cost=1.0):
        elapsed = max(0.0, now - self.updated)
        self.tokens = min(self.burst, self.tokens + elapsed * self.rate)
        self.updated = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False

def parse_query(qs):
    result = {}
    if not qs:
        return result
    for part in qs.split("&"):
        if not part:
            continue
        if "=" in part:
            key, value = part.split("=", 1)
        else:
            key, value = part, ""
        result[key] = value
    return result
'''

WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                    },
                },
                "required": ["city"],
            },
        },
    }
]

CALC_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two integers and return the sum.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
            },
        },
    }
]

SEARCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search local documentation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                    "version": {
                        "type": "string",
                        "description": "Version string that must stay a string, e.g. 3.13",
                    },
                },
                "required": ["query", "version"],
            },
        },
    }
]

INVOKE_RE = re.compile(
    r'<atem:invoke name="([^"]+)">(.*?)</atem:invoke>', re.S
)
PARAM_RE = re.compile(
    r'<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', re.S
)


def tokenizer_of(processor):
    return getattr(processor, "tokenizer", processor)


def font(size: int):
    for path in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def save_results(results: dict) -> None:
    OUT.write_text(json.dumps(results, indent=2))


def load_results() -> dict:
    if OUT.exists():
        return json.loads(OUT.read_text())
    return {
        "notes": {
            "bf16_loaded": False,
            "bf16_reason": "BF16 checkpoint is ~55-60 GB and does not fit in 48 GB unified memory",
            "reasoning_effort": "low",
            "temperature": 0.0,
            "trust_remote_code": False,
        }
    }


def unload(model, processor) -> None:
    del model
    del processor
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()


def encode_text(processor, text: str) -> list[int]:
    tok = tokenizer_of(processor)
    ids = tok.encode(text)
    bos = getattr(tok, "bos_token_id", None)
    if ids and bos is not None and ids[0] == bos:
        ids = ids[1:]
    return ids


def wiki_text() -> str:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    return "\n".join(row["text"] for row in ds if row["text"].strip())


def collect_logits(model, ids: list[int], window: int = WINDOW):
    logit_chunks = []
    targets = []
    nlls = []
    top1 = []
    for start in range(0, len(ids) - 1, window):
        chunk = ids[start : start + window + 1]
        if len(chunk) < 2:
            break
        inp = mx.array([chunk[:-1]])
        logits = model(inp).logits[0].astype(mx.float32)
        mx.eval(logits)
        log_z = mx.logsumexp(logits, axis=-1)
        gold = mx.array(chunk[1:])
        token_logits = logits[mx.arange(logits.shape[0]), gold]
        nll = log_z - token_logits
        pred = mx.argmax(logits, axis=-1)
        mx.eval(nll, pred)
        logit_chunks.append(np.array(logits.astype(mx.float16)))
        targets.extend(chunk[1:])
        nlls.extend(np.array(nll).tolist())
        top1.extend(np.array(pred).tolist())
        print(
            f"  window {start}:{start + len(chunk) - 1} nll={float(np.mean(np.array(nll))):.4f}",
            flush=True,
        )
    logits_np = np.concatenate(logit_chunks, axis=0)
    return {
        "logits": logits_np,
        "targets": np.array(targets, dtype=np.int32),
        "nll": np.array(nlls, dtype=np.float32),
        "top1": np.array(top1, dtype=np.int32),
    }


def summarize_nll(pack: dict) -> dict:
    mean_nll = float(pack["nll"].mean())
    top1_acc = float((pack["top1"] == pack["targets"]).mean())
    return {
        "tokens": int(pack["nll"].shape[0]),
        "mean_nll": round(mean_nll, 5),
        "perplexity": round(float(np.exp(mean_nll)), 4),
        "top1_vs_gold": round(top1_acc, 5),
    }


def compare_to_ref(ref: dict, hyp: dict) -> dict:
    n = min(len(ref["nll"]), len(hyp["nll"]))
    kls = []
    agrees = []
    chunk = 256
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        ref_logits = mx.array(ref["logits"][start:end].astype(np.float32))
        hyp_logits = mx.array(hyp["logits"][start:end].astype(np.float32))
        ref_log = ref_logits - mx.logsumexp(ref_logits, axis=-1, keepdims=True)
        hyp_log = hyp_logits - mx.logsumexp(hyp_logits, axis=-1, keepdims=True)
        kl = mx.sum(mx.exp(ref_log) * (ref_log - hyp_log), axis=-1)
        agree = mx.argmax(ref_logits, axis=-1) == mx.argmax(hyp_logits, axis=-1)
        mx.eval(kl, agree)
        kls.append(np.array(kl))
        agrees.append(np.array(agree))
        print(f"  compare {start}:{end}", flush=True)
    kl_all = np.concatenate(kls)
    agree_all = np.concatenate(agrees)
    return {
        "tokens": n,
        "top1_agreement": round(float(agree_all.mean()), 5),
        "mean_kl_nats": round(float(kl_all.mean()), 6),
        "median_kl_nats": round(float(np.median(kl_all)), 6),
    }


def run_fidelity_one(path: Path, wiki_ids_cache: dict) -> dict:
    print(f"\n=== FIDELITY LOAD {path.name} ===", flush=True)
    t0 = time.perf_counter()
    model, processor = load(str(path), trust_remote_code=False)
    print(f"loaded in {time.perf_counter() - t0:.1f}s", flush=True)
    if "wiki" not in wiki_ids_cache:
        wiki_ids_cache["wiki"] = encode_text(processor, wiki_text())[: WIKI_TOKENS + 1]
        code = (CODE_TEXT + "\n") * 20
        wiki_ids_cache["code"] = encode_text(processor, code)[: CODE_TOKENS + 1]
        print(
            f"wiki tokens {len(wiki_ids_cache['wiki'])} code tokens {len(wiki_ids_cache['code'])}",
            flush=True,
        )
    print("wiki logits...", flush=True)
    wiki = collect_logits(model, wiki_ids_cache["wiki"])
    print("code logits...", flush=True)
    code = collect_logits(model, wiki_ids_cache["code"])
    np.savez(
        BENCH / f"{path.name}_fidelity.npz",
        wiki_logits=wiki["logits"],
        wiki_targets=wiki["targets"],
        wiki_nll=wiki["nll"],
        wiki_top1=wiki["top1"],
        code_logits=code["logits"],
        code_targets=code["targets"],
        code_nll=code["nll"],
        code_top1=code["top1"],
    )
    summary = {"wiki": summarize_nll(wiki), "code": summarize_nll(code)}
    print(json.dumps(summary, indent=2), flush=True)
    unload(model, processor)
    return summary


def load_pack(path: Path) -> dict:
    data = np.load(BENCH / f"{path.name}_fidelity.npz")
    return {
        "wiki": {
            "logits": data["wiki_logits"],
            "targets": data["wiki_targets"],
            "nll": data["wiki_nll"],
            "top1": data["wiki_top1"],
        },
        "code": {
            "logits": data["code_logits"],
            "targets": data["code_targets"],
            "nll": data["code_nll"],
            "top1": data["code_top1"],
        },
    }


def make_vision_images() -> dict[str, Path]:
    paths = {}

    ocr = Image.new("RGB", (980, 420), "white")
    draw = ImageDraw.Draw(ocr)
    draw.text((40, 40), "Invoice 1842", fill="black", font=font(48))
    draw.text((40, 130), "Customer: Ada Lovelace", fill="black", font=font(36))
    draw.text((40, 200), "Item: Analytical Engine notes", fill="black", font=font(36))
    draw.text((40, 270), "Total: $128.50", fill="black", font=font(36))
    paths["ocr"] = ASSETS / "vision_ocr.png"
    ocr.save(paths["ocr"])

    chart = Image.new("RGB", (900, 560), "white")
    draw = ImageDraw.Draw(chart)
    draw.text((40, 20), "Quarterly units sold", fill="black", font=font(36))
    bars = [("Q1", 40, "red"), ("Q2", 70, "green"), ("Q3", 55, "blue")]
    for i, (label, value, color) in enumerate(bars):
        x0 = 120 + i * 220
        y1 = 480
        y0 = y1 - value * 5
        draw.rectangle((x0, y0, x0 + 120, y1), fill=color)
        draw.text((x0 + 30, 495), label, fill="black", font=font(28))
        draw.text((x0 + 35, y0 - 36), str(value), fill="black", font=font(28))
    paths["chart"] = ASSETS / "vision_chart.png"
    chart.save(paths["chart"])

    ui = Image.new("RGB", (860, 420), "#f4f4f4")
    draw = ImageDraw.Draw(ui)
    draw.rectangle((80, 70, 780, 350), fill="white", outline="black", width=3)
    draw.text((120, 110), "Delete project?", fill="black", font=font(40))
    draw.text((120, 180), "This cannot be undone.", fill="black", font=font(28))
    draw.rectangle((120, 250, 280, 310), fill="#dddddd", outline="black")
    draw.text((155, 262), "Cancel", fill="black", font=font(28))
    draw.rectangle((520, 250, 700, 310), fill="#c0392b")
    draw.text((555, 262), "Delete", fill="white", font=font(28))
    paths["ui"] = ASSETS / "vision_ui.png"
    ui.save(paths["ui"])

    code = Image.new("RGB", (920, 420), "#1e1e1e")
    draw = ImageDraw.Draw(code)
    lines = [
        "def greet(name):",
        "    return f'hello {name}'",
        "",
        "print(greet('MLX'))",
    ]
    y = 40
    for line in lines:
        draw.text((40, y), line, fill="#d4d4d4", font=font(32))
        y += 70
    paths["code"] = ASSETS / "vision_code.png"
    code.save(paths["code"])
    return paths


def render_chat(processor, content, tools=None):
    tok = tokenizer_of(processor)
    kwargs = dict(
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="low",
    )
    if tools is not None:
        kwargs["tools"] = tools
    return tok.apply_chat_template([{"role": "user", "content": content}], **kwargs)


def run_generate(model, processor, prompt, image=None, max_tokens=256, kv_bits=None):
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    kwargs = dict(max_tokens=max_tokens, temperature=0.0)
    if kv_bits is not None:
        kwargs["kv_bits"] = kv_bits
    result = generate(
        model, processor, prompt, image=image, verbose=False, **kwargs
    )
    return {
        "text": result.text,
        "prompt_tokens": result.prompt_tokens,
        "generation_tokens": result.generation_tokens,
        "prompt_tps": round(result.prompt_tps, 2),
        "generation_tps": round(result.generation_tps, 2),
        "peak_memory_gb": round(result.peak_memory, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "finish_reason": result.finish_reason,
        "kv_bits": kv_bits,
    }


def parse_tool_calls(text: str) -> list[dict]:
    calls = []
    for name, body in INVOKE_RE.findall(text):
        params = {k: v.strip() for k, v in PARAM_RE.findall(body)}
        calls.append({"name": name, "arguments": params})
    return calls


def score_tool_case(case: dict, text: str) -> dict:
    calls = parse_tool_calls(text)
    expected = case.get("expect_call")
    if expected is None:
        ok = len(calls) == 0 and case["expect_substr"].lower() in text.lower()
        return {"pass": ok, "calls": calls, "reason": "no-tool" if ok else "unexpected tool or answer"}
    if not calls:
        return {"pass": False, "calls": calls, "reason": "no tool call parsed"}
    call = calls[0]
    if call["name"] != expected["name"]:
        return {"pass": False, "calls": calls, "reason": f"wrong tool {call['name']}"}
    for key, value in expected["arguments"].items():
        got = call["arguments"].get(key)
        if got != value:
            return {
                "pass": False,
                "calls": calls,
                "reason": f"arg {key}={got!r} expected {value!r}",
            }
    return {"pass": True, "calls": calls, "reason": "ok"}


def tool_cases():
    return [
        {
            "id": "weather_paris",
            "tools": WEATHER_TOOLS,
            "user": "What is the weather in Paris? Use celsius. Call the tool.",
            "expect_call": {
                "name": "get_weather",
                "arguments": {"city": "Paris", "unit": "celsius"},
            },
        },
        {
            "id": "add_integers",
            "tools": CALC_TOOLS,
            "user": "Use the add tool to add 19 and 23.",
            "expect_call": {"name": "add", "arguments": {"a": "19", "b": "23"}},
        },
        {
            "id": "string_version",
            "tools": SEARCH_TOOLS,
            "user": 'Search the docs for "pathlib" and keep version as the string 3.13. Use limit 5.',
            "expect_call": {
                "name": "search_docs",
                "arguments": {"query": "pathlib", "version": "3.13", "limit": "5"},
            },
        },
        {
            "id": "no_tool_needed",
            "tools": CALC_TOOLS,
            "user": "What is 2 + 2? Answer with just the number. Do not call any tool.",
            "expect_call": None,
            "expect_substr": "4",
        },
        {
            "id": "json_schema",
            "tools": None,
            "user": 'Return only valid JSON with keys city, country, and population_millions for Tokyo. No markdown.',
            "expect_call": None,
            "expect_substr": '"city"',
            "json_keys": ["city", "country", "population_millions"],
        },
    ]


def score_json_case(case: dict, text: str) -> dict:
    blob = text
    start = blob.find("{")
    end = blob.rfind("}")
    if start < 0 or end <= start:
        return {"pass": False, "reason": "no json object", "parsed": None}
    try:
        parsed = json.loads(blob[start : end + 1])
    except json.JSONDecodeError as exc:
        return {"pass": False, "reason": f"invalid json: {exc}", "parsed": None}
    missing = [k for k in case["json_keys"] if k not in parsed]
    if missing:
        return {"pass": False, "reason": f"missing {missing}", "parsed": parsed}
    return {"pass": True, "reason": "ok", "parsed": parsed}


VISION_CASES = [
    {
        "id": "ocr",
        "prompt": "Read the invoice. Return the invoice number, customer, and total.",
        "needles": ["1842", "Ada Lovelace", "128.50"],
    },
    {
        "id": "chart",
        "prompt": "Which quarter sold the most units, and how many did Q2 sell?",
        "needles": ["Q2", "70"],
    },
    {
        "id": "ui",
        "prompt": "What is this dialog asking, and what are the two button labels?",
        "needles": ["Delete", "Cancel"],
    },
    {
        "id": "code",
        "prompt": "What does this code print? Answer with the exact printed string.",
        "needles": ["hello MLX"],
    },
]


def n_tokens(processor, prompt: str) -> int:
    return len(tokenizer_of(processor).encode(prompt))


def long_prompt(processor, target_tokens: int) -> str:
    unit = (
        "Apple Silicon inference notes: keep the vision tower in BF16, use greedy decoding, "
        "and measure peak memory after a short warmup. "
    )
    text = unit
    while True:
        prompt = render_chat(
            processor,
            [{"type": "text", "text": text + " Summarize the notes in one sentence."}],
        )
        if n_tokens(processor, prompt) >= target_tokens:
            return prompt
        text += unit * 8


def run_usability(path: Path, vision_paths: dict[str, Path]) -> dict:
    print(f"\n=== USABILITY LOAD {path.name} ===", flush=True)
    model, processor = load(str(path), trust_remote_code=False)
    warm = render_chat(processor, [{"type": "text", "text": "Say hi in one word."}])
    run_generate(model, processor, warm, max_tokens=8)

    tools_out = []
    for case in tool_cases():
        print(f"tool {case['id']}...", flush=True)
        prompt = render_chat(
            processor,
            [{"type": "text", "text": case["user"]}],
            tools=case["tools"],
        )
        gen = run_generate(model, processor, prompt, max_tokens=384)
        if case.get("json_keys"):
            score = score_json_case(case, gen["text"])
        else:
            score = score_tool_case(case, gen["text"])
        row = {"id": case["id"], "score": score, "gen": {k: gen[k] for k in gen if k != "text"}, "text": gen["text"]}
        tools_out.append(row)
        print(json.dumps({"id": case["id"], "pass": score["pass"], "reason": score["reason"]}), flush=True)
        print(gen["text"][:500], flush=True)

    vision_out = []
    for case in VISION_CASES:
        print(f"vision {case['id']}...", flush=True)
        prompt = render_chat(
            processor,
            [{"type": "image"}, {"type": "text", "text": case["prompt"]}],
        )
        gen = run_generate(
            model,
            processor,
            prompt,
            image=[str(vision_paths[case["id"]])],
            max_tokens=256,
        )
        missing = [n for n in case["needles"] if n.lower() not in gen["text"].lower()]
        score = {"pass": not missing, "missing": missing}
        vision_out.append(
            {
                "id": case["id"],
                "score": score,
                "gen": {k: gen[k] for k in gen if k != "text"},
                "text": gen["text"],
            }
        )
        print(json.dumps({"id": case["id"], "pass": score["pass"], "missing": missing}), flush=True)
        print(gen["text"][:500], flush=True)

    unload(model, processor)
    return {
        "tools": tools_out,
        "tools_passed": sum(1 for r in tools_out if r["score"]["pass"]),
        "tools_total": len(tools_out),
        "vision": vision_out,
        "vision_passed": sum(1 for r in vision_out if r["score"]["pass"]),
        "vision_total": len(vision_out),
    }


def run_context(path: Path) -> dict:
    print(f"\n=== CONTEXT LOAD {path.name} ===", flush=True)
    model, processor = load(str(path), trust_remote_code=False)
    warm = render_chat(processor, [{"type": "text", "text": "Say hi in one word."}])
    run_generate(model, processor, warm, max_tokens=8)
    kv = {}
    for target in (16384, 32768):
        prompt = long_prompt(processor, target)
        actual = n_tokens(processor, prompt)
        for label, kv_bits in (("fp16", None), ("q8", 8)):
            key = f"{label}_{target}"
            print(f"kv {key} actual_tokens={actual}...", flush=True)
            try:
                kv[key] = run_generate(
                    model, processor, prompt, max_tokens=16, kv_bits=kv_bits
                )
                kv[key]["actual_prompt_tokens"] = actual
                print(
                    json.dumps({k: kv[key][k] for k in kv[key] if k != "text"}),
                    flush=True,
                )
            except Exception as exc:
                kv[key] = {"error": str(exc), "actual_prompt_tokens": actual}
                print(f"FAILED {key}: {exc}", flush=True)
                mx.clear_cache()
    unload(model, processor)
    return kv


def phase_fidelity(results: dict) -> dict:
    cache: dict = {}
    oq6e_pack = BENCH / f"{OQ6E.name}_fidelity.npz"
    if oq6e_pack.exists() and "oq6e_fidelity" in results:
        print(f"reusing {oq6e_pack}", flush=True)
    else:
        results["oq6e_fidelity"] = run_fidelity_one(OQ6E, cache)
        save_results(results)
    results["oq5e_fidelity"] = run_fidelity_one(OQ5E, cache)
    save_results(results)
    ref = load_pack(OQ6E)
    hyp = load_pack(OQ5E)
    print("comparing wiki...", flush=True)
    wiki_cmp = compare_to_ref(ref["wiki"], hyp["wiki"])
    print("comparing code...", flush=True)
    code_cmp = compare_to_ref(ref["code"], hyp["code"])
    results["oq5e_vs_oq6e"] = {"wiki": wiki_cmp, "code": code_cmp}
    print("COMPARE", json.dumps(results["oq5e_vs_oq6e"], indent=2), flush=True)
    save_results(results)
    return results


def phase_usability(results: dict) -> dict:
    vision_paths = make_vision_images()
    results["oq5e_usability"] = run_usability(OQ5E, vision_paths)
    save_results(results)
    results["oq6e_usability"] = run_usability(OQ6E, vision_paths)
    save_results(results)
    return results


def phase_context(results: dict) -> dict:
    results["oq5e_context"] = run_context(OQ5E)
    save_results(results)
    results["oq6e_context"] = run_context(OQ6E)
    save_results(results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=["fidelity", "usability", "context", "all"],
        default="all",
    )
    args = parser.parse_args()
    BENCH.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    results = load_results()
    if args.phase in ("fidelity", "all"):
        results = phase_fidelity(results)
    if args.phase in ("usability", "all"):
        results = phase_usability(results)
    if args.phase in ("context", "all"):
        results = phase_context(results)
    save_results(results)
    print(f"\nWROTE {OUT}", flush=True)


if __name__ == "__main__":
    main()
