#!/usr/bin/env python3
"""Deterministic (tau=0) evaluation for EXP-01.

Shared helpers used by exp01_runner.py (dry-run artifacts and final metrics)
and a standalone CLI that loads final checkpoints, runs greedy decoding
(top_p=1.0, top_k=0, temperature=0.0), computes arithmetic Exact Match and
token accuracy, exports samples_step0_and_final.json and exactly 10 real
validation failures in failures_10_real.json.
"""

import argparse
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_prep import (  # noqa: E402
    EOS_TOKEN,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    CharTokenizer,
    encode_arithmetic_example,
    load_tokenizer,
    tokenize_text_chunked,
)
from model import build_model, count_parameters  # noqa: E402

ARITH_PROMPTS = ["45 + 12 =", "128 + 64 =", "9 * 7 =", "2 + 2 =", "17 - 5 ="]
ARITH_CANARY = "2 + 2 ="
NL_PROMPTS = [
    "El cielo durante la tarde mostraba",
    "La teoría principal sostiene que",
    "El agua hierve a",
    "En un lugar de la Mancha",
    "Los resultados del experimento indican que",
]
NL_CANARY = "El agua hierve a"

FAILURE_CATEGORIES = [
    "arithmetic carry error",
    "repetition loop",
    "syntactic incoherence",
]


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def encode_arithmetic_dataset(rows, tokenizer):
    """Encode arithmetic rows into padded next-token tensors + labels."""
    encoded = []
    max_len = 0
    for row in rows:
        input_ids, labels, _ = encode_arithmetic_example(
            row["prompt"], row["target"], tokenizer
        )
        encoded.append((input_ids, labels))
        max_len = max(max_len, len(input_ids))
    inputs = torch.full(
        (len(encoded), max_len), tokenizer.pad_id, dtype=torch.long
    )
    labels = torch.full((len(encoded), max_len), -100, dtype=torch.long)
    for i, (ids, labs) in enumerate(encoded):
        inputs[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        labels[i, : len(labs)] = torch.tensor(labs, dtype=torch.long)
    return inputs, labels, max_len


def verify_arithmetic_masking(tokenizer):
    """Assert that prompt positions are masked with -100 and responses kept."""
    prompt, target = "45 + 12 =", "57"
    ids, labels, prompt_len = encode_arithmetic_example(prompt, target, tokenizer)
    masked_prefix = labels[: prompt_len - 1]
    prompt_fully_masked = all(x == -100 for x in masked_prefix)
    first_response_label = labels[prompt_len - 1]
    space_id = tokenizer.encode(" ")[0]
    expected_tail = tokenizer.encode(" ") + tokenizer.encode(target) + [tokenizer.eos_id]
    tail_matches = labels[prompt_len - 1:] == expected_tail
    assert prompt_fully_masked, "Prompt tokens were not fully masked with -100"
    assert first_response_label == space_id, "First response label alignment is wrong"
    assert tail_matches, "Response label tail does not equal space + target + EOS"
    assert labels[-1] == tokenizer.eos_id, "EOS label missing"
    return {
        "prompt": prompt,
        "target": target,
        "prompt_len_tokens": prompt_len,
        "input_len_tokens": len(ids),
        "masked_prompt_positions": len(masked_prefix),
        "response_label_positions": len(labels) - len(masked_prefix),
        "prompt_fully_masked": prompt_fully_masked,
        "first_response_label_is_space": first_response_label == space_id,
        "response_tail_matches": tail_matches,
        "eos_id": tokenizer.eos_id,
    }


def greedy_generate_grouped(
    model, tokenizer, prompts, device, max_new_tokens, batch_size=64
):
    """Greedy (tau=0, top_p=1, top_k=0) generation, grouping equal-length prompts."""
    was_training = model.training
    model.eval()
    results = [None] * len(prompts)
    groups = {}
    for idx, prompt in enumerate(prompts):
        ids = tokenizer.encode(prompt)
        if not ids:
            ids = [tokenizer.bos_id]
        groups.setdefault(len(ids), []).append((idx, ids))
    with torch.no_grad():
        for length, items in groups.items():
            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                seq = torch.tensor(
                    [ids for _, ids in chunk], dtype=torch.long, device=device
                )
                bsz = seq.shape[0]
                generated = [[] for _ in range(bsz)]
                finished = [False] * bsz
                stopped_eos = [False] * bsz
                for _ in range(max_new_tokens):
                    if seq.shape[1] >= model.max_seq_len:
                        break
                    logits = model(seq)
                    next_ids = logits[:, -1, :].argmax(dim=-1)
                    for i in range(bsz):
                        if finished[i]:
                            continue
                        tok = int(next_ids[i].item())
                        if tok == tokenizer.eos_id:
                            finished[i] = True
                            stopped_eos[i] = True
                            continue
                        generated[i].append(tok)
                        if len(generated[i]) >= max_new_tokens:
                            finished[i] = True
                    if all(finished):
                        break
                    seq = torch.cat([seq, next_ids.unsqueeze(1)], dim=1)
                for i, (orig_idx, _) in enumerate(chunk):
                    output = tokenizer.decode(generated[i], skip_special=True)
                    results[orig_idx] = {
                        "prompt": prompts[orig_idx],
                        "output": output,
                        "token_ids": generated[i],
                        "stopped_on_eos": stopped_eos[i],
                    }
    if was_training:
        model.train()
    return results


def evaluate_lm_tensors(
    model, inputs, labels, device, batch_size=128, max_examples=None
):
    """Teacher-forced next-token loss and token accuracy (labels ignore -100)."""
    was_training = model.training
    model.eval()
    n = len(inputs)
    if max_examples and max_examples > 0:
        n = min(n, max_examples)
    total_nll = 0.0
    total_tokens = 0
    correct = 0
    tokenizer_vocab = model.config["vocab_size"]
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            x = inputs[start:end].to(device)
            y = labels[start:end].to(device)
            logits = model(x)
            flat_logits = logits.reshape(-1, tokenizer_vocab).float()
            flat_labels = y.reshape(-1)
            valid = flat_labels != -100
            n_valid = int(valid.sum().item())
            if n_valid == 0:
                continue
            nll = F.cross_entropy(
                flat_logits, flat_labels, ignore_index=-100, reduction="sum"
            )
            total_nll += float(nll.item())
            total_tokens += n_valid
            preds = flat_logits.argmax(dim=-1)
            correct += int(((preds == flat_labels) & valid).sum().item())
    if was_training:
        model.train()
    loss = total_nll / total_tokens if total_tokens else float("nan")
    token_acc = 100.0 * correct / total_tokens if total_tokens else float("nan")
    return {
        "loss": loss,
        "token_acc_pct": token_acc,
        "correct_tokens": correct,
        "total_tokens": total_tokens,
        "examples": n,
    }


def evaluate_arithmetic(
    model,
    tokenizer,
    inputs,
    labels,
    examples,
    device,
    eval_size=0,
    batch_size=128,
    compute_generation=True,
    max_new_tokens=8,
    gen_batch_size=128,
):
    n = len(examples)
    if eval_size and eval_size > 0:
        n = min(n, eval_size)
    metrics = evaluate_lm_tensors(
        model, inputs, labels, device, batch_size=batch_size, max_examples=n
    )
    exact_match_pct = None
    generations = None
    if compute_generation:
        prompts = [ex["prompt"] for ex in examples[:n]]
        generations = greedy_generate_grouped(
            model,
            tokenizer,
            prompts,
            device,
            max_new_tokens=max_new_tokens,
            batch_size=gen_batch_size,
        )
        matches = 0
        for i in range(n):
            if generations[i]["output"].strip() == examples[i]["target"]:
                matches += 1
        exact_match_pct = 100.0 * matches / n if n else float("nan")
    return {
        "loss": metrics["loss"],
        "token_acc_pct": metrics["token_acc_pct"],
        "exact_match_pct": exact_match_pct,
        "eval_size": n,
        "total_tokens": metrics["total_tokens"],
        "generations": generations,
    }


def build_nl_stream(text, tokenizer):
    ids = tokenize_text_chunked(tokenizer, text)
    if not ids:
        raise ValueError("Empty NL text after tokenization")
    return torch.tensor(ids, dtype=torch.int32)


def make_nl_blocks(stream, seq_len=128):
    if len(stream) < seq_len + 1:
        raise ValueError(
            f"NL token stream too short ({len(stream)}) for seq_len={seq_len}"
        )
    return stream.unfold(0, seq_len + 1, seq_len)


def evaluate_nl(
    model,
    blocks,
    device,
    eval_size=0,
    batch_size=64,
    seq_len=128,
    max_tokens=None,
):
    n_blocks = len(blocks)
    if eval_size and eval_size > 0:
        n_blocks = min(n_blocks, eval_size)
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    correct = 0
    vocab = model.config["vocab_size"]
    processed_blocks = 0
    with torch.no_grad():
        for start in range(0, n_blocks, batch_size):
            end = min(n_blocks, start + batch_size)
            batch = blocks[start:end].long()
            x = batch[:, :seq_len].to(device)
            y = batch[:, 1 : seq_len + 1].to(device)
            logits = model(x)
            flat_logits = logits.reshape(-1, vocab).float()
            flat_labels = y.reshape(-1)
            nll = F.cross_entropy(
                flat_logits, flat_labels, reduction="sum"
            )
            total_nll += float(nll.item())
            total_tokens += int(flat_labels.numel())
            preds = flat_logits.argmax(dim=-1)
            correct += int((preds == flat_labels).sum().item())
            processed_blocks += end - start
    if was_training:
        model.train()
    loss = total_nll / total_tokens if total_tokens else float("nan")
    token_acc = 100.0 * correct / total_tokens if total_tokens else float("nan")
    return {
        "loss": loss,
        "token_acc_pct": token_acc,
        "exact_match_pct": None,
        "eval_size": processed_blocks,
        "eval_tokens": total_tokens,
    }


def classify_failure(raw_output: str, gold_target: str) -> str:
    s = raw_output.strip()
    if not s:
        return "syntactic incoherence"
    if len(set(s)) == 1 and len(s) >= 2:
        return "repetition loop"
    if re.search(r"(.{1,8}?)\1{2,}", s):
        return "repetition loop"
    if re.fullmatch(r"-?\d+", s):
        return "arithmetic carry error"
    return "syntactic incoherence"


def collect_arithmetic_failures(run_id, examples, generations, limit=10):
    failures = []
    for ex, gen in zip(examples, generations):
        raw = gen["output"]
        gold = ex["target"]
        if raw.strip() == gold:
            continue
        category = classify_failure(raw, gold)
        failures.append(
            {
                "run_id": run_id,
                "prompt": ex["prompt"],
                "gold_target": gold,
                "raw_model_output": raw,
                "error_category": category,
                "split": "val",
            }
        )
        if len(failures) >= limit:
            break
    return failures


def collect_nl_failures(
    run_id,
    model,
    tokenizer,
    blocks,
    device,
    limit=10,
    prompt_tokens=24,
    max_new_tokens=24,
):
    """Real validation failures from held-out NL blocks (prompt / gold next tokens)."""
    failures = []
    model.eval()
    for i in range(min(len(blocks), 64)):
        block = blocks[i].long().tolist()
        prompt_ids = block[:prompt_tokens]
        gold_ids = block[prompt_tokens : prompt_tokens + max_new_tokens]
        if len(gold_ids) < 4:
            continue
        prompt_text = tokenizer.decode(prompt_ids, skip_special=True)
        gold_text = tokenizer.decode(gold_ids, skip_special=True)
        out = greedy_generate_grouped(
            model,
            tokenizer,
            [prompt_text],
            device,
            max_new_tokens=max_new_tokens,
            batch_size=1,
        )[0]["output"]
        if out.strip() == gold_text.strip():
            continue
        category = classify_failure(out, gold_text)
        failures.append(
            {
                "run_id": run_id,
                "prompt": prompt_text,
                "gold_target": gold_text,
                "raw_model_output": out,
                "error_category": category,
                "split": "val",
            }
        )
        if len(failures) >= limit:
            break
    return failures


def build_sample_entry(
    run_id,
    domain,
    tokenizer,
    step0_model,
    final_model,
    device,
    max_new_tokens_arith=8,
    max_new_tokens_nl=40,
):
    prompts = ARITH_PROMPTS if domain == "arithmetic" else NL_PROMPTS
    canary = ARITH_CANARY if domain == "arithmetic" else NL_CANARY
    max_new = max_new_tokens_arith if domain == "arithmetic" else max_new_tokens_nl
    step0 = greedy_generate_grouped(
        step0_model, tokenizer, prompts, device, max_new_tokens=max_new, batch_size=16
    )
    final = greedy_generate_grouped(
        final_model, tokenizer, prompts, device, max_new_tokens=max_new, batch_size=16
    )
    canary_entry = None
    for idx, prompt in enumerate(prompts):
        if prompt == canary:
            canary_entry = {
                "prompt": canary,
                "step0_output": step0[idx]["output"],
                "final_output": final[idx]["output"],
            }
            break
    return {
        "run_id": run_id,
        "domain": domain,
        "prompts": prompts,
        "canary_prompt": canary_entry,
        "step0": step0,
        "final": final,
    }


def sanitize_results_existing(results):
    """Keep only JSON-safe values (no NaN/Inf) recursively."""
    if isinstance(results, dict):
        return {k: sanitize_results_existing(v) for k, v in results.items()}
    if isinstance(results, list):
        return [sanitize_results_existing(v) for v in results]
    if isinstance(results, float):
        if math.isnan(results) or math.isinf(results):
            return None
    return results


# ---------------------------------------------------------------------------
# Standalone evaluation CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Deterministic tau=0 evaluation")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument(
        "--artifacts-dir",
        "--results-dir",
        dest="artifacts_dir",
        type=str,
        default="results",
    )
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--checkpoints-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--eval-val-size", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", nargs="*", default=None)
    args = parser.parse_args()

    if abs(args.temperature) > 1e-12:
        raise SystemExit("Deterministic tau=0 evaluation requires --temperature 0.0")
    if args.top_p != 1.0 or args.top_k != 0:
        raise SystemExit("Deterministic tau=0 evaluation requires top_p=1.0, top_k=0")

    workspace = SRC_DIR.parent
    artifacts_dir = Path(args.artifacts_dir)
    if not artifacts_dir.is_absolute():
        artifacts_dir = workspace / artifacts_dir
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = workspace / data_dir
    checkpoints_dir = (
        Path(args.checkpoints_dir)
        if args.checkpoints_dir
        else artifacts_dir / "checkpoints"
    )
    if not checkpoints_dir.is_absolute():
        checkpoints_dir = workspace / checkpoints_dir
    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    results_path = artifacts_dir / "results_EXP01.json"
    if not results_path.exists():
        raise SystemExit(f"Missing {results_path}")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    runs = results.get("runs", {})
    run_ids = args.runs if args.runs else list(runs.keys())
    if not run_ids:
        raise SystemExit("No runs found in results_EXP01.json")

    samples_path = artifacts_dir / "samples_step0_and_final.json"
    samples = {
        "metadata": {
            "dry_run": bool(results.get("metadata", {}).get("dry_run", False)),
            "seed": args.seed,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "decoding": "greedy/argmax",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
        "runs": {},
    }
    if samples_path.exists():
        try:
            old = json.loads(samples_path.read_text(encoding="utf-8"))
            if isinstance(old.get("runs"), dict):
                samples["runs"] = old["runs"]
        except Exception:
            pass

    all_prompts_order = []
    failures = []
    max_new_tokens_arith = 8
    max_new_tokens_nl = 40

    for run_id in run_ids:
        if run_id not in runs:
            print(f"[evaluate] skip {run_id}: not in results")
            continue
        run = runs[run_id]
        domain = run.get("domain", "arithmetic")
        init_scheme = run["init_scheme"]
        model_config = run.get("model_config") or results["metadata"]["model_config"]
        tokenizer = load_tokenizer(domain, data_dir)
        ckpt_path = checkpoints_dir / f"{run_id}.pt"
        if not ckpt_path.exists():
            print(f"[evaluate] skip {run_id}: missing checkpoint {ckpt_path}")
            continue
        print(f"[evaluate] {run_id}: loading {ckpt_path}")
        step0_model = build_model(
            model_config, init_scheme, seed=args.seed, device=device
        )
        step0_model.eval()
        final_model = build_model(
            model_config, init_scheme, seed=args.seed, device=device
        )
        state = torch.load(str(ckpt_path), map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        final_model.load_state_dict(state, strict=True)
        final_model.eval()

        entry = build_sample_entry(
            run_id,
            domain,
            tokenizer,
            step0_model,
            final_model,
            device,
            max_new_tokens_arith=max_new_tokens_arith,
            max_new_tokens_nl=max_new_tokens_nl,
        )
        samples["runs"][run_id] = entry

        if domain == "arithmetic":
            val_rows = load_jsonl(data_dir / "arithmetic_val.jsonl")
            inputs, labels, _ = encode_arithmetic_dataset(val_rows, tokenizer)
            metrics = evaluate_arithmetic(
                final_model,
                tokenizer,
                inputs,
                labels,
                val_rows,
                device,
                eval_size=args.eval_val_size,
                batch_size=args.eval_batch_size,
                compute_generation=True,
                max_new_tokens=max_new_tokens_arith,
                gen_batch_size=args.eval_batch_size,
            )
            run["final_metrics"] = {
                "exact_match_pct": metrics["exact_match_pct"],
                "token_acc_pct": metrics["token_acc_pct"],
                "overfit_gap_pct": run.get("final_metrics", {}).get("overfit_gap_pct"),
            }
            run["final_val_loss"] = sanitize_results_existing(metrics["loss"])
            run["eval_size_final"] = metrics["eval_size"]
            if metrics["generations"] is not None:
                fails = collect_arithmetic_failures(
                    run_id,
                    val_rows[: metrics["eval_size"]],
                    metrics["generations"],
                    limit=10,
                )
                if run_id == "A3" or not any(
                    f["run_id"] == "A3" for f in failures
                ):
                    failures.extend(fails)
        else:
            nl_val_text = (data_dir / "nl_val.txt").read_text(encoding="utf-8")
            val_stream = build_nl_stream(nl_val_text, tokenizer)
            blocks = make_nl_blocks(val_stream, seq_len=128)
            metrics = evaluate_nl(
                final_model,
                blocks,
                device,
                eval_size=args.eval_val_size,
                batch_size=args.eval_batch_size,
                seq_len=128,
            )
            train_loss = run.get("final_train_loss")
            val_loss = metrics["loss"]
            gap = None
            if train_loss not in (None, 0) and math.isfinite(train_loss) and math.isfinite(val_loss):
                gap = 100.0 * (val_loss - train_loss) / train_loss
            run["final_metrics"] = {
                "exact_match_pct": None,
                "token_acc_pct": metrics["token_acc_pct"],
                "overfit_gap_pct": gap,
            }
            run["final_val_loss"] = sanitize_results_existing(val_loss)
            run["eval_size_final"] = metrics["eval_size"]
            fails = collect_nl_failures(
                run_id, final_model, tokenizer, blocks, device, limit=10
            )
            failures.extend(fails)

        del step0_model, final_model
        if device == "cuda":
            torch.cuda.empty_cache()

    # Failure selection: A3 first, then B1/other runs, exactly 10 total.
    ordered = []
    seen = set()
    for preferred_run in ["A3", "B1", "A2-Low", "A1", "A2-High"]:
        for f in failures:
            if f["run_id"] != preferred_run:
                continue
            key = (f["run_id"], f["prompt"], f["raw_model_output"])
            if key in seen:
                continue
            seen.add(key)
            ordered.append(f)
            if len(ordered) >= 10:
                break
        if len(ordered) >= 10:
            break
    for f in failures:
        if len(ordered) >= 10:
            break
        key = (f["run_id"], f["prompt"], f["raw_model_output"])
        if key not in seen:
            seen.add(key)
            ordered.append(f)
    ordered = ordered[:10]
    if len(ordered) != 10:
        raise RuntimeError(
            f"Expected exactly 10 real validation failures, collected {len(ordered)}"
        )

    samples_clean = sanitize_results_existing(samples)
    with open(samples_path, "w", encoding="utf-8") as f:
        json.dump(samples_clean, f, ensure_ascii=False, indent=2)
        f.write("\n")

    failures_doc = {
        "metadata": {
            "dry_run": bool(results.get("metadata", {}).get("dry_run", False)),
            "count": len(ordered),
            "source_runs": sorted({f["run_id"] for f in ordered}),
            "error_categories": FAILURE_CATEGORIES,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "note": "Uncensored real validation failures from tau=0 greedy decoding.",
        },
        "failures": ordered,
    }
    failures_path = artifacts_dir / "failures_10_real.json"
    with open(failures_path, "w", encoding="utf-8") as f:
        json.dump(sanitize_results_existing(failures_doc), f, ensure_ascii=False, indent=2)
        f.write("\n")

    results = sanitize_results_existing(results)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(
        f"EVALUATE OK: samples={samples_path} failures={failures_path} "
        f"count={len(ordered)}"
    )


if __name__ == "__main__":
    main()
