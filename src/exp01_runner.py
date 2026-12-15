#!/usr/bin/env python3
"""End-to-end training/telemetry loop for EXP-01 runs A1, A2-High, A2-Low, A3, B1.

Strict FP32, seed=42, AdamW(lr=5e-4, wd=0.01, betas=(0.9, 0.95)), no gradient
clipping. Gradient L2 norms of blocks.0.attn and blocks.5.attn are measured
strictly after loss.backward() and before optimizer.step()/zero_grad().
"""

import os

os.environ["PYTHONHASHSEED"] = "42"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import json
import math
import platform
import random
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_prep import (  # noqa: E402
    SPECIAL_TOKENS,
    encode_arithmetic_example,
    load_tokenizer,
)
from evaluate import (  # noqa: E402
    ARITH_CANARY,
    ARITH_PROMPTS,
    FAILURE_CATEGORIES,
    NL_CANARY,
    NL_PROMPTS,
    build_nl_stream,
    collect_arithmetic_failures,
    collect_nl_failures,
    encode_arithmetic_dataset,
    evaluate_arithmetic,
    evaluate_lm_tensors,
    evaluate_nl,
    greedy_generate_grouped,
    load_jsonl,
    make_nl_blocks,
    sanitize_results_existing,
    verify_arithmetic_masking,
)
from model import (  # noqa: E402
    DEFAULT_CONFIG,
    build_model,
    count_parameters,
    init_description,
    l2_grad_norm,
)

RUN_CONFIGS = {
    "A1": {
        "domain": "arithmetic",
        "init_scheme": "zeros",
        "default_steps": 4000,
        "stop_on_nan": False,
        "log_first_50": False,
    },
    "A2-High": {
        "domain": "arithmetic",
        "init_scheme": "normal_1.0",
        "default_steps": 500,
        "stop_on_nan": True,
        "log_first_50": True,
    },
    "A2-Low": {
        "domain": "arithmetic",
        "init_scheme": "normal_1e-4",
        "default_steps": 4000,
        "stop_on_nan": False,
        "log_first_50": False,
    },
    "A3": {
        "domain": "arithmetic",
        "init_scheme": "calibrated_0.02_res_scale",
        "default_steps": 4000,
        "stop_on_nan": False,
        "log_first_50": False,
    },
    "B1": {
        "domain": "nl",
        "init_scheme": "calibrated_0.02_res_scale",
        "default_steps": 4000,
        "stop_on_nan": False,
        "log_first_50": False,
    },
}


def seed_everything(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def git_commit(workspace: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(workspace), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def build_zero_audit_step0(model, seed, run_id, dry_run):
    tensors = []
    all_zero = True
    counts_by_class = {"Linear": 0, "Embedding": 0, "LayerNorm": 0}
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            counts_by_class["Linear"] += 1
        elif isinstance(module, torch.nn.Embedding):
            counts_by_class["Embedding"] += 1
        elif isinstance(module, torch.nn.LayerNorm):
            counts_by_class["LayerNorm"] += 1
    for name, p in model.named_parameters(remove_duplicate=False):
        t = p.detach().float()
        min_v = float(t.min().item()) if t.numel() else 0.0
        max_v = float(t.max().item()) if t.numel() else 0.0
        abs_sum = float(t.abs().sum().item()) if t.numel() else 0.0
        is_zero = abs_sum == 0.0
        all_zero = all_zero and is_zero
        tensors.append(
            {
                "name": name,
                "shape": list(p.shape),
                "min": min_v,
                "max": max_v,
                "abs_sum": abs_sum,
                "is_all_zero": bool(is_zero),
            }
        )
    tied = []
    seen = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        pid = id(p)
        if pid in seen:
            tied.append({"alias": name, "shared_with": seen[pid]})
        else:
            seen[pid] = name
    return {
        "run_id": run_id,
        "dry_run": bool(dry_run),
        "seed": seed,
        "init_scheme": "zeros",
        "all_parameters_zero_at_step0": bool(all_zero),
        "num_parameter_tensors_listed": len(tensors),
        "num_unique_parameters": count_parameters(model),
        "explicitly_forced_to_zero": {
            "module_types": ["nn.Linear", "nn.Embedding", "nn.LayerNorm"],
            "fields": ["weight", "bias"],
            "tensor_count_by_module_type": counts_by_class,
            "description": (
                "Every Linear, Embedding and LayerNorm weight and bias is set to "
                "0.0 in place (including token_emb, pos_emb, lm_head and LN)."
            ),
        },
        "tied_parameters": tied,
        "step_zero_tensors": tensors,
    }


def per_neuron_grad_stats(model):
    entries = []
    max_row_grad_std = 0.0
    nonzero_grad_params = []
    for name, p in model.named_parameters(remove_duplicate=False):
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        grad_norm = float(g.norm(2).item())
        entry = {
            "name": name,
            "shape": list(p.shape),
            "grad_norm": grad_norm,
        }
        if g.ndim == 2 and g.shape[0] > 1:
            row_std = float(g.std(dim=0, unbiased=False).max().item())
            row_abs_diff = float((g - g[0:1]).abs().max().item())
            entry["max_row_grad_std"] = row_std
            entry["max_row_abs_diff"] = row_abs_diff
            max_row_grad_std = max(max_row_grad_std, row_std)
        entries.append(entry)
        if grad_norm > 0.0:
            nonzero_grad_params.append(name)
    return {
        "step": 1,
        "max_row_grad_std": max_row_grad_std,
        "max_row_grad_std_is_zero": bool(max_row_grad_std == 0.0),
        "per_tensor": entries,
        "nonzero_grad_params": nonzero_grad_params,
    }


def rss_mb(proc):
    return float(proc.memory_info().rss / (1024.0 * 1024.0))


def main():
    parser = argparse.ArgumentParser(description="EXP-01 training runner")
    parser.add_argument(
        "--run",
        required=True,
        choices=list(RUN_CONFIGS.keys()),
        help="Run ID: A1, A2-High, A2-Low, A3, B1",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda"],
        help="Compute device (default: cuda if available else cpu)",
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument(
        "--results-dir",
        "--artifacts-dir",
        dest="results_dir",
        type=str,
        default="results",
    )
    parser.add_argument("--val-telemetry-size", type=int, default=None)
    parser.add_argument("--eval-val-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument(
        "--skip-inline-artifacts",
        action="store_true",
        help="Skip samples/failures export (used by tiny unit config checks)",
    )
    args = parser.parse_args()

    workspace = SRC_DIR.parent
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = workspace / data_dir
    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = workspace / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    run_id = args.run
    cfg = RUN_CONFIGS[run_id]
    domain = cfg["domain"]
    init_scheme = cfg["init_scheme"]
    max_steps = args.max_steps if args.max_steps is not None else cfg["default_steps"]
    batch_size = args.batch_size
    seed = args.seed
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False")
    dry_run = bool(args.dry_run)

    seed_everything(seed)
    torch.set_default_dtype(torch.float32)
    proc = psutil.Process()

    tokenizer = load_tokenizer(domain, data_dir)
    model_config = dict(DEFAULT_CONFIG)
    model_config["vocab_size"] = int(tokenizer.vocab_size)
    model_config["tie_word_embeddings"] = True

    model = build_model(model_config, init_scheme, seed=seed, device=device)
    model.float()
    param_count = count_parameters(model)

    # ---- Data --------------------------------------------------------------
    masking_check = None
    if domain == "arithmetic":
        masking_check = verify_arithmetic_masking(tokenizer)
        train_rows = load_jsonl(data_dir / "arithmetic_train.jsonl")
        val_rows = load_jsonl(data_dir / "arithmetic_val.jsonl")
        train_inputs, train_labels, train_max_len = encode_arithmetic_dataset(
            train_rows, tokenizer
        )
        val_inputs, val_labels, val_max_len = encode_arithmetic_dataset(
            val_rows, tokenizer
        )
        assert not (set(r["prompt"] for r in train_rows) & set(r["prompt"] for r in val_rows))
        assert train_max_len == val_max_len
    else:
        train_text = (data_dir / "nl_train.txt").read_text(encoding="utf-8")
        val_text = (data_dir / "nl_val.txt").read_text(encoding="utf-8")
        assert train_text != val_text
        train_stream = build_nl_stream(train_text, tokenizer)
        val_stream = build_nl_stream(val_text, tokenizer)
        train_blocks = make_nl_blocks(train_stream, seq_len=128)
        val_blocks = make_nl_blocks(val_stream, seq_len=128)
        train_rows = None
        val_rows = None

    # ---- Sizes / logging defaults -----------------------------------------
    if args.val_telemetry_size is not None:
        val_telemetry_size = args.val_telemetry_size
    elif dry_run:
        val_telemetry_size = 512 if domain == "arithmetic" else 64
    else:
        val_telemetry_size = 0
    if args.eval_val_size is not None:
        eval_val_size = args.eval_val_size
    elif dry_run:
        eval_val_size = 512 if domain == "arithmetic" else 64
    else:
        eval_val_size = 0
    if args.eval_batch_size is not None:
        eval_batch_size = args.eval_batch_size
    elif dry_run:
        eval_batch_size = min(32, max(1, batch_size))
    else:
        eval_batch_size = 64
    if args.log_interval is not None:
        log_interval = max(1, args.log_interval)
    elif dry_run and max_steps <= 100:
        log_interval = max(1, max_steps // 5)
    else:
        log_interval = 100

    # ---- Zero audit step 0 (A1) -------------------------------------------
    zero_audit = None
    a1_grad_stats = None
    if run_id == "A1":
        zero_audit = build_zero_audit_step0(model, seed, run_id, dry_run)

    # ---- Step-0 samples (dry run) -----------------------------------------
    step0_samples = None
    if dry_run and not args.skip_inline_artifacts:
        prompts = ARITH_PROMPTS if domain == "arithmetic" else NL_PROMPTS
        max_new = 8 if domain == "arithmetic" else 40
        model.eval()
        step0_samples = greedy_generate_grouped(
            model, tokenizer, prompts, device, max_new_tokens=max_new, batch_size=16
        )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=5e-4, weight_decay=0.01, betas=(0.9, 0.95)
    )
    data_gen = torch.Generator()
    data_gen.manual_seed(seed)

    def val_loss_telemetry():
        if domain == "arithmetic":
            res = evaluate_arithmetic(
                model,
                tokenizer,
                val_inputs,
                val_labels,
                val_rows,
                device,
                eval_size=val_telemetry_size,
                batch_size=eval_batch_size,
                compute_generation=False,
            )
        else:
            res = evaluate_nl(
                model,
                val_blocks,
                device,
                eval_size=val_telemetry_size,
                batch_size=eval_batch_size,
                seq_len=128,
            )
        return res["loss"]

    run_t0 = time.perf_counter()
    peak_rss = rss_mb(proc)
    initial_val_loss = val_loss_telemetry()
    peak_rss = max(peak_rss, rss_mb(proc))

    time_series = []
    completed_steps = 0
    stopped_early = False
    stop_reason = None
    stop_step = None
    last_train_loss = None

    model.train()
    for step in range(1, max_steps + 1):
        log_this = (
            step == 1
            or step % log_interval == 0
            or step == max_steps
            or (cfg["log_first_50"] and step <= 50)
        )
        if domain == "arithmetic":
            idx = torch.randint(
                0, len(train_inputs), (batch_size,), generator=data_gen
            )
            x = train_inputs[idx].to(device)
            y = train_labels[idx].to(device)
        else:
            idx = torch.randint(
                0, len(train_blocks), (batch_size,), generator=data_gen
            )
            batch = train_blocks[idx].long()
            x = batch[:, :128].to(device)
            y = batch[:, 1:129].to(device)

        if log_this:
            logits, activations = model(x, return_activations=True)
        else:
            logits = model(x)
            activations = None

        loss = F.cross_entropy(
            logits.reshape(-1, model_config["vocab_size"]).float(),
            y.reshape(-1),
            ignore_index=-100 if domain == "arithmetic" else -100,
        )
        loss_value = float(loss.detach().item())
        last_train_loss = loss_value

        loss.backward()

        # Gradient telemetry strictly after backward, before step/zero_grad.
        grad_l1 = l2_grad_norm(model.blocks[0].attn)
        grad_l6 = l2_grad_norm(model.blocks[-1].attn)

        if run_id == "A1" and step == 1:
            a1_grad_stats = per_neuron_grad_stats(model)

        act_vars = {}
        if log_this:
            for i, act in enumerate(activations, start=1):
                try:
                    act_vars[f"act_var_L{i}"] = float(
                        act.detach().float().var(unbiased=False).item()
                    )
                except Exception:
                    act_vars[f"act_var_L{i}"] = float("nan")
        else:
            for i in range(1, model_config["n_layers"] + 1):
                act_vars[f"act_var_L{i}"] = None

        finite_loss = math.isfinite(loss_value)
        finite_grads = math.isfinite(grad_l1) and math.isfinite(grad_l6)
        weights_or_all_grads_ok = True
        if cfg["stop_on_nan"] or log_this:
            for p in model.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all().item():
                    weights_or_all_grads_ok = False
                    break
                if not torch.isfinite(p).all().item():
                    weights_or_all_grads_ok = False
                    break
        is_bad = not (finite_loss and finite_grads and weights_or_all_grads_ok)
        if log_this:
            for v in act_vars.values():
                if v is not None and not math.isfinite(v):
                    is_bad = True
                    break

        ratio = None
        if (
            math.isfinite(grad_l1)
            and math.isfinite(grad_l6)
            and grad_l6 != 0.0
        ):
            ratio = grad_l1 / grad_l6

        if cfg["stop_on_nan"] and is_bad:
            stopped_early = True
            stop_reason = "non_finite_loss_or_grad"
            stop_step = step
            if log_this:
                entry = {
                    "step": step,
                    "train_loss": loss_value,
                    "val_loss": None,
                    "grad_norm_L1": grad_l1,
                    "grad_norm_L6": grad_l6,
                    "grad_ratio_L1_L6": ratio,
                    "is_nan_or_inf": True,
                }
                entry.update(act_vars)
                time_series.append(sanitize_results_existing(entry))
            break

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        completed_steps = step

        if log_this:
            val_loss = val_loss_telemetry()
            entry = {
                "step": step,
                "train_loss": loss_value,
                "val_loss": val_loss,
                "grad_norm_L1": grad_l1,
                "grad_norm_L6": grad_l6,
                "grad_ratio_L1_L6": ratio,
                "is_nan_or_inf": bool(is_bad),
            }
            entry.update(act_vars)
            time_series.append(sanitize_results_existing(entry))
            peak_rss = max(peak_rss, rss_mb(proc))

    if not time_series:
        # Ensure schema has at least one entry even for degenerate max_steps=0
        time_series.append(
            {
                "step": 0,
                "train_loss": None,
                "val_loss": None,
                "grad_norm_L1": None,
                "grad_norm_L6": None,
                "grad_ratio_L1_L6": None,
                **{f"act_var_L{i}": None for i in range(1, 7)},
                "is_nan_or_inf": False,
            }
        )

    # ---- Final evaluation --------------------------------------------------
    final_eval_size = eval_val_size
    if domain == "arithmetic":
        final_eval = evaluate_arithmetic(
            model,
            tokenizer,
            val_inputs,
            val_labels,
            val_rows,
            device,
            eval_size=final_eval_size,
            batch_size=eval_batch_size,
            compute_generation=True,
            max_new_tokens=8,
            gen_batch_size=eval_batch_size,
        )
        final_val_loss = final_eval["loss"]
        final_exact_match = final_eval["exact_match_pct"]
        final_token_acc = final_eval["token_acc_pct"]
    else:
        final_eval = evaluate_nl(
            model,
            val_blocks,
            device,
            eval_size=final_eval_size,
            batch_size=eval_batch_size,
            seq_len=128,
        )
        final_val_loss = final_eval["loss"]
        final_exact_match = None
        final_token_acc = final_eval["token_acc_pct"]

    overfit_gap = None
    if (
        last_train_loss is not None
        and math.isfinite(last_train_loss)
        and last_train_loss != 0.0
        and final_val_loss is not None
        and math.isfinite(final_val_loss)
    ):
        overfit_gap = 100.0 * (final_val_loss - last_train_loss) / last_train_loss

    peak_rss = max(peak_rss, rss_mb(proc))
    try:
        ru_maxrss_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        peak_rss = max(peak_rss, ru_maxrss_kb / 1024.0)
    except Exception:
        pass
    if device == "cuda":
        peak_cuda_alloc = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        peak_cuda_reserv = float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0))
    else:
        peak_cuda_alloc = 0.0
        peak_cuda_reserv = 0.0

    # ---- Dry-run inline artifacts -----------------------------------------
    samples_doc = None
    failures_doc = None
    if dry_run and not args.skip_inline_artifacts:
        prompts = ARITH_PROMPTS if domain == "arithmetic" else NL_PROMPTS
        max_new = 8 if domain == "arithmetic" else 40
        model.eval()
        final_samples = greedy_generate_grouped(
            model, tokenizer, prompts, device, max_new_tokens=max_new, batch_size=16
        )
        canary = ARITH_CANARY if domain == "arithmetic" else NL_CANARY
        canary_entry = None
        for i, prompt in enumerate(prompts):
            if prompt == canary:
                canary_entry = {
                    "prompt": canary,
                    "step0_output": step0_samples[i]["output"],
                    "final_output": final_samples[i]["output"],
                }
                break
        run_sample_entry = {
            "run_id": run_id,
            "domain": domain,
            "prompts": prompts,
            "canary_prompt": canary_entry,
            "step0": step0_samples,
            "final": final_samples,
        }
        samples_path = results_dir / "samples_step0_and_final.json"
        samples_doc = {
            "metadata": {
                "dry_run": True,
                "seed": seed,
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
                    samples_doc["runs"] = sanitize_results_existing(old["runs"])
            except Exception:
                pass
        samples_doc["runs"][run_id] = sanitize_results_existing(run_sample_entry)
        with open(samples_path, "w", encoding="utf-8") as f:
            json.dump(
                samples_doc, f, ensure_ascii=False, indent=2, allow_nan=False
            )
            f.write("\n")

        if domain == "arithmetic":
            failures = collect_arithmetic_failures(
                run_id,
                val_rows[: final_eval["eval_size"]],
                final_eval["generations"],
                limit=10,
            )
            if len(failures) < 10:
                raise RuntimeError(
                    f"Only {len(failures)} arithmetic validation failures found; need 10"
                )
        else:
            failures = collect_nl_failures(
                run_id, model, tokenizer, val_blocks, device, limit=10
            )
            if len(failures) < 10:
                raise RuntimeError(
                    f"Only {len(failures)} NL validation failures found; need 10"
                )
        failures_doc = {
            "metadata": {
                "dry_run": True,
                "count": len(failures),
                "source_runs": [run_id],
                "error_categories": FAILURE_CATEGORIES,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "note": (
                    "Uncensored real validation failures from tau=0 greedy decoding."
                ),
            },
            "failures": failures,
        }
        failures_path = results_dir / "failures_10_real.json"
        with open(failures_path, "w", encoding="utf-8") as f:
            json.dump(
                sanitize_results_existing(failures_doc),
                f,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            f.write("\n")

    # ---- Zero audit write (A1) --------------------------------------------
    if run_id == "A1" and zero_audit is not None:
        zero_audit["step_1_grad_variance"] = (
            a1_grad_stats if a1_grad_stats is not None else {}
        )
        zero_audit["assertions"] = {
            "all_parameters_zero_at_step0": bool(
                zero_audit["all_parameters_zero_at_step0"]
            ),
            "step_1_max_row_grad_std_is_zero": bool(
                zero_audit.get("step_1_grad_variance", {}).get(
                    "max_row_grad_std_is_zero", False
                )
            ),
        }
        zero_audit_path = results_dir / "zero_audit_A1.json"
        with open(zero_audit_path, "w", encoding="utf-8") as f:
            json.dump(
                sanitize_results_existing(zero_audit),
                f,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            f.write("\n")

    # ---- Checkpoint (never in dry-run unless explicitly requested) --------
    if (not dry_run) or args.save_checkpoint:
        ckpt_dir = results_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_dir / f"{run_id}.pt")

    wall_time = time.perf_counter() - run_t0
    peak_rss = max(peak_rss, rss_mb(proc))

    run_entry = {
        "run_id": run_id,
        "init_scheme": init_scheme,
        "init_description": init_description(init_scheme),
        "domain": domain,
        "dry_run": dry_run,
        "seed": seed,
        "device": device,
        "precision": "float32",
        "model_config": model_config,
        "model_params": param_count,
        "max_steps": max_steps,
        "steps_completed": completed_steps,
        "batch_size": batch_size,
        "log_interval_used": log_interval,
        "val_telemetry_size": val_telemetry_size,
        "eval_size_final": final_eval["eval_size"],
        "initial_val_loss": sanitize_results_existing(initial_val_loss),
        "final_train_loss": sanitize_results_existing(last_train_loss),
        "final_val_loss": sanitize_results_existing(final_val_loss),
        "time_series": time_series,
        "final_metrics": {
            "exact_match_pct": sanitize_results_existing(final_exact_match),
            "token_acc_pct": sanitize_results_existing(final_token_acc),
            "overfit_gap_pct": sanitize_results_existing(overfit_gap),
        },
        "hardware": {
            "peak_cuda_allocated_mb": peak_cuda_alloc,
            "peak_cuda_reserved_mb": peak_cuda_reserv,
            "peak_rss_mb": peak_rss,
            "wall_time_sec": wall_time,
        },
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "stop_step": stop_step,
    }
    if masking_check is not None:
        run_entry["masking_check"] = masking_check

    # ---- Merge into results_EXP01.json ------------------------------------
    results_path = results_dir / "results_EXP01.json"
    existing = {}
    if results_path.exists():
        try:
            existing = json.loads(results_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    runs = existing.get("runs", {}) if isinstance(existing.get("runs"), dict) else {}
    runs[run_id] = sanitize_results_existing(run_entry)

    audit_path = results_dir / "data_audit.json"
    split_hygiene_verified = False
    if audit_path.exists():
        try:
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            split_hygiene_verified = bool(audit.get("split_hygiene_verified", False))
        except Exception:
            split_hygiene_verified = False

    gpu_name = "cpu"
    if device == "cuda":
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = "cuda"
    metadata = {
        "experiment": "EXP-01",
        "git_commit": git_commit(workspace),
        "seed": seed,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": gpu_name,
        "device": device,
        "platform": platform.platform(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "split_hygiene_verified": split_hygiene_verified,
        "dry_run": all(bool(r.get("dry_run", False)) for r in runs.values()),
        "precision": "float32",
        "model_config": model_config,
        "results_schema_version": "EXP-01-v1",
        "run_ids_present": sorted(runs.keys()),
    }
    results_doc = {
        "metadata": metadata,
        "runs": runs,
    }
    results_doc = sanitize_results_existing(results_doc)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results_doc, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")

    print(
        f"RUN_OK run={run_id} device={device} dry_run={dry_run} "
        f"steps={completed_steps}/{max_steps} params={param_count} "
        f"final_exact_match_pct={sanitize_results_existing(final_exact_match)} "
        f"final_token_acc_pct={sanitize_results_existing(final_token_acc)} "
        f"final_val_loss={sanitize_results_existing(final_val_loss)} "
        f"peak_rss_mb={peak_rss:.2f} wall_time_sec={wall_time:.2f} "
        f"stopped_early={stopped_early}"
    )
    print(f"results={results_path}")
    if masking_check is not None:
        print(
            f"MASKING_OK prompt_masked={masking_check['prompt_fully_masked']} "
            f"response_tail={masking_check['response_tail_matches']} "
            f"masked_positions={masking_check['masked_prompt_positions']} "
            f"response_positions={masking_check['response_label_positions']}"
        )
    if run_id == "A1" and zero_audit is not None:
        print(
            f"ZERO_AUDIT_OK all_zero={zero_audit['all_parameters_zero_at_step0']} "
            f"max_row_grad_std={zero_audit['step_1_grad_variance'].get('max_row_grad_std')} "
            f"tensors={zero_audit['num_parameter_tensors_listed']}"
        )


if __name__ == "__main__":
    main()
