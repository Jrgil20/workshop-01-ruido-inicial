#!/usr/bin/env python3
"""Render report_EXP01.md from results_EXP01.json and sibling artifacts."""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

CANONICAL_RUNS = ["A1", "A2-High", "A2-Low", "A3", "B1"]


def fmt(value, digits=4, default="N/A"):
    if value is None:
        return default
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return "NaN/Inf"
        if abs(value) >= 1000:
            return f"{value:.2f}"
        return f"{value:.{digits}g}"
    return str(value)


def load_json(path: Path):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def domain_label(domain):
    return "Formal Aritmético" if domain == "arithmetic" else "Lenguaje Natural"


def last_metrics(run):
    ts = run.get("time_series") or []
    for entry in reversed(ts):
        if entry.get("grad_norm_L1") is not None or entry.get("grad_norm_L6") is not None:
            return entry
    return ts[-1] if ts else {}


def median_ratio(run):
    ratios = [
        e.get("grad_ratio_L1_L6")
        for e in run.get("time_series", [])
        if isinstance(e.get("grad_ratio_L1_L6"), (int, float))
        and math.isfinite(e["grad_ratio_L1_L6"])
    ]
    if not ratios:
        return None
    return float(statistics.median(ratios))


def diagnose(run):
    domain = run.get("domain")
    dry = bool(run.get("dry_run"))
    fm = run.get("final_metrics") or {}
    ts = run.get("time_series") or []
    last = last_metrics(run)
    ratio = median_ratio(run)
    if dry:
        note = (
            f"DRY-RUN ({run.get('steps_completed')} steps, device={run.get('device')}, "
            f"eval_size={run.get('eval_size_final')}). "
            f"val loss {fmt(run.get('initial_val_loss'))} -> "
            f"{fmt(run.get('final_val_loss'))}; no final hypothesis verdict."
        )
        if run.get("run_id") == "A1":
            note += " Zero-init audit captured in zero_audit_A1.json."
        return note
    if run.get("run_id") == "A1":
        return (
            "Zero-init: all tensors zero and per-neuron grad std = 0; "
            f"val_loss={fmt(run.get('final_val_loss'))}, exact_match={fmt(fm.get('exact_match_pct'))}%."
        )
    if run.get("run_id") == "A2-High":
        any_bad = any(e.get("is_nan_or_inf") for e in ts)
        return (
            f"Excessive noise (std=1.0): stopped_early={run.get('stopped_early')}, "
            f"stop_step={run.get('stop_step')}, NaN/Inf_logged={any_bad}, "
            f"final_val_loss={fmt(run.get('final_val_loss'))}."
        )
    if run.get("run_id") == "A2-Low":
        return (
            f"Attenuated noise (std=1e-4): median grad ratio L1/L6={fmt(ratio)}, "
            f"exact_match={fmt(fm.get('exact_match_pct'))}%."
        )
    if run.get("run_id") == "A3":
        stable = ratio is not None and 0.1 <= ratio <= 10.0
        return (
            f"Calibrated: median grad ratio L1/L6={fmt(ratio)} "
            f"(stable 0.1-10: {stable}); val exact_match={fmt(fm.get('exact_match_pct'))}%."
        )
    if domain == "nl":
        gap = fm.get("overfit_gap_pct")
        return (
            f"NL wall: overfit_gap={fmt(gap)}% "
            f"(val-train)/train; val_loss={fmt(run.get('final_val_loss'))}, "
            f"train_loss={fmt(run.get('final_train_loss'))}."
        )
    return "See metrics."


def build_report(results, samples, failures, zero_audit, data_audit):
    meta = results.get("metadata", {})
    runs = results.get("runs", {})
    dry = bool(meta.get("dry_run"))
    lines = []
    lines.append("# EXP-01 — Reporte de Resultados: Ruido Inicial, Simetría y Entrenamiento desde Cero")
    lines.append("")
    if dry:
        lines.append(
            "> **AVISO: DRY-RUN EVIDENCIA CPU (no métricas finales de Spark).** "
            "Los valores presentes provienen de una corrida de humo en CPU con "
            "pasos limitados y subconjunto de validación cuando se indica; "
            "no deben interpretarse como veredictos finales de H1-H3 ni como "
            "la corrida completa de 4,000 pasos en `dgx-spark`."
        )
        lines.append("")
    lines.append("## Metadatos de reproducibilidad")
    lines.append("")
    lines.append("| Campo | Valor |")
    lines.append("| :--- | :--- |")
    lines.append(f"| `git_commit` | `{meta.get('git_commit', 'unknown')}` |")
    lines.append(f"| `seed` | `{meta.get('seed')}` |")
    lines.append(f"| `torch_version` | `{meta.get('torch_version')}` |")
    lines.append(f"| `cuda_version` | `{meta.get('cuda_version')}` |")
    lines.append(f"| `gpu_name` / `device` | `{meta.get('gpu_name')}` / `{meta.get('device')}` |")
    lines.append(f"| `timestamp` | `{meta.get('timestamp')}` |")
    lines.append(
        f"| `split_hygiene_verified` | `{fmt(meta.get('split_hygiene_verified'))}` |"
    )
    lines.append(f"| `dry_run` | `{fmt(dry)}` |")
    lines.append(f"| `precision` | `{meta.get('precision', 'float32')}` |")
    config = meta.get("model_config") or {}
    if config:
        lines.append(
            "| `model_config` | "
            + ", ".join(f"`{k}={v}`" for k, v in config.items())
            + " |"
        )
    lines.append("")

    lines.append("## 6. Tabla comparativa de resultados")
    lines.append("")
    lines.append(
        "| Corrida | Inicialización | Dominio | Loss Inicial | Loss Final Train | "
        "Loss Final Val | Norma Grad (Capa 1 vs Capa 6) | Exactitud Tarea (%) | "
        "Diagnóstico Observado |"
    )
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for run_id in CANONICAL_RUNS:
        run = runs.get(run_id)
        if not run:
            lines.append(
                f"| {run_id} | — | — | Pending | Pending | Pending | Pending | Pending | "
                + ("No ejecutada en este dry-run (solo A3)" if dry else "Pendiente")
                + " |"
            )
            continue
        last = last_metrics(run)
        l1 = last.get("grad_norm_L1")
        l6 = last.get("grad_norm_L6")
        ratio = last.get("grad_ratio_L1_L6")
        grad_cell = (
            f"L1={fmt(l1)} / L6={fmt(l6)} (ratio={fmt(ratio)}; "
            f"median_ratio={fmt(median_ratio(run))})"
        )
        fm = run.get("final_metrics") or {}
        exact = fm.get("exact_match_pct")
        if exact is None:
            exact_cell = f"N/A (LM; token_acc={fmt(fm.get('token_acc_pct'))}%)"
        else:
            exact_cell = f"{fmt(exact)}% (token_acc={fmt(fm.get('token_acc_pct'))}%)"
        eval_note = ""
        if run.get("dry_run") and run.get("eval_size_final") is not None:
            eval_note = f" [subset n={run.get('eval_size_final')}]"
        inv = (run.get("init_description") or run.get("init_scheme") or "").replace("|", "/")
        diag = diagnose(run).replace("|", "/")
        lines.append(
            f"| {run_id} | {inv} | {domain_label(run.get('domain'))} | "
            f"{fmt(run.get('initial_val_loss'))} | {fmt(run.get('final_train_loss'))} | "
            f"{fmt(run.get('final_val_loss'))}{eval_note} | {grad_cell} | "
            f"{exact_cell}{eval_note} | {diag} |"
        )
    lines.append("")

    lines.append("## 7. Telemetría de hardware y ejecución")
    lines.append("")
    lines.append(
        "| Corrida | Pasos | Batch | Params | Peak CUDA alloc (MB) | "
        "Peak CUDA reserved (MB) | Peak RSS (MB) | Wall time (s) |"
    )
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for run_id, run in runs.items():
        hw = run.get("hardware", {})
        lines.append(
            f"| {run_id} | {run.get('steps_completed')}/{run.get('max_steps')} | "
            f"{run.get('batch_size')} | {run.get('model_params')} | "
            f"{fmt(hw.get('peak_cuda_allocated_mb'))} | "
            f"{fmt(hw.get('peak_cuda_reserved_mb'))} | "
            f"{fmt(hw.get('peak_rss_mb'))} | {fmt(hw.get('wall_time_sec'))} |"
        )
    lines.append("")

    lines.append("## 8. Interpretación cuantitativa de gradientes y activaciones")
    lines.append("")
    for run_id, run in runs.items():
        ts = run.get("time_series", [])
        ratio = median_ratio(run)
        last = last_metrics(run)
        act_cells = ", ".join(
            f"L{i}={fmt(last.get(f'act_var_L{i}'))}" for i in range(1, 7)
        )
        if ratio is None:
            verdict = "sin ratio finito (posible colapso a cero o NaN/Inf)"
        elif ratio < 0.01:
            verdict = "posible desvanecimiento (ratio << 0.01)"
        elif ratio > 10.0:
            verdict = "posible explosión (ratio >> 10)"
        else:
            verdict = "flujo estable dentro de 0.1–10"
        lines.append(f"### {run_id}")
        lines.append("")
        lines.append(f"- Puntos de telemetría registrados: {len(ts)}.")
        lines.append(
            f"- Último paso registrado: step={last.get('step')}, "
            f"train_loss={fmt(last.get('train_loss'))}, "
            f"val_loss={fmt(last.get('val_loss'))}, "
            f"is_nan_or_inf={fmt(last.get('is_nan_or_inf'))}."
        )
        lines.append(
            f"- Última norma L2: Capa 1={fmt(last.get('grad_norm_L1'))}, "
            f"Capa 6={fmt(last.get('grad_norm_L6'))}, "
            f"ratio={fmt(last.get('grad_ratio_L1_L6'))}; "
            f"median ratio={fmt(ratio)} -> {verdict}."
        )
        lines.append(f"- Varianza de activaciones (último step registrado): {act_cells}.")
        lines.append("")
    lines.append(
        "Criterio de lectura (README §8): ratio Capa 1 / Capa 6 << 0.01 indica "
        "vanishing; crecimiento desproporcionado o NaN/Inf indica exploding; "
        "flujo estable se mantiene dentro de 0.1–10."
    )
    lines.append("")

    lines.append("## 9. Muestras de inferencia (greedy tau=0)")
    lines.append("")
    if not samples or not samples.get("runs"):
        lines.append("No hay `samples_step0_and_final.json` disponible.")
    else:
        smeta = samples.get("metadata", {})
        lines.append(
            f"Decodificación determinista: temperature={smeta.get('temperature')}, "
            f"top_p={smeta.get('top_p')}, top_k={smeta.get('top_k')} "
            f"({smeta.get('decoding', 'greedy')})."
        )
        lines.append("")
        for run_id, entry in samples.get("runs", {}).items():
            lines.append(f"### Corrida {run_id} ({domain_label(entry.get('domain'))})")
            lines.append("")
            step0 = {x["prompt"]: x["output"] for x in entry.get("step0", [])}
            final = {x["prompt"]: x["output"] for x in entry.get("final", [])}
            for prompt in entry.get("prompts", []):
                lines.append(f"- **Prompt:** `{prompt}`")
                lines.append(f"  - *Paso 0 (sin entrenar):* `{step0.get(prompt, '')}`")
                lines.append(f"  - *Final (Paso N):* `{final.get(prompt, '')}`")
            canary = entry.get("canary_prompt")
            if canary:
                lines.append(
                    f"- **Canary `{canary.get('prompt')}`:** step0=`{canary.get('step0_output')}` "
                    f"/ final=`{canary.get('final_output')}`"
                )
            lines.append("")

    lines.append("## 10. Fallos reales de validación (sin censura)")
    lines.append("")
    if not failures or not failures.get("failures"):
        lines.append("No hay `failures_10_real.json` disponible.")
    else:
        flist = failures.get("failures", [])
        lines.append(
            f"Total exportado: {len(flist)} fallos reales "
            f"(runs: {', '.join(failures.get('metadata', {}).get('source_runs', []))})."
        )
        lines.append("")
        for idx, f in enumerate(flist, start=1):
            lines.append(
                f"{idx}. **{f.get('run_id')}** — `{f.get('prompt')}` | gold=`{f.get('gold_target')}` | "
                f"raw=`{f.get('raw_model_output')}` | categoría=`{f.get('error_category')}`"
            )
        lines.append("")

    lines.append("## 11. Auditoría de ceros (A1) y datos")
    lines.append("")
    if zero_audit:
        zv = zero_audit.get("step_1_grad_variance", {})
        lines.append(
            f"- `zero_audit_A1.json`: all_parameters_zero_at_step0="
            f"`{fmt(zero_audit.get('all_parameters_zero_at_step0'))}`, "
            f"tensores listados={zero_audit.get('num_parameter_tensors_listed')}, "
            f"params únicos={zero_audit.get('num_unique_parameters')}, "
            f"step-1 max_row_grad_std=`{fmt(zv.get('max_row_grad_std'))}`, "
            f"nonzero_grad_params=`{zv.get('nonzero_grad_params')}`."
        )
    else:
        lines.append("- `zero_audit_A1.json`: no disponible.")
    if data_audit:
        ar = data_audit.get("arithmetic", {})
        nl = data_audit.get("nl", {})
        bpe = nl.get("bpe", {})
        lines.append(
            f"- Aritmética: train={ar.get('train')}, val={ar.get('val')}, "
            f"intersection={ar.get('train_val_full_intersection')}, "
            f"vocab={ar.get('vocab_size')}, max_input_len={ar.get('max_input_len_tokens')}."
        )
        lines.append(
            f"- NL: train_bytes={nl.get('train_bytes')}, val_bytes={nl.get('val_bytes')}, "
            f"val_fraction={fmt(nl.get('val_fraction'))}, "
            f"paragraph_sha_intersection={nl.get('train_val_paragraph_sha256_intersection')}, "
            f"val_docs={nl.get('val_document_ids')}."
        )
        lines.append(
            f"- BPE: vocab_size={bpe.get('vocab_size')}, "
            f"train_tokens={bpe.get('train_tokens')}, val_tokens={bpe.get('val_tokens')}, "
            f"trained_on=`{bpe.get('trained_on')}`."
        )
    lines.append("")

    lines.append("## 12. Nota de alcance")
    lines.append("")
    lines.append(
        "El modelo se instancia estrictamente desde configuración vacía con "
        "`nn.Module` puro (sin cargadores de checkpoints externos). El reporte "
        "final de Spark debe regenerarse con `report_builder.py` sobre los "
        "artefactos completos de las 5 corridas."
    )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Build EXP-01 Markdown report")
    parser.add_argument(
        "--input",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "results" / "results_EXP01.json"),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "results" / "report_EXP01.md"),
    )
    parser.add_argument("--samples", type=str, default=None)
    parser.add_argument("--failures", type=str, default=None)
    parser.add_argument("--zero-audit", type=str, default=None)
    parser.add_argument("--data-audit", type=str, default=None)
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = Path.cwd() / input_path
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = Path.cwd() / output_path
    results = json.loads(input_path.read_text(encoding="utf-8"))
    sibling_dir = input_path.parent

    def resolve(explicit, filename):
        if explicit:
            p = Path(explicit)
            return p if p.is_absolute() else Path.cwd() / p
        return sibling_dir / filename

    samples = load_json(resolve(args.samples, "samples_step0_and_final.json"))
    failures = load_json(resolve(args.failures, "failures_10_real.json"))
    zero_audit = load_json(resolve(args.zero_audit, "zero_audit_A1.json"))
    data_audit = load_json(resolve(args.data_audit, "data_audit.json"))

    report = build_report(results, samples, failures, zero_audit, data_audit)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(f"REPORT_OK: {output_path} ({len(report)} chars)")


if __name__ == "__main__":
    main()
