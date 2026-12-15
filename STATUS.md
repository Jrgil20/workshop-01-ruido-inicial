# STATUS — EXP-01 (`workshop-01-ruido-inicial`)

Fecha: 2026-12-15. Estado: **pausado en Cold Staging; NO ejecutado en DGX Spark; sin dry-run final.**

## Objetivo
Ruido inicial, simetría y entrenamiento desde cero: Transformer causal FP32 (~4.78M params) en PyTorch puro para A1/A2-High/A2-Low/A3 (aritmética char-level) y B1 (corpus español + BPE-4096).

## Contenido preservado en este repo
- `README.md`, `spark-implementation-plan.md`
- `src/data_prep.py`, `src/model.py`, `src/exp01_runner.py`, `src/evaluate.py`
- `data/nl_raw_es.txt` (~7.5 MB, corpus español de dominio público)
- Pendientes: `src/report_builder.py`, splits aritméticos/BPE, auditoría de splits, dry-run CPU DRY-00, `requirements.lock`.

## Hallazgos del entorno (Spark)
- Spark sin DNS/Internet; instalación offline vía `~/lab-ia-local/wheelhouse` (torch 2.14.1 + CUDA 13.0 aarch64 ya disponible).
- `Qwen/*` no aplica: EXP-01 es from-scratch (`from_pretrained` prohibido).
- Nunca se levantó servidor; puerto asignado si hiciera falta: `127.0.0.1:8101`.

## Próximos pasos
1. Completar `report_builder.py`.
2. Ejecutar `data_prep.py` (40k/10k aritmética disjoint, NL 90/10 doc-level, BPE-4096 solo train) y asserts `train ∩ val = ∅`.
3. Correr DRY-00 CPU 50 steps → `results/dry_run_report.json`.
4. Fijar `requirements.lock` y sincronizar a Spark para Hot Burst.

## Actualización (cierre Cold Staging)

Cold Staging completado: scripts, datasets auditados, `requirements.lock` y `results/dry_run_report.json` presentes. Dry-run CPU/mock ejecutado; NO hubo ejecución real en Spark. Próximo paso: Hot Burst en `dgx-spark` cuando se retome.
