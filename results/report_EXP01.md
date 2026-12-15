# EXP-01 — Reporte de Resultados: Ruido Inicial, Simetría y Entrenamiento desde Cero

> **AVISO: DRY-RUN EVIDENCIA CPU (no métricas finales de Spark).** Los valores presentes provienen de una corrida de humo en CPU con pasos limitados y subconjunto de validación cuando se indica; no deben interpretarse como veredictos finales de H1-H3 ni como la corrida completa de 4,000 pasos en `dgx-spark`.

## Metadatos de reproducibilidad

| Campo | Valor |
| :--- | :--- |
| `git_commit` | `1942c6dc451c021344e501e75afeb0ce87c446d2` |
| `seed` | `42` |
| `torch_version` | `2.15.0+cpu` |
| `cuda_version` | `None` |
| `gpu_name` / `device` | `cpu` / `cpu` |
| `timestamp` | `2026-12-15T15:00:02.567857+00:00` |
| `split_hygiene_verified` | `true` |
| `dry_run` | `true` |
| `precision` | `float32` |
| `model_config` | `vocab_size=19`, `n_layers=6`, `d_model=256`, `n_heads=4`, `d_ff=1024`, `max_seq_len=128`, `tie_word_embeddings=True` |

## 6. Tabla comparativa de resultados

| Corrida | Inicialización | Dominio | Loss Inicial | Loss Final Train | Loss Final Val | Norma Grad (Capa 1 vs Capa 6) | Exactitud Tarea (%) | Diagnóstico Observado |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| A1 | — | — | Pending | Pending | Pending | Pending | Pending | No ejecutada en este dry-run (solo A3) |
| A2-High | — | — | Pending | Pending | Pending | Pending | Pending | No ejecutada en este dry-run (solo A3) |
| A2-Low | — | — | Pending | Pending | Pending | Pending | Pending | No ejecutada en este dry-run (solo A3) |
| A3 | Normal(0, std=0.02) + residual scale 1/sqrt(2*6)=1/sqrt(12) on attn.out_proj and ffn.proj_out; biases 0; LayerNorm 1/0 | Formal Aritmético | 3.028 | 1.544 | 1.574 [subset n=512] | L1=1.082 / L6=0.09148 (ratio=11.83; median_ratio=4.559) | 0% (token_acc=45.53%) [subset n=512] | DRY-RUN (50 steps, device=cpu, eval_size=512). val loss 3.028 -> 1.574; no final hypothesis verdict. |
| B1 | — | — | Pending | Pending | Pending | Pending | Pending | No ejecutada en este dry-run (solo A3) |

## 7. Telemetría de hardware y ejecución

| Corrida | Pasos | Batch | Params | Peak CUDA alloc (MB) | Peak CUDA reserved (MB) | Peak RSS (MB) | Wall time (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| A3 | 50/50 | 16 | 4776723 | 0 | 0 | 548.5 | 14.73 |

## 8. Interpretación cuantitativa de gradientes y activaciones

### A3

- Puntos de telemetría registrados: 6.
- Último paso registrado: step=50, train_loss=1.544, val_loss=1.574, is_nan_or_inf=false.
- Última norma L2: Capa 1=1.082, Capa 6=0.09148, ratio=11.83; median ratio=4.559 -> flujo estable dentro de 0.1–10.
- Varianza de activaciones (último step registrado): L1=0.2139, L2=0.7007, L3=1.271, L4=1.886, L5=2.585, L6=3.362.

Criterio de lectura (README §8): ratio Capa 1 / Capa 6 << 0.01 indica vanishing; crecimiento desproporcionado o NaN/Inf indica exploding; flujo estable se mantiene dentro de 0.1–10.

## 9. Muestras de inferencia (greedy tau=0)

Decodificación determinista: temperature=0.0, top_p=1.0, top_k=0 (greedy/argmax).

### Corrida A3 (Formal Aritmético)

- **Prompt:** `45 + 12 =`
  - *Paso 0 (sin entrenar):* `========`
  - *Final (Paso N):* ` 1444`
- **Prompt:** `128 + 64 =`
  - *Paso 0 (sin entrenar):* `========`
  - *Final (Paso N):* ` 144`
- **Prompt:** `9 * 7 =`
  - *Paso 0 (sin entrenar):* `========`
  - *Final (Paso N):* ` 14440`
- **Prompt:** `2 + 2 =`
  - *Paso 0 (sin entrenar):* `========`
  - *Final (Paso N):* ` 144440`
- **Prompt:** `17 - 5 =`
  - *Paso 0 (sin entrenar):* `========`
  - *Final (Paso N):* ` 14440`
- **Canary `2 + 2 =`:** step0=`========` / final=` 144440`

## 10. Fallos reales de validación (sin censura)

Total exportado: 10 fallos reales (runs: A3).

1. **A3** — `943 - 364 =` | gold=`579` | raw=` 144` | categoría=`arithmetic carry error`
2. **A3** — `548 + 119 =` | gold=`667` | raw=` 144` | categoría=`arithmetic carry error`
3. **A3** — `446 + 484 =` | gold=`930` | raw=` 144` | categoría=`arithmetic carry error`
4. **A3** — `582 - 352 =` | gold=`230` | raw=` 144` | categoría=`arithmetic carry error`
5. **A3** — `757 + 874 =` | gold=`1631` | raw=` 144` | categoría=`arithmetic carry error`
6. **A3** — `551 + 205 =` | gold=`756` | raw=` 144` | categoría=`arithmetic carry error`
7. **A3** — `80 * 96 =` | gold=`7680` | raw=` 1440` | categoría=`arithmetic carry error`
8. **A3** — `768 + 749 =` | gold=`1517` | raw=` 144` | categoría=`arithmetic carry error`
9. **A3** — `879 - 348 =` | gold=`531` | raw=` 144` | categoría=`arithmetic carry error`
10. **A3** — `16 + 576 =` | gold=`592` | raw=` 140` | categoría=`arithmetic carry error`

## 11. Auditoría de ceros (A1) y datos

- `zero_audit_A1.json`: all_parameters_zero_at_step0=`true`, tensores listados=78, params únicos=4776723, step-1 max_row_grad_std=`0`, nonzero_grad_params=`['lm_head.bias']`.
- Aritmética: train=40000, val=10000, intersection=0, vocab=19, max_input_len=16.
- NL: train_bytes=6482383, val_bytes=724937, val_fraction=0.1006, paragraph_sha_intersection=0, val_docs=['pg14944', 'pg44358', 'pg54791'].
- BPE: vocab_size=4096, train_tokens=1842372, val_tokens=221874, trained_on=`data/nl_train.txt`.

## 12. Nota de alcance

El modelo se instancia estrictamente desde configuración vacía con `nn.Module` puro (sin cargadores de checkpoints externos). El reporte final de Spark debe regenerarse con `report_builder.py` sobre los artefactos completos de las 5 corridas.
