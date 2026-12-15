# EXP-01 — DGX Spark Implementation Plan

Technical implementation specification for **EXP-01: Initial Noise, Symmetry, and Training from Scratch** on `dgx-spark` (`spark-0fbc`, NVIDIA GB10 unified memory, CUDA 13.0, Ubuntu 24.04.5 `aarch64`).

---

## 1. Summary & Feasibility Verdict

| Field | Value |
| :--- | :--- |
| **Experiment ID** | `EXP-01` (Foundational — zero upstream experiment dependencies) |
| **Verdict** | **FEASIBLE (No architectural downscaling required)** |
| **Measured Available Memory** | `67 GiB` available (`121 GiB` total minus `~53 GiB` used, including active tenant at `~47.2 GiB` / `96%` GPU util) |
| **Safe Memory Ceiling** | `<= 60 GiB` unified memory |
| **Estimated Peak Memory (EXP-01)** | **`~1.8 GiB`** (`< 3%` of safe ceiling; FP32 weights + AdamW + activations + CUDA context) |
| **Estimated Spark Burst Time** | `20–35 min` under active shared-GPU contention (`10–15 min` if GPU becomes idle) |
| **Pretrained / Cached Models** | **Intentionally NOT used** — EXP-01 mandates pure `nn.Module` from-scratch instantiation with zero `.from_pretrained()` calls or Hub checkpoints |
| **HTTP Server Requirement** | **None** (direct PyTorch inference). If any temporary local inspection service is ever used, bind strictly to `127.0.0.1:8101` |

**Key Rationale:** EXP-01 trains a 5M–6M parameter causal Transformer in pure PyTorch. Memory pressure is negligible (`~1.8 GiB` vs. `60 GiB` ceiling). The primary operational constraint on `dgx-spark` is **shared GPU compute contention** (`96%` active tenant utilization) and **offline corpus/split hygiene** for Sub-experiment B.

---

## 2. Scale Adjustments vs. Spec

| Dimension | Original Spec | Spark Implementation Plan | Rationale |
| :--- | :--- | :--- | :--- |
| **Model Architecture** | 6 layers, `d_model=256`, `n_heads=4`, `d_ff=1024`, `max_seq_len=128`, Pre-LN, GELU (~5M–15M params) | **Unchanged** (~4.78M params in Sub-exp A; ~5.82M params in Sub-exp B with tied embeddings) | Fits comfortably within `< 2 GiB` unified memory; preserves exact spec hypotheses |
| **Floating-Point Precision** | Unspecified (FP16/FP32 discussed in theory) | **Strict FP32** (`torch.float32`, no AMP/BF16, no gradient clipping) | Prevents artificial FP16 underflow from masking `std=1e-4` gradients in A2-Low and ensures unmasked gradient explosion/NaN dynamics in A2-High |
| **A1 Zero-Init Scope** | Zero all `Linear` and `Embedding` weights/biases; audit `LayerNorm` | Zero **all** `Linear`, `Embedding`, and `LayerNorm` (`weight=0.0`, `bias=0.0`), plus full tensor zero-audit dump | Satisfies Section 7 audit check; prevents `LayerNorm` unit gain from breaking symmetry artificially while still allowing `lm_head.bias` to reflect token-frequency collapse |
| **Sub-exp A Dataset** | 50,000 arithmetic pairs (`+`, `-`, `*`), char-level, 80/20 split | **Unchanged**: 50,000 unique deduplicated pairs (`1–3` digit `+`/`-`, `1–2` digit `*`), char-level vocab (`~22` tokens), 40,000 train / 10,000 val | Guarantees zero train/val overlap and covers all spec test prompts (`"45 + 12 ="`, `"128 + 64 ="`, `"9 * 7 ="`) |
| **Sub-exp B Dataset & Tokenizer** | 5–10 MB natural language text (TinyStories or Wikipedia), BPE or bounded char-level, 90/10 split | **6–8 MB Spanish natural language corpus** (public-domain Spanish literature / Wikipedia plain-text slice staged offline), **train-only BPE (`vocab_size=4096`)**, 90/10 document-level split | Spec validation prompts (`"El cielo durante la tarde mostraba"`, `"La teoría principal sostiene que"`) are in Spanish; BPE-4096 yields ~1.1M–1.4M train tokens (~25–30 epochs in 4,000 steps) so the H3 `>100%` overfitting gap manifests cleanly within the 2 h budget |
| **Training Steps & Batch Size** | Same step count across A3 and B1; A2-High fails within 50 steps | `batch_size=64`, `seq_len=128` (`8,192` tok/step); **4,000 steps** for A1, A2-Low, A3, B1; **early-stop on NaN/Inf** for A2-High (max 500 steps) | Equalized compute budget between A3 (~6.4 epochs) and B1 (~25–30 epochs); keeps total Spark GPU burst under ~35 min even with 3x–4x shared-tenant slowdown |
| **DataLoader Workers & Pinning** | Unspecified | `num_workers=2`, `pin_memory=False` | Respects shared 20-core Arm CPU; avoids unnecessary pinned host buffers on GB10 unified coherent memory |

---

## 3. Environment Setup

Docker is unavailable (`permission denied` on `/var/run/docker.sock`) and system Python (`/usr/bin/python3`, `3.12.3`) has no ML packages. Do **not** touch `~/lora_venv` (active tenant).

### Workspace & Virtualenv Configuration

| Component | Specification |
| :--- | :--- |
| **Workspace Root** | `~/lab-ia-local/exp-01/` |
| **Virtualenv Path** | `~/lab-ia-local/exp-01/.venv` (created via `/usr/bin/python3 -m venv`) |
| **CUDA Path** | `export PATH="/usr/local/cuda-13.0/bin:$PATH"` (only if `nvcc` inspection is needed) |
| **PyTorch Wheel** | CUDA 13.0 / `cu128`+ compatible `aarch64` wheel (`torch` from PyTorch CUDA index for Linux `aarch64` / GB10 `sm_121`) |
| **Pinned Dependencies** | `torch`, `numpy`, `tokenizers` (for train-only BPE in B1), `matplotlib` (optional, post-lab offline) |
| **Lockfile** | `~/lab-ia-local/exp-01/requirements.lock` generated via `pip freeze > requirements.lock` before any training run |

### Deterministic Seeding Protocol

Apply identically at process start in every script (`seed = 42`):

```python
import os, random, numpy as np, torch

os.environ["PYTHONHASHSEED"] = "42"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

---

## 4. Directory Layout & Scripts

All files live under `~/lab-ia-local/exp-01/` (staged locally in the repo or workspace first, then synced to Spark):

```text
~/lab-ia-local/exp-01/
├── .venv/                         # Isolated Python 3.12 venv (EXP-01 only)
├── requirements.lock              # Exact pip freeze snapshot
├── data/
│   ├── arithmetic_train.jsonl     # 40,000 unique expressions (seed=42)
│   ├── arithmetic_val.jsonl       # 10,000 unique expressions (disjoint)
│   ├── nl_train.txt               # 90% Spanish NL corpus (~5.4–7.2 MB)
│   ├── nl_val.txt                 # 10% Spanish NL corpus (~0.6–0.8 MB, doc-disjoint)
│   └── bpe_nl_train_4096.json     # BPE tokenizer trained strictly on nl_train.txt
├── src/
│   ├── data_prep.py               # Generate arithmetic dataset, split NL corpus, train B1 BPE, verify zero leakage
│   ├── model.py                   # Pure nn.Module Causal Transformer + 4 explicit init schemes + zero-audit helper
│   ├── exp01_runner.py            # End-to-end training/telemetry loop for A1, A2-High, A2-Low, A3, B1
│   ├── evaluate.py                # Deterministic (tau=0) inference, Exact Match, canary prompts, 10 real failures
│   └── report_builder.py          # Render Markdown report + comparison table from results_EXP01.json
└── artifacts/
    ├── results_EXP01.json         # Consolidated metrics, time series, grad norms, activation variances, peak RAM
    ├── zero_audit_A1.json         # Complete list of tensors forced to 0.0 and verified min/max == 0.0
    ├── failures_10_real.json      # Exactly 10 uncensored real failures from A3 and B1
    ├── samples_step0_and_final.json # 5 raw step-0 + 5 post-train generations per run + canary prompt outputs
    ├── checkpoints/               # Minimal final state_dicts (~23 MB each; gitignored)
    └── report_EXP01.md            # Human-auditable Markdown report filling spec Section 6 template
```

| Script | Single Responsibility |
| :--- | :--- |
| `src/data_prep.py` | Build deduplicated arithmetic 40k/10k splits, split Spanish NL text at document boundaries (90/10), fit BPE-4096 strictly on `nl_train.txt`, assert `train ∩ val == ∅` |
| `src/model.py` | Define `CausalTransformer` (`nn.Module`, 6L/256d/4H/1024ff/Pre-LN/GELU) with zero external model imports; implement `init_zeros`, `init_normal(1.0)`, `init_normal(1e-4)`, and `init_calibrated(0.02, res_scale=1/sqrt(12))` |
| `src/exp01_runner.py` | Execute specified run(s), log train/val loss, L2 grad norms (Layer 1 vs. Layer 6 before `optimizer.step()`), activation variance per block (Layers 1–6), and peak unified memory |
| `src/evaluate.py` | Load final checkpoints, run greedy decoding (`tau=0`, `top_p=1.0`, `top_k=0`), compute arithmetic Exact Match & token accuracy, run spec + canary prompts, export 10 real failures |
| `src/report_builder.py` | Populate the spec Section 6 comparison table and narrative diagnostics from `results_EXP01.json` |

---

## 5. Run Matrix

Hardware budget reference: `67 GiB` available, **`<= 60 GiB` safe ceiling**. Every run uses `n_layers=6`, `d_model=256`, `n_heads=4`, `d_ff=1024`, `max_seq_len=128`, FP32, `AdamW(lr=5e-4, wd=0.01, betas=(0.9, 0.95))`, `batch_size=64`, `seed=42`, no gradient clipping.

| Run ID | Domain & Split | Init Scheme | Params | Steps | Est. Peak Unified Memory | Est. Wall Time (Shared GPU / Idle) | Expected Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DRY-00** | Arithmetic (1k subset) | Calibrated (`0.02 + ResScale`) | `4.78M` | `50` | `~0.6 GiB` (laptop CPU) | `~1–2 min` (CPU) | Pipeline, telemetry & split-hygiene verification |
| **A1** | Arithmetic (40k / 10k, char) | All weights & biases = `0.0` (incl. LayerNorm) | `4.78M` | `4,000` | **`~1.6 GiB`** (`<= 60 GiB`) | `4–7 min` / `1–2 min` | Flat loss near uniform entropy (`~ln(V)`), zero grad variance across neurons, constant-token loop |
| **A2-High** | Arithmetic (40k / 10k, char) | `Normal(0, std=1.0)` | `4.78M` | `<= 500` (stop on NaN/Inf) | **`~1.6 GiB`** (`<= 60 GiB`) | `< 1 min` / `< 15 s` | Activation variance explosion; loss divergence or NaN/Inf within first `50` steps |
| **A2-Low** | Arithmetic (40k / 10k, char) | `Normal(0, std=1e-4)` | `4.78M` | `4,000` | **`~1.6 GiB`** (`<= 60 GiB`) | `4–7 min` / `1–2 min` | Vanishing gradients (`‖g_L1‖ / ‖g_L6‖ <= 1e-4`); stalled loss reduction |
| **A3** | Arithmetic (40k / 10k, char) | `Normal(0, 0.02)` + `proj_out` scaled by `1/sqrt(12)` | `4.78M` | `4,000` | **`~1.6 GiB`** (`<= 60 GiB`) | `4–7 min` / `1–2 min` | Stable grad ratio (`0.1–10`); val Exact Match `> 90%` |
| **B1** | Spanish NL (~6–8 MB, 90/10, BPE-4096) | Same as A3 (`0.02 + ResScale`) | `5.82M` | `4,000` | **`~1.8 GiB`** (`<= 60 GiB`) | `5–8 min` / `1.5–2.5 min` | Severe overfitting (`(val_loss - train_loss) / train_loss > 100%`); incoherent generations on unseen prompts |

**Total Spark GPU Burst (A1 + A2-High + A2-Low + A3 + B1):** Peak memory **`<= 1.8 GiB`**, wall time **`~18–30 min`** under 96% shared-tenant load (`~6–9 min` if idle).

---

## 6. Execution Order (Cold Staging, Hot Burst)

Designed to fit cleanly inside a **`~2 h` total session** (`~45 min` Spark burst + offline staging/evaluation).

| Phase | Location | Target Duration | Actions | Exit Gate |
| :--- | :--- | :--- | :--- | :--- |
| **1. Cold Staging** | Offline laptop (CPU) | `30–40 min` | 1. Write `data_prep.py`, `model.py`, `exp01_runner.py`, `evaluate.py`, `report_builder.py`.<br>2. Prepare `nl_corpus.txt` (6–8 MB Spanish plain text).<br>3. Run `data_prep.py` and verify `train ∩ val == ∅` for both A and B.<br>4. Run `DRY-00` (50 steps on CPU) and verify `results_EXP01.json`, `zero_audit_A1.json`, and `tau=0` evaluation schema. | Zero schema errors; `train ∩ val == ∅` asserted; `DRY-00` produces valid JSON |
| **2. Spark Provisioning** | `dgx-spark` | `10–15 min` | 1. Create `~/lab-ia-local/exp-01/.venv`.<br>2. Install CUDA 13.0 / `aarch64` PyTorch + `numpy` + `tokenizers`.<br>3. Verify `torch.cuda.is_available()` on GB10 and `free -h` (`>= 50 GiB` available).<br>4. Freeze `requirements.lock` and record `git rev-parse HEAD`. | `torch.cuda.is_available() == True`; `requirements.lock` saved |
| **3. Hot Burst — Sub-exp A** | `dgx-spark` (GB10) | `15–22 min` | 1. Run `A2-High` first (fastest fail-fast check, `< 1 min`).<br>2. Run `A1` (zero init + symmetry audit).<br>3. Run `A2-Low` (vanishing gradient check).<br>4. Run `A3` (calibrated baseline — confirm `> 90%` Exact Match). | All 4 A-runs logged in `results_EXP01.json`; `A3` Exact Match `> 90%` |
| **4. Hot Burst — Sub-exp B & Eval** | `dgx-spark` (GB10) | `10–15 min` | 1. Run `B1` (4,000 steps on Spanish NL BPE-4096).<br>2. Run `evaluate.py` (`tau=0`) across all 5 checkpoints to generate `samples_step0_and_final.json` and `failures_10_real.json`.<br>3. Record peak memory & wall-clock summary. | `B1` completed; 10 real failures + canary outputs exported |
| **5. Post-Lab Offline Audit** | Offline laptop | `20–30 min` | 1. Copy `artifacts/` back to laptop.<br>2. Run `report_builder.py` to generate `report_EXP01.md`.<br>3. Execute the 6-point human audit checklist (Master Guide §6 + EXP-01 §7) and write personal conclusions in EXP-01 §8. | Complete auditable report with verified hypotheses H1–H3 |

---

## 7. Telemetry & Artifacts (Delegation Contract)

Every artifact required by Master Guide §6 and EXP-01 §5–§7:

| Artifact | Required Contents |
| :--- | :--- |
| **`artifacts/results_EXP01.json`** | `metadata` (`git_commit`, `seed=42`, `torch_version`, `cuda_version`, `gpu_name`, `timestamp`, `split_hygiene_verified`), per-run `time_series` (every `100` steps + steps `1..50` for A2-High: `step`, `train_loss`, `val_loss`, `grad_norm_L1`, `grad_norm_L6`, `grad_ratio_L1_L6`, `act_var_L1..L6`, `is_nan_or_inf`), `final_metrics` (`exact_match_pct`, `token_acc_pct`, `overfit_gap_pct`), `hardware` (`peak_cuda_allocated_mb`, `peak_cuda_reserved_mb`, `peak_rss_mb`, `wall_time_sec`) |
| **`artifacts/zero_audit_A1.json`** | List of every parameter tensor in A1 (`name`, `shape`, `min`, `max`, `abs_sum == 0.0` at step 0) plus step-1 per-neuron gradient variance (`max_row_grad_std == 0.0`) |
| **`artifacts/samples_step0_and_final.json`** | Greedy (`tau=0`) outputs for **5 step-0 (untrained)** and **5 post-train** prompts per run, explicitly including spec prompts (`"45 + 12 ="`, `"128 + 64 ="`, `"9 * 7 ="`, `"El cielo durante la tarde mostraba"`, `"La teoría principal sostiene que"`) + **canary prompt** (`"2 + 2 ="` for A; `"El agua hierve a"` for B) |
| **`artifacts/failures_10_real.json`** | **Exactly 10 uncensored real failure cases** from validation (prompt, gold target, raw model output, error category: arithmetic carry error / repetition loop / syntactic incoherence) |
| **`requirements.lock`** | Exact `pip freeze` output from `~/lab-ia-local/exp-01/.venv` |
| **`git_commit`** | Recorded `git rev-parse HEAD` of the experiment codebase inside `results_EXP01.json` and `report_EXP01.md` |

**Gradient Measurement Rule (EXP-01 §7):** Compute `param.grad.data.norm(2).item()` strictly **after** `loss.backward()` and **before** `optimizer.step()` and `optimizer.zero_grad()`. Log Layer 1 (`blocks.0.attn`) and Layer 6 (`blocks.5.attn`) separately.

---

## 8. Acceptance Checks Mapped to Hypotheses

| Hypothesis | Metric / Check | Exact Pass Threshold | Fail Condition / Action |
| :--- | :--- | :--- | :--- |
| **H1 (Symmetry Breaking — A1)** | 1. Step-0 zero audit<br>2. Per-neuron grad equality<br>3. Final val loss vs. uniform/unigram entropy<br>4. Greedy output degeneracy | 1. `abs_sum == 0.0` for 100% of A1 tensors<br>2. `max_row_grad_std == 0.0` across hidden layers<br>3. `val_loss` stays within `±5%` of unigram baseline (`~2.4–3.1` for char vocab) and Exact Match `== 0%`<br>4. Output repeats a single constant token | If hidden layers break symmetry or Exact Match `> 0%`, audit `LayerNorm` / `Embedding` init for non-zero defaults |
| **H2a (Exploding Noise — A2-High)** | 1. Divergence / NaN onset<br>2. Activation variance growth | 1. `NaN`/`Inf` in loss or grad norm (or loss `> 1e3` divergence) within first **`50` iterations**<br>2. `act_var_L6 / act_var_L1 >= 10^2` before divergence | If Pre-LN stabilizes FP32 beyond step 50, verify `clip_grad_norm_` is off and record exact step of divergence / saturation |
| **H2b (Vanishing Noise — A2-Low)** | 1. Layer 1 vs. Layer 6 grad norm ratio<br>2. Loss reduction | 1. `grad_norm_L1 / grad_norm_L6 <= 1e-4` (at least 4 orders of magnitude lower)<br>2. Final val Exact Match `< 5%` and negligible loss drop relative to A3 | If ratio `> 1e-4`, verify `std=1e-4` applied to all `Linear` + `Embedding` layers and no residual shortcut bypasses Layer 1 measurement |
| **H3a (Formal Domain Mastery — A3)** | 1. Gradient flow ratio<br>2. Validation Exact Match<br>3. Wall time | 1. `0.1 <= grad_norm_L1 / grad_norm_L6 <= 10.0` during steady training<br>2. Val Exact Match **`> 90.0%`** on held-out 10,000 arithmetic pairs<br>3. Converges in `< 20 min` (idle-equivalent; `< 30 min` shared) | If Exact Match `80–90%`, extend A3 to `6,000` steps (still `< 10 min`) and re-verify |
| **H3b (Natural Language Wall — B1)** | 1. Train/Val overfitting gap<br>2. Qualitative coherence on unseen prompts | 1. `(val_loss - train_loss) / train_loss > 1.00` (**`> 100%`** gap)<br>2. Unseen Spanish prompts produce incoherent / memorizing continuations | If gap `< 100%`, verify BPE-4096 token count (`~1.1M` train tokens) and run to `6,000` steps (~45 epochs) |
| **Audit Integrity (All Runs)** | 1. Zero pretrained weights<br>2. Split hygiene | 1. `grep -rn "from_pretrained" src/` returns 0 matches<br>2. `len(train ∩ val) == 0` logged for both A and B | Hard blocker — invalidate run and fix before reporting |

---

## 9. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
| :--- | :--- | :--- | :--- |
| **Shared-tenant GPU contention (`96%` util, `47.2 GiB` used)** | High (observed) | 2x–4x slower step times; noisy wall-clock benchmarks | Budget `35 min` for burst; log both wall time and `tokens/sec`; run `nvidia-smi` before/after each run to attribute slowdown; keep `batch_size=64` (small kernels, minimal contention footprint) |
| **Shared-tenant memory spike pushes available RAM below `5 GiB`** | Low | OOM kill on Spark (`0 GiB` swap) | EXP-01 peak is only `~1.8 GiB`; run `free -h` before each run and abort cleanly if available RAM `< 10 GiB`; never modify `~/lora_venv` |
| **PyTorch `aarch64` + CUDA 13.0 wheel mismatch on GB10** | Medium | `torch.cuda.is_available() == False` or `sm_121` kernel error | Install official PyTorch CUDA `cu128`+ / CUDA 13.0 `aarch64` wheel and run a 10-line GB10 matmul smoke test before launching EXP-01 |
| **Pre-LayerNorm + FP32 masks NaN in A2-High within 50 steps** | Medium | H2a appears partially softened (divergence without literal NaN) | Ensure zero gradient clipping; log both `NaN/Inf` flags and `loss > 50` / `act_var` explosion every step for steps `1..50`; document exact behavior transparently |
| **B1 under-overfits if char-level or corpus too large** | Medium | H3b `>100%` train/val gap not reached in 4,000 steps | Use `6 MB` Spanish corpus + train-only BPE (`vocab=4096`) -> `~1.1M` tokens (~25–30 epochs in 4,000 steps) to guarantee clear memorization vs. validation divergence |
| **Data leakage in B1 tokenizer or splits** | Low | Invalidates H3b audit | Split `nl_corpus.txt` by document boundary *before* training BPE; fit BPE strictly on `nl_train.txt`; assert zero SHA-256 paragraph hash intersection |

---

## 10. Commands Cheat-Sheet

> **Safety Rules:** Never use `sudo` or process-termination commands against shared tenants. Never touch `~/lora_venv`. Off-limits ports (`8080`, `8084`, `8085`, `8086`, `8090`) must never be bound; EXP-01 needs no server (assigned port if ever needed: `127.0.0.1:8101`).

### A. Pre-Flight Check on `dgx-spark`

```bash
free -h
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv
df -h ~
```

### B. Isolated Environment Setup (`~/lab-ia-local/exp-01/.venv`)

```bash
mkdir -p ~/lab-ia-local/exp-01/{data,src,artifacts/checkpoints}
cd ~/lab-ia-local/exp-01
/usr/bin/python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy tokenizers
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
python -m pip freeze > requirements.lock
```

### C. Data Preparation & Audit Checks

```bash
cd ~/lab-ia-local/exp-01
source .venv/bin/activate
python src/data_prep.py --seed 42 --arith-n 50000 --nl-input data/nl_raw_es.txt --bpe-vocab 4096
grep -rn "from_pretrained" src/ || echo "AUDIT OK: no pretrained calls"
```

### D. Dry-Run (Offline Laptop CPU) & Hot Burst (`dgx-spark` GB10)

```bash
# 1. Laptop CPU dry-run (before Spark burst)
python src/exp01_runner.py --run A3 --device cpu --max-steps 50 --batch-size 16 --dry-run

# 2. Spark Hot Burst (sequential, ~1.8 GiB peak unified memory)
cd ~/lab-ia-local/exp-01 && source .venv/bin/activate
python src/exp01_runner.py --run A2-High --device cuda --max-steps 500 --seed 42
python src/exp01_runner.py --run A1      --device cuda --max-steps 4000 --seed 42
python src/exp01_runner.py --run A2-Low  --device cuda --max-steps 4000 --seed 42
python src/exp01_runner.py --run A3      --device cuda --max-steps 4000 --seed 42
python src/exp01_runner.py --run B1      --device cuda --max-steps 4000 --seed 42
```

### E. Deterministic Evaluation (`tau=0`) & Report Generation

```bash
cd ~/lab-ia-local/exp-01 && source .venv/bin/activate
python src/evaluate.py --temperature 0.0 --artifacts-dir artifacts/
python src/report_builder.py --input artifacts/results_EXP01.json --output artifacts/report_EXP01.md
```
