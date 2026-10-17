# ASRN 1.0.0 — Release notes

*October 2026 · Alexis Calvario · Apache 2.0 · [Versión en español](RELEASE_NOTES_es.md)*

ASRN (Adaptive Sparse Recurrence Network) is a language-model layer that finds earlier occurrences of the current
context with learned hash tables (8 tables, 14-bit buckets, at most the 32 most recent bucket-mates per table) and
copies what came next. A data-dependent proper-time clock, per-n-gram Hawkes intensities and a repetition-run counter
feed a copy gate. Work per token in the bucketed attention is bounded (at most 8 × 32 candidates), and the activations
saved for the backward pass grow linearly with length.

1.0.0 is the first packaged release. It turns the v89 research code into an installable package, makes the
numerically protected layer the default, ships the benchmark against Mamba-2, RWKV-7 and a Transformer++ together
with its results, and moves the development history to `history/`.

Every number below comes from the repository: mainly `history/docs/ESTABILIDAD_Y_BANCO.md` (the stability and
benchmark report; its paths use the pre-1.0 layout, see [`history/README.md`](../history/README.md)),
[`results/banco_a100/`](../results/banco_a100/RESUMEN.md) and [`results/banco_cpu/`](../results/banco_cpu/RESUMEN.md)
(raw results), and `history/docs/` (v89 whitepaper and performance log). Code identifiers, comments and most of the
development documents are in Spanish.

---

## Highlights

- **An installable package.** `pip install .` gives `import asrn` (version `1.0.0`), `python -m asrn` and the
  `asrn-train` command. Python ≥ 3.11, PyTorch ≥ 2.9, NumPy. English aliases (`asrn.ASRNLayer`, `asrn.ASRNModel`,
  `asrn.create_model`, `asrn.train`, `asrn.generate`, `asrn.load`, …) name the same objects as the Spanish API.
- **The full test suite passes.** On CPU with PyTorch 2.14.1, 55 / 55 core tests and 18 / 18 tests of the stable layer
  and the package API. With PyTorch 2.11.0, the two `torch.compile` tests of the core are skipped (53 pass) and the
  stable suite passes 18 / 18 (see [Verification](#verification)).
- **The stable layer is the default.** `asrn.crear_modelo`, `asrn.crear_desde_config` and `asrn.cargar` return models
  whose ASRN layers are `CapaASRNEstable` with protection group A. They have the same parameters as the v89 layer and
  give the same numbers up to rounding (1.3·10⁻⁷ in the logits). Saved models load in either layer.
- **Six v89 numerical problems fixed, each one reproduced or measured first.** Causal leak through the −10⁹ mask
  (0.016 → 0 exactly on an A100). 32-bit clock that loses precision from ~1 M tokens and stops advancing on 16% of
  steps at 16 M. Score cancellation (output drift up to 8.8·10⁻² with the clock shifted by 10⁹ → 5.5·10⁻⁸, constant).
  Unbounded β leading to NaN. Clock projection in 16 bits under autocast. TF32 on the clock projection (2.0 units of
  clock error → 1.2·10⁻¹⁰). Measured cost on an A100: +3% time at 262,144 tokens and +4–5% memory (measured before
  the TF32-proof clock projection was added).
- **The Triton kernels carried over from v89** (bucketed attention without atomics, associative scan) ship unchanged;
  the bucket-attention kernels now have an `ESTABLE` compile-time mode with a two-part (hi/lo) clock and an exact mask.
  With the kernel, the layer saves 20 KB per token for the backward pass (d = 512, fp32), against 44 KB on the PyTorch
  path.
- **A new benchmark against the official rivals** on an NVIDIA A100-SXM4-80GB: official Mamba-2 (`mamba_ssm`),
  official RWKV-7 (`flash-linear-attention`) and our own Transformer++ (Llama recipe with FlashAttention-2). Nothing was
  compiled.
  - **Where ASRN came out ahead:** throughput on long sequences (a ~50 M model trains at 170–173k tokens/s from 1k to
    32k tokens, which is 2.17× Transformer++ at 32k, 1.5× Mamba-2 run unfused and 3.5–3.8× RWKV-7). Long single layers
    (22.5× attention and 2.7× a Mamba-2 block at 262k tokens). Exact recall beyond the training length (copy at 4×,
    MQAR with 2× and 4× the pairs). WikiText-103 perplexity at this small budget.
  - **Where it did not:** short inputs (a ~12 ms floor per layer), memory per layer, generation (slowest of the four),
    learning copy quickly within the training length, and how reliably it learns copy at all.
- **Flat throughput with length, and the tooling to scale.** A ~50 M-parameter model trains at a flat 170–173k tokens/s
  from 1,024 to 32,768 tokens per sequence on a single A100. To go beyond 100 M parameters, the release includes
  `examples/train_100m/`, a ready-to-run Colab kit for a 103.5 M-parameter model on FineWeb, and FSDP2 sharding
  (`repartir_fsdp`), covered by a two-process FSDP test on CPU and a one-process NCCL check on the A100.
- **A clear map of the evidence.** The layer separates *where to copy* (bucketed sparse attention: learned hash tables,
  candidate windows, and scores with exact suffix, confirmation and the time term) from *whether to copy and when to
  stop* (the gate, the proper-time clock and the Hawkes/streak signals). On copy and MQAR, where every evaluated
  position requires copying, the retrieval core is sufficient on its own, and without the ASRN layer both tasks stay at
  chance. The regulation mechanisms are non-intrusive there: with them ASRN reaches 99.9% and 98.5%, and removing them
  one at a time leaves the accuracy of the runs that learned within seed variation. Their active role is validated in a
  controlled synthetic bounded-quotation experiment run with the 1.0 layer (3 seeds), where, without explicit
  supervision, they keep the longest written repetition streak at 10 tokens, as in the real text, against 21–27 when the
  Hawkes and streak signals or the gate's signals are removed. Log-sum-exp table mixing (`mezcla_lse`) is a candidate,
  not adopted in 1.0. See [Known issues & limitations](#known-issues--limitations).

---

## What's in 1.0

### Layout

| Path | Contents |
|---|---|
| `asrn/nucleo.py` | The core: the former `asrn_v89.py`. Includes `CapaASRN` and its Triton kernels (including the `ESTABLE` mode), `BloqueLocal`, `ModeloASRN`, `ConfigASRN` / `TALLAS` / `para_parametros`, `entrenar`, `evaluar`, `escribir`, `guardar` / `cargar`, FSDP (`repartir_fsdp`, `materializar`), `compilar_partes`, `PasoGrafado` and the command line |
| `asrn/estable.py` | The former `asrn_estable.py`: `CapaASRNEstable`, `Protecciones`, `_ProyeccionIEEE`, `_TiempoRelativo`, `convertir()`, `RecorteDinamico` |
| `asrn/__init__.py` | The public API (stable layer by default), with English aliases of the same objects (`ASRNLayer`, `ASRNCoreLayer`, `ASRNModel`, `ASRNConfig`, `LocalBlock`, `Protections`, `DynamicClip`, `create_model`, `create_from_config`, `convert`, `train`, `evaluate`, `generate`, `save`, `load`); `__version__ = '1.0.0'` |
| `asrn/__main__.py` | `python -m asrn` and the `asrn-train` console script: the core command line with the stable layer |
| `pyproject.toml`, `requirements.txt` | `pip install .`; Python ≥ 3.11, `torch>=2.9`, `numpy`; extra `[bench]` |
| `tests/` | `test_nucleo.py` (55 tests of the core), `test_estable.py` (18 tests of the stable layer, the package API and the English aliases), `verificar_gpu.py` (7 GPU checks) |
| [`benchmarks/`](../benchmarks/README.md) | The benchmark: `asrn_colab.ipynb` (the one Colab notebook: every test, the A100 benchmark and the quotation experiment, with PyTorch 2.14), `banco_asrn.py`, `banco_gpu.py`, `banco_modelos.py`, `modelos_oficiales.py` (the rivals), `rivales_lineales.py` (fallback reimplementations), `builders/` (notebook builders). Also `experimento_citas.py`: the bounded-quotation experiment ported to the 1.0 stable layer (full layer against `sin_hawkes_racha`, `puerta_sin_senales`, `sin_puerta` and `sin_reloj`; 3 seeds, CPU or GPU) |
| [`results/`](../results/README.md) | `banco_a100/` (A100 runs of 9 and 11 October 2026: `resultados.json`, `RESUMEN.md`, charts), `banco_cpu/` (exact cost, CPU latency and generation, small-scale copy) and `citas/` (per-seed logs and results of `benchmarks/experimento_citas.py`) |
| [`examples/train_100m/`](../examples/train_100m/README.md) | A ready-to-run kit to train a 103.5 M-parameter ASRN on FineWeb in Colab with `import asrn`; its first run is on the [roadmap](#roadmap--future-work-v11) |
| [`paper/`](../paper/README.md) | LaTeX paper drafts (English and Spanish); their figures use the v89 GPU runs |
| [`history/`](../history/README.md) | Development history of the v89 cycle (`docs/`, `experiments/`, `probes/`, `results/`); not part of the release (see [Breaking changes](#breaking-changes--migration)) |
| `docs/` | These release notes, [`ARCHITECTURE.md`](ARCHITECTURE.md) and [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md), each with its Spanish version (`_es.md`) |

[`ARCHITECTURE.md`](ARCHITECTURE.md) / [`ARCHITECTURE_es.md`](ARCHITECTURE_es.md) describe how the layer works, and
[`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) gives the full analysis.

### Install and use

```bash
pip install .                 # installs the asrn package only; tests and benchmarks run from the checkout
pip install ".[bench]"        # + flash-linear-attention, datasets, tiktoken, einops, matplotlib (mamba-ssm separately)
```

```python
import asrn
modelo = asrn.crear_modelo(V=8000, d=256, n_capas=8)            # ASRN layers are CapaASRNEstable, group A
asrn.entrenar(modelo, piezas, validacion=piezas_val, guardar_en='modelo.pt',
              recorte=asrn.RecorteDinamico(modelo))             # optional per-group gradient clipping
secuencias, _ = asrn.escribir(asrn.cargar('modelo.pt'), inicio, n_nuevos=200, devolver_logits=False)
```

```bash
python -m asrn --datos piezas.pt --V 8000 --guardar modelo.pt     # same as: asrn-train ...
python -m asrn --datos piezas.pt --parametros 50m --V 32000       # any size, as in v89
torchrun --nproc_per_node=8 -m asrn --fsdp --talla 1b ...         # several GPUs
python -m asrn.nucleo ...                                          # same command line, core layer without protections
```

### The stable layer by default

| Call | Result |
|---|---|
| `asrn.crear_modelo(...)`, `asrn.crear_desde_config(...)` (also on `'meta'`), `asrn.cargar(...)` | `ModeloASRN` with `CapaASRNEstable` and `Protecciones()` (group A). For the same seed, the weights are identical to `asrn.nucleo.crear_modelo` |
| `protecciones=asrn.Protecciones.textos_largos(L)` | Group A + group B, meant for training from scratch on long texts |
| `protecciones=asrn.Protecciones.ninguna()` | No protections: bit-identical to the core layer (CPU test, logits and gradients) |
| `asrn.convertir(modelo, protecciones)` | Converts the ASRN layers of any `ModeloASRN` in place, keeping its weights |
| `asrn.RecorteDinamico(modelo)` | Opt-in per-group gradient clipping, passed as `recorte=` to `entrenar()`. Neither the default `entrenar()` (global clip at 1.0) nor the command line uses it |

The package also exports `entrenar`, `evaluar`, `escribir`, `guardar`, `ConfigASRN`, `TALLAS`, `CapaASRN`,
`CapaASRNEstable`, `BloqueLocal`, `ModeloASRN`, `PasoGrafado`, `inicializar`, `materializar`, `repartir_fsdp`,
`esta_repartido`, `pesos_completos`, `compilar_partes`, `crear_optimizador`, `tasa_aprendizaje`, `leer_piezas`,
`leer_cantidad`, `firmas_de_piezas`, `escaneo`, and the modules `nucleo` and `estable`.

---

## Kernel improvements carried from v89

The core layer's compute is the same as in v89. The improvements listed here were made during the v89 cycle and ship
in 1.0. The `ESTABLE` mode is the new part.

**Bucketed attention in Triton** (`_casilleros_ida` / `_casilleros_vuelta`).
- One program runs per (batch row × table, block of 32 queries in that table's bucket order). It reads its queries
  and 64 keys directly in text order and builds the scores in SRAM with two `tl.dot`, the suffix weight, the time
  kernel and the mask. It applies a 32-bit softmax and writes each output to its position in the text.
- The backward pass recomputes the scores, as FlashAttention does, and saves only the inputs.
- The backward pass uses no atomics. Each key gradient is written to its own slot for each of its two windows and
  summed afterwards, so the result is deterministic. In the v89 cycle, removing the atomics took the backward kernel
  from 6.4 to 0.99 ms at 16,384 tokens (A100 40 GB).
- `ASRN_TRITON_CASILLEROS=0` turns this kernel off, and `ASRN_TRITON=0` turns off all the kernels. The PyTorch
  implementation remains the reference and the fallback on CPU or without Triton.

**Associative scan in Triton** (`_escaneo_kernel`).
- This scan computes Hawkes and the run counter: S_i = a_i S_{i−1} + b_i with a_i ∈ [0, 1], composed as
  (a₁, b₁)∘(a₂, b₂) = (a₁a₂, a₂b₁ + b₂). The kernel runs one program per row, in blocks of 1,024 with
  `tl.associative_scan` and a carry between blocks. The backward pass is the same kernel run right to left.
- About 290 PyTorch operations per layer became about 6.
- Also from v89: `_Tomar` replaced an atomic `index_add_` that took half of the layer's GPU time at 16,384 tokens
  (18.4 of 36.6 ms).

**`ESTABLE` mode (new for the stable layer).** `ESTABLE` is a `tl.constexpr` parameter of the two bucket-attention
kernels (`_casilleros_ida`, `_casilleros_vuelta`); the scan kernel has no such mode. With it off, the compiled kernel is
the one v89 had.
- **Two-part clock.** B arrives as the high and low 32-bit halves of a 64-bit clock. The time term uses
  dt = (B_k − B_q)_hi + (B_k − B_q)_lo, taken *before* multiplying by the rate. Between nearby tokens the high
  difference is exact (Sterbenz lemma), and the low part corrects the rounding. Cost: 4 more bytes read per query and
  key.
- **Exact mask.** The softmax maximum is taken over valid keys only, and invalid keys get weight exactly 0.
- **Verified with the Triton interpreter on CPU.** The kernel matches the stable PyTorch path in forward and backward,
  in fp32 and bf16. It shows no leak, and its output changes by at most 8·10⁻⁸ with the clock shifted by up to 10⁹.
- **Compiled on the A100, TF32 off.** It matches PyTorch to 4.9·10⁻⁸ in the output and 4.2·10⁻⁶ in the worst gradient
  (fp32; 5.3·10⁻⁶ in the second run). In bf16 it is 0.096 from the fp32 answer, against 0.091–0.107 for PyTorch in bf16:
  the same order of error.

**Memory.**
- With the kernel, the layer saves 20.1 KB per token for the backward pass (20.2 KB for the stable layer), against
  43.8 KB on the PyTorch path (43.9 KB). These figures are for d = 512 and fp32, are constant with length, and were
  measured with autograd hooks.
- Since v86 the layer's tensor flow avoids three avoidable copies. Saved activations dropped by **44% versus v85**
  (55.3 → 30.9 floats per token in units of d, d = 256) with the same math, so saved memory stays O(N).

**Compute per token is constant** (`FlopCounterMode`, d = 512, forward and backward). The ASRN layer costs 5.19, 5.14
and 5.13 MFLOP per token at 1k, 4k and 16k tokens. An attention layer costs 9.44, 18.87 and 56.62.

**Measured speed on the A100** (PyTorch 2.11, CUDA 13.0, bf16, nothing compiled):

| One layer, d = 512, batch 1, forward + backward (ms) | 1,024 | 4,096 | 16,384 | 65,536 | 262,144 |
|---|---|---|---|---|---|
| ASRN (stable layer) | 12.2 | 11.9 | 12.1 | 19.3 | 66.2 |
| Transformer++ attention (FlashAttention-2) | 3.2 | 3.3 | 9.9 | 101.5 | 1,488.9 |
| Mamba-2 block (`mamba_ssm`, without `causal-conv1d`) | 7.7 | 7.8 | 11.1 | 35.3 | 180.9 |
| RWKV-7 (`flash-linear-attention`) | 11.2 | 12.0 | 35.3 | 131.4 | 519.7 |
| Peak memory, ASRN / T++ / Mamba-2 / RWKV-7 (GB) | 0.04 / 0.02 / 0.05 / 0.08 | 0.17 / 0.09 / 0.16 / 0.33 | 0.68 / 0.34 / 0.55 / 1.32 | 2.7 / 1.4 / 2.1 / 5.3 | 10.9 / 5.5 / 8.5 / 21.1 |

| ~50 M model, 32,768 tokens per step (tokens/s; peak GB) | 1,024 | 4,096 | 16,384 | 32,768 |
|---|---|---|---|---|
| ASRN (50.7 M) | 173,346 (23.5) | 172,431 (23.5) | 170,474 (23.5) | 170,460 (23.5) |
| Transformer++ (51.0 M) | 182,654 (25.5) | 161,049 (25.5) | 110,493 (25.5) | 78,378 (25.6) |
| Mamba-2 (51.2 M) | 116,745 (26.4) | 116,766 (26.4) | 115,221 (26.4) | 113,211 (26.4) |
| RWKV-7 (51.1 M) | 49,431 (30.5) | 49,127 (30.5) | 47,513 (30.5) | 45,143 (30.5) |

What the tables show:
- **Single layer.** Up to 16k tokens ASRN sits on a flat ~12 ms floor. It is among the slowest there, and
  FlashAttention-2 is 3.6–3.8× faster at 1–4k. From about 19k tokens it is faster than attention and the Mamba-2 block.
  At 262,144 tokens it is 22.5× faster than attention, 2.7× faster than the Mamba-2 block and 7.8× faster than RWKV-7,
  using 2.0× and 1.3× the memory of the first two and about half of RWKV-7's (~40 KB per token, against 20, 31 and 79).
- **Whole model.** ASRN loses 1.7% of its throughput from 1,024 to 32,768 tokens, against 57% for Transformer++. It
  overtakes Transformer++ between 1k and 4k tokens (Transformer++ is 5% faster at 1,024, ASRN is 2.17× faster at 32,768).
  It is 1.5× faster than Mamba-2 at every length and 3.5–3.8× faster than RWKV-7.

Caveats that change how to read these numbers:
- **Nothing was compiled.** Compiling this model needs PyTorch ≥ 2.14, and the A100 ran 2.11.
- **Mamba-2 ran without `causal-conv1d`.** It used its unfused path, so its numbers are pessimistic and every
  ASRN-versus-Mamba-2 speedup is an upper bound.
- **The single-layer rows are different units.** The ASRN row is only its mixing layer (0.65 M parameters). The
  Transformer++ row is attention with RMSNorm (1.05 M, no SwiGLU). The Mamba-2 row is its whole block (1.72 M,
  2.6× the ASRN layer). With whole models the ASRN-to-Mamba-2 ratio is 1.5×.
- **Transformer++ is our implementation.** It follows the Llama recipe with FlashAttention-2 through SDPA, but
  RMSNorm, RoPE and SwiGLU are separate PyTorch operations, not fused.
- **One run per point.** Each time is the median of 2–5 repetitions within that run.

The ~12 ms floor is very probably the cost of launching many small operations (this run was not profiled). Earlier in
the project, recording the step as a CUDA Graph (`PasoGrafado`) took one layer at 1,024 tokens from 11.4 to 1.6 ms
(A100 40 GB). The same-session speed log of the v89 cycle (A100 40 GB, PyTorch 2.14.1, core 50 M model, 1,024 × 32
tokens) shows the whole speed-up: 44,879 tokens/s before the speed work, 147,548 with the kernels (one ASRN layer per
block), 171,235 with the current recipe (one every two blocks) and 214,536 with `compilar_partes`. The compiled
Transformer reached 271,582 in that session.

---

## Stability

The stable layer (`asrn/estable.py`) subclasses the core layer with the same parameters and names. It rewrites the
forward pass with the protections below. In the normal regime it gives the same numbers as v89 up to rounding
(1.3·10⁻⁷ in the logits).

### Each fixed v89 problem, with before and after measurements

| Problem in v89 | Before (v89) | After (stable layer) | Protection |
|---|---|---|---|
| **Causal leak through the −10⁹ mask.** The mask is a score of −10⁹, not −∞. If every valid score falls below it (a huge time kernel), the softmax sends its mass to invalid keys, including the query itself (which copies the *next* token) and later tokens | The future changes the past: 0.016 with γ = 10⁹ and 0.075 with γ = 10¹¹ (CPU, PyTorch and kernel alike); 0.016 with the compiled kernel on the A100 | 0 exactly, on CPU and on the A100. Also in step-by-step generation | `mascara_exacta` |
| **32-bit clock: precision loss and stall.** B_t = Σβ is a 32-bit running sum, and its mantissa limits the step (0.06 at B = 2²⁰, 1 at 2²⁴) | Error of B_t − B_{t−1} with CUDA `cumsum` on the A100: 2.2% at 2²⁰ (1 M), 8.6% at 2²² (4 M), 50% at 2²⁴ (16 M), 100% at 2²⁵. The clock stops on 0.03%, 1.1%, 16% and 37% of the steps | Accumulated in 64 bits. In the 2²⁵-token test every step advances by β (relative error < 10⁻⁶), while the 32-bit sum stalls on more than 20% of the last 2²² steps | `reloj_64` |
| **Score cancellation.** v89 computes (log α_k + rate·B_k) − rate·B_q: two large numbers subtracted after the score is added. Only clock differences should matter | Change in the output with the clock shifted (A100, TF32 off): 9.4·10⁻⁵ at 10⁶, 2.8·10⁻³ at 1.6·10⁷, 8.8·10⁻² at 10⁹. CPU: 1.2·10⁻⁴, 2.8·10⁻³, 7.8·10⁻² | 5.5·10⁻⁸, identical for all three shifts, on CPU and on the A100 with TF32 off. A constant fixed rounding difference, not drift. With TF32 on it was 3.55·10⁻⁶, also constant: TF32 in the products after the time term | `reloj_64` (the difference is taken in 64 bits before multiplying, `_TiempoRelativo`; hi/lo in the kernel) |
| **Unbounded β → NaN.** β = softplus(·) has no ceiling | With broken weights B passes 3.4·10³⁸ within a few tokens, and the time kernel gives ∞ − ∞ = NaN across the layer | Output and gradient stay finite | `beta_max = 10⁴` |
| **Clock projection in 16 bits.** To save a read, v89 computes w·ĥ in the same matmul as Qc/Kc, under autocast | In bf16, β has about 3 significant digits and the error accumulates in B: 0.39, 0.65, 0.93 and 1.27 units after 512, 1,024, 2,048 and 4,096 tokens (d = 64); 3.3 after 4,096 (d = 512). In fp16 the sum can overflow (deduced, not measured). This was listed as open in v89 | The projection runs in 32 bits. The test requires B's error to be at least 10× smaller than on the 16-bit path | `reloj_64` |
| **TF32 on the clock projection.** `entrenar()` and the notebook turn on `allow_tf32`, so an "fp32" matmul uses 10 mantissa bits | B_t in fp32 changes by up to 2.0 units over 65,536 tokens (d = 512, A100) when TF32 is switched on | 1.2·10⁻¹⁰: on GPU the clock is projected with `_ProyeccionIEEE` (elementwise multiply-add, ~2d operations per token) | `reloj_64` |

When this matters: the clock degrades from about 1 M tokens and stops advancing from about 16 M. How much that
changes the output depends on γ. On a 2²⁰-token layer (forward only, d = 64, bf16) the v89 and stable outputs stayed
within 8.2·10⁻⁴ (under 0.1%). That figure mixes the clock, v89's bf16 projection, the mask and rounding, and does not
isolate the drift.

### Protection groups

`mascara_exacta`, `reloj_64` and `beta_max` respond to failures that were measured. `log_alfa_min`, `mejor_max`,
`tope_puerta` and `kappa_min` are **preventive**: the failure they avoid is deduced from the code and was not
measured. `log_alfa_min` and `mejor_max` have no dedicated test.

| Protection | Group | Failure it prevents | Cost |
|---|---|---|---|
| `mascara_exacta` | A (on) | Causal leak (PyTorch, kernel and generation) | None: the same bits in the normal regime |
| `reloj_64` | A (on) | Clock precision, cancellation, stall, 16-bit and TF32 projection | 8 bytes per token for B instead of 4; +4 B read per query and key in the kernel; 2 columns of a true 32-bit product |
| `beta_max = 10⁴` | A (on) | Infinite clock → NaN | None in practice (far above normal values) |
| `log_alfa_min = −30` | A (on) | log α → −∞, another way to fall below −10⁹ (preventive) | None |
| `mejor_max = 10⁴` | A (on) | A −10⁹ entering the gate through the `mejor` signal (preventive) | None |
| `tope_puerta = 10` | B (off) | Gate saturation from signals outside the training range (preventive) | Changes the gate: logit → c·tanh(logit / c) |
| `kappa_min = 1/(4·L_train)` | B (off) | With κ → 0, λ grows with text length (preventive; in the gradient probe, log(1 + λ) stayed flat from 256 to 65,536 tokens) | Changes Hawkes: bounded maximum memory |

Group A is on by default and does not change the function. Group B changes the function. It is off by default, so
saved models give the same results, and is meant for training from scratch on long texts
(`Protecciones.textos_largos(L)`).

**What was deliberately not added.** The per-table softmax is already stable, because it subtracts the maximum in
32 bits. LayerNorm runs in 32 bits with ε = 10⁻⁵. Gradient protection for the clock was not needed either: the
hypothesis that the clock gradient grows with length was tested and rejected (flat norms from 256 to 65,536 tokens).
There is no `nan_to_num` inside the layer, so that `entrenar()` can still detect a NaN and skip the step.

### `RecorteDinamico`

`RecorteDinamico` clips gradients per group, with an adaptive threshold.
- **Groups:** the clock and rates, the gate, and the rest. Each group keeps an exponential moving average of its norm
  and of its square.
- **Threshold:** min(`tope`, μ + z·σ) after a warm-up (defaults `tope=1.0`, `z=3.0`, `beta=0.98`, `calentar=50`). Only
  the group that exceeds it is scaled.
- **Averages:** they update with the clipped norm, so a spike does not raise the next threshold, and never with a NaN.
  Nothing is synchronized with the GPU.
- **Why:** with one global clip, a spike in a few numbers (the clock, γ) shrinks the whole model's gradient for that
  step.
- **Tested:** with a 10⁴ spike in the clock, only the clock group is clipped and the "rest" group is unchanged bit for
  bit. The gate group is not checked.
- **Not tested:** with FSDP. Its history is not saved in checkpoints, so it warms up again after resuming.

### Costs

- **Time and memory (A100, group A).** These were measured before `_ProyeccionIEEE` existed and have not been
  re-measured since. Time is the same as v89 within noise on short inputs and +3% at 262,144 tokens. Memory is +4–5% at every
  length, because ĥ was saved in 32 bits for the clock.
- **Saved bytes per token.** 43.9 against 43.8 KB on the PyTorch path, and 20.2 against 20.1 KB with the kernel.
- **One layer with 2²⁰ tokens** (forward only, d = 64, bf16). v89: 35.2 ms and 2.185 GB. Stable layer: 36.3 ms (32.4 ms
  in the second run, with `_ProyeccionIEEE`) and 2.198 GB, which is +12 bytes per token. These are single measurements,
  and the time differences are noise.
- **Group B** showed no measurable cost and no measurable effect in the ablation (copy and MQAR, 3 seeds).

---

## Problems resolved from v89 and the development cycle

**In the layer (v89 → 1.0).** The six numerical problems in the Stability table: causal leak, 32-bit clock precision
and stall, score cancellation, unbounded β, 16-bit clock projection (listed as "still open" in the v89 review), and
TF32 on the clock projection.

**Found and fixed while building the 1.0 benchmark:**

| Problem | Effect | Fix |
|---|---|---|
| `FlopCounterMode` miscounts the backward pass of a grouped convolution (Mamba-2's depthwise conv, 1,152 groups) | It assigned 10.7 MFLOP per token to that convolution, about 1,000× the real cost. The first cost table gave Mamba-2 22.1 MFLOP/token | `banco_asrn.py` uses a formula that accounts for groups (it matches PyTorch on a dense convolution). Mamba-2: **22.1 → 11.48 MFLOP/token**; the other rows are unchanged |
| The RWKV-7 wrapper built a one-layer model, and `flash-linear-attention` divides by (layers − 1) at initialization | `ZeroDivisionError` stopped RWKV-7 in every section of the 9 October run | RWKV-7 is built with at least 2 layers (the single-layer figure is the first layer of a two-layer model). The 11 October run added RWKV-7 to all six sections |
| `mezcla_lse` ablation variant (experimental, not part of 1.0) | Loss became NaN on MQAR from step 400, because of an implementation error in that variant | The mask is applied before `exp`, and there is no softmax over rows without candidates. The MQAR row of this variant (0.0% in `results/banco_a100/`) does not count in the analysis |
| Transformer++ prefix in the generation benchmark | The wrapper computed logits for every prefix position (65,536 × 32,768 logits, 4.3 GB in bf16), while the other models computed only the last. This inflates its prefix time and generation memory; its per-token time is unaffected | Only the last position is computed now |
| `test_convertir_guardar_cargar` on the A100 | Failed: the loaded model went to the GPU and was compared on the CPU (a bug in the test, not the library) | The test loads on `'cpu'` |
| The stable layer's clock projection could go through TF32 (first A100 run) | The protection was weaker than intended on GPU | `_ProyeccionIEEE` (second run: 1.2·10⁻¹⁰) |
| The stable layer's constant 3.55·10⁻⁶ under a clock shift had no confirmed cause | It could have been mistaken for clock drift | The numerical tests now run with TF32 off. The second run gave 5.5·10⁻⁸, constant, which confirms TF32 in the matmuls after the time term |
| `test_entrenar_aprende_a_copiar_y_reanuda` on the Colab A100 machine (PyTorch 2.11) | Failed from the fifth GPU run (core code `d9927a1bba79`; it passed with 2.11 in runs 2–4): copy loss 4.19 after 600 steps, against a threshold of 1.5. The test trains on the CPU, and at its learning rate of 3e-3, leaving the initial copy plateau (ln 63 ≈ 4.14) within 600 steps depended on the order of floating-point sums (thread count, MKL instruction set, PyTorch version). Reproduced off Colab with PyTorch 2.11 on 6 and 12 CPU threads (4.19–4.20); with 2.14.1, model seed 6 also stayed on the plateau (4.22–4.23), even with 1,000 steps (4.28) | The test trains at 6e-3, with the same steps, batch, threshold and resume check. It left the plateau by step 250 in every case tried: 22 runs, model seeds 0–7 on 4 threads and 0–3 on 12 threads with PyTorch 2.14.1; seeds 0–3 on 12 threads, 0–3 on 6 threads with MKL set to AVX-512 and 0–1 on 12 threads with ATen and MKL set to AVX2 with PyTorch 2.11.0; final copy loss 0.118–0.159 |

**Already fixed during the v89 cycle (part of the core in 1.0):**
- NumPy is now a declared dependency, needed for sharded saving. The minimum PyTorch is 2.9: with 2.6 FSDP fails, and
  with 2.7–2.8 the sharded gradient norm comes out doubled under gloo.
- Resuming in fp16 from bf16 or fp32 training failed when loading the gradient scaler. It is fixed.
- `escribir()` edge cases are fixed: `top_p=0`, `no_repetir_ngramas` banning every token, and tokens outside the
  vocabulary.
- Several silent misconfigurations now warn or fail clearly, including `torchrun` without `--fsdp` and impossible
  `para_parametros` targets.
- FSDP builds its mesh on the CPU under gloo.
- The `torch.compile` checks are skipped before PyTorch 2.14.
- `_respuesta_racha` turned a NaN into an out-of-range index. The NaN now propagates, so `entrenar()` can skip the step.
- `found_inf` had the wrong shape in `PasoGrafado`. It is fixed.

---

## Breaking changes & migration

**The modules moved into a package, and the folders were renamed.** The archived documents in `history/` use the old
paths, and [`history/README.md`](../history/README.md) has the full mapping.

| Before (v89 and pre-release layout) | 1.0 |
|---|---|
| `import asrn_v89 as asrn` | `import asrn` (stable layer by default) or `import asrn.nucleo as asrn` (exact v89 core) |
| `import asrn_estable as estable` | `import asrn.estable as estable`, or `from asrn import CapaASRNEstable, Protecciones, RecorteDinamico, convertir` |
| `estable.convertir(asrn_v89.crear_modelo(...))` | `asrn.crear_modelo(...)` (already converted) |
| `python asrn_v89.py --datos ...` | `python -m asrn --datos ...` or `asrn-train --datos ...` (stable layer); `python -m asrn.nucleo ...` (core layer) |
| `torchrun --nproc_per_node=N asrn_v89.py --fsdp ...` | `torchrun --nproc_per_node=N -m asrn --fsdp ...` |
| `asrn_v89.py`, `asrn_estable.py` | `asrn/nucleo.py`, `asrn/estable.py` |
| `pruebas/test_asrn_v89.py`, `test_asrn_estable.py`, `verificar_gpu_v89.py` | `tests/test_nucleo.py`, `tests/test_estable.py`, `tests/verificar_gpu.py` |
| `pruebas/versiones_anteriores/` (`asrn_v85.py`, `asrn_v87.py`) | Removed: the 1.0 tests no longer compare with v85/v87 |
| `experimentos/` (benchmark scripts and notebooks), `experimentos/fuentes/`, `resultados/banco_a100/`, `resultados/banco_cpu/` | `benchmarks/`, `benchmarks/builders/`, `results/banco_a100/`, `results/banco_cpu/` |
| `experimentos/experimento_cita_v87.py` | Removed; the experiment is ported to the 1.0 stable layer in `benchmarks/experimento_citas.py` |
| `experimentos/sondas/`, `medir_velocidad_*` | `history/probes/`, `history/experiments/` |
| `resultados/corrida_*`, `bloques_1`, `velocidad`, `graficas*` | `history/results/` |
| `docs/*` (whitepaper, RENDIMIENTO, ARQUITECTURA, ESTABILIDAD_Y_BANCO) | `history/docs/` |
| `archive_v89/`, `entrenar_100m/`, `articulo/` | `history/`, `examples/train_100m/`, `paper/` |
| `ARCHITECTURE*.md`, `ASRN_Technical_Report*.md`, `RELEASE_NOTES*.md` at the root | `docs/ARCHITECTURE*.md`, `docs/TECHNICAL_REPORT*.md`, `docs/RELEASE_NOTES*.md` |

**Default numerics changed slightly.** `import asrn` now gives the stable layer. Its outputs differ from v89 by
rounding only (1.3·10⁻⁷ in the logits). To get v89's exact behaviour, use either of these:
- `import asrn.nucleo as asrn`, or `python -m asrn.nucleo` on the command line (for this form Python prints a
  `RuntimeWarning` from `runpy`, because the package has already imported `asrn.nucleo`; training runs normally).
- `asrn.crear_modelo(..., protecciones=asrn.Protecciones.ninguna())`, or `asrn.convertir(modelo,
  asrn.Protecciones.ninguna())`. This gives bit-identical logits and gradients (CPU test).

**Checkpoints load unchanged.** `guardar()` writes a plain dictionary, `{'config': dict, 'pesos': state_dict}`, so no
class or module path is stored. The core and stable layers share parameter names, so files cross in both directions
(tested: saved by the core, loaded by the package, and vice versa). `cargar()` still accepts files from v83 onwards;
loading files from earlier versions is not covered by the 1.0 tests.

**Other changes.**
- In step-by-step generation, the stable layer keeps the clock in 64 bits (8 bytes per token per layer instead of 4).
- The options removed in the October 2026 cleanup of the v89 cycle (`partir_valores`, the per-channel convolution
  without memory, the gated dense layer) are not in 1.0.
- `largo_cada=2` (one ASRN layer every two blocks) has been the default since that cycle. `largo_cada=1` gives the
  previous shape, and saved models load with their own shape.

---

## Known issues & limitations

**Generation is O(t) per token and the slowest of the four models.**
- The step-by-step path compares the new token with *all* earlier keys (`_repeticion_paso`) and scores the whole
  memory before keeping the 32 most recent per bucket (`_atender`).
- On CPU (d = 128 model), generation goes from 3.8 to 14.6 ms per token as the context grows from 512 to 32,768 tokens.
- On the A100 (~50 M model, batch 1), it is flat at 40.1–41.0 ms per token from 1k to 64k context, probably
  launch-bound (not profiled). That is 2.8× Transformer++ (14.1–14.6 ms), 1.6× Mamba-2 (25.4 ms) and 1.2× RWKV-7
  (34.7–35.7 ms).
- Memory grows with context: peak 3.82 GB at 65,536 tokens against 1.26 GB for Mamba-2. Both figures include the prefix
  pass.
- O(1)-time generation, with per-bucket ring buffers and n-gram hash maps, is on the
  [roadmap](#roadmap--future-work-v11).

**Short inputs are launch-bound.**
- A single layer has a ~12 ms floor up to 16k tokens.
- In the whole model at 1,024 tokens, Transformer++ is 5% faster.
- CUDA Graphs (`PasoGrafado`) cut one layer at 1,024 tokens from 11.4 to 1.6 ms. `PasoGrafado` is not part of
  `entrenar()`. Its limits: one GPU, bf16 or fp32, no checkpointing, no FSDP or `torch.compile`, no accumulation, and a
  fixed batch shape.

**No `torch.compile` before PyTorch 2.14.** Inductor fails on this model with earlier versions: invalid C++ on CPU, and
a Triton internal error on an A100 with 2.11. `entrenar()` warns, and with `compilar='partes'` it continues
uncompiled. Every A100 number in `results/banco_a100/` is uncompiled. The compiled throughputs from the v89 cycle
are for the core layer; compiling the stable layer has not been measured yet: `benchmarks/asrn_colab.ipynb` (PyTorch
2.14) measures it in its training-speed section.

**Copy learning starts on a plateau.** A model first sits at the copy loss of ln 63 ≈ 4.14 and leaves it at a step
that depends on the seed, the learning rate and even the order of floating-point sums. In the ablation, 3 of 24 light
runs did not leave it within 2,000 steps, and copy accuracy at 16× the training length ranges from 43% to 97% across
seeds. The same sensitivity made the core copy test fail on the Colab machine (see Problems resolved).

**Kernel tests on CPU with Triton 3.6 need NumPy < 2.4.** On CPU the tests run the Triton kernels in Triton's
interpreter. The interpreter of Triton 3.6 (the one paired with PyTorch 2.11) converts one-element arrays to Python
integers, which NumPy 2.4 turned into an error, so three kernel tests fail there with NumPy ≥ 2.4. Triton 3.8 (PyTorch
2.14) and GPU runs are not affected.

**Methodological notes on the benchmark.** These describe what was measured:
- **Transformer++ generation.** Its prefix time and memory include a harness artifact: the wrapper computed logits for
  all 65,536 prefix positions (4.3 GB in bf16), against only the last position for the other models. Its per-token
  time (14.1–14.6 ms) is unaffected.
- **`mezcla_lse` on MQAR.** The experimental variant diverged (NaN from step 400) because of an implementation error in
  that variant, since fixed. It is not part of 1.0, and its MQAR row carries no evidence about log-sum-exp mixing.
- **Learning rates.** Each model's rate is the better of a two-rate grid (10⁻³ and 3·10⁻³). On WikiText-103,
  Transformer++ chose the lower edge of the grid (10⁻³) and the other three models the upper edge (3·10⁻³).

**The RWKV-7 text result is unresolved.** Here RWKV-7 (official `RWKV7Model`) reached a WikiText-103 perplexity of 72.4
against 67.8 for ASRN. ASRN was ahead in every seed, but the difference is not significant (p = 0.15 with 1,024
tokens). RWKV-7 varies a lot across seeds and its chosen learning rate is at the edge of the grid. In the fifth v89 run,
with another protocol (30 M tokens) and a reimplemented RWKV-7, RWKV-7 was best at 47.87 against 57.02. Neither result
shows which reflects RWKV-7 better, so **ASRN cannot be claimed to beat RWKV-7 on text in general**.

**Scope of the benchmark.** These conditions limit every quality claim:
- **Small scale.** Models have 2.5–46 M parameters. WikiText-103 training used 20 M positions, about 0.44 per
  parameter, far from convergence. The curves were still falling, and the ASRN–Mamba-2 loss gap shrank during training.
- **Small search.** Only two learning rates (10⁻³ and 3·10⁻³) and 3 seeds; there is no separate test set for choosing
  the rate. With 10⁻³, Mamba-2 is ahead of ASRN on WikiText (86.0 against 88.6, one seed).
- **One text corpus,** and it rewards copying. Perplexities are per token on the validation set, so they are not
  comparable with published per-word numbers.
- **Every model ties its output layer to the token embeddings,** including RWKV-7, whose official recipe does not.
- **ASRN has exact token-id matching built in** (suffix, seen-n-grams, word tables). That inductive bias is aligned with
  copy and MQAR, and this MQAR is at the ceiling for ASRN.
- **Some rivals did not learn some tasks within this budget.** Mamba-2 did not learn copy, RWKV-7 had not finished
  learning it, and Transformer++ did not learn MQAR. These are budget or protocol effects, not evidence against those
  architectures.
- **Learning speed in-length favours Transformer++.** It learns copy in ≤ 200 steps against 1,000–1,200 for ASRN at the
  same rate. ASRN runs take 1.2–1.8× as long. Nothing was compared at equal compute.

**What the evidence says about each component.** The layer separates two design responsibilities. *Retrieval*
decides where to copy: the bucketed sparse attention (learned hash tables, candidate windows, and scores with the exact
suffix, the confirmation and the time term) performs exact retrieval. *Regulation* decides whether to copy and when to
stop: the gate and its signals, the proper-time clock and the Hawkes and streak signals regulate copying in open-ended
generation. The ablation ran on the A100 with 3 seeds.
- **Retrieval core: validated on copy and MQAR.** Without the ASRN layer (`solo_local`) both tasks stay at chance in 3
  of 3 seeds (by construction: the local blocks see only the last 13 tokens). With it, ASRN reaches 99.9% ± 0.2 on copy
  at 4× the training length and 98.5% ± 1.8 on MQAR with 4× the pairs.
- **Regulation mechanisms: non-intrusive on copy and MQAR.** In these tasks 100% of the evaluated positions require
  copying, so the retrieval core is sufficient on its own. The presence of the regulation mechanisms does not degrade
  exact retrieval, and removing them one at a time does not lower it beyond seed variation in the runs that learned:
  among the copy runs that left the plateau, the lowest at 4× is 99.42% for the regulation variants (`sin_hawkes_racha`,
  seed 2) and 99.06% across all ablation variants (`sin_sufijo`, seed 1, a retrieval variant). One of three seeds
  without the gate and one without the clock did not leave the plateau within 2,000 steps, a difference that three seeds
  cannot separate from chance. The MQAR means with 4× the pairs are 98.51% for the base, 98.88% without the gate
  (`sin_puerta`), 98.49% with the gate but without its signals (`puerta_sin_senales`), 99.25% without the clock
  (`sin_reloj`) and 97.81% without Hawkes and the streak (`sin_hawkes_racha`).
- **Regulation mechanisms: validated in controlled open-ended generation.** In the controlled synthetic
  bounded-quotation experiment (`benchmarks/experimento_citas.py`: random tokens with occasional quotations of 6–12
  tokens; d = 64, 2 layers, 6,000 steps, seeds 0–2; [results](../results/citas/RESUMEN.md)), the full 1.0 layer is
  compared with the same layer without the Hawkes and streak signals (`sin_hawkes_racha`), with a gate that sees only
  the hidden state (`puerta_sin_senales`), with no gate (`sin_puerta`) and without the clock (`sin_reloj`). From the
  language-modelling loss alone, without explicit supervision, the full layer's gate learns a "cliff": a push to copy
  when a quotation starts (+0.6 to +0.8 at a streak of one token) and a hard brake once the streak outgrows the data's
  quotations (−7.7 to −9.2 from 12 tokens on). This brakes *state aliasing* (without the streak, a 5-token and a
  50-token quotation are the same state). With default sampling (T = 0.8, top-k 40), the longest written streak is 10
  tokens (real text: 10) against 21, 27 and 23 for the first three variants, and streaks longer than 9 tokens are 0.3%
  of all streaks (real text: 0.9%) against 7.2%, 9.3% and 11.8%. Removing only the Hawkes and streak signals leaves the
  validation loss practically unchanged (3.703–3.706 against 3.707–3.708); the variants without the gate's signals or
  without a gate lose 0.03–0.05. Known limits: without the clock the layer writes like the full one (longest streak 10,
  0.2% of streaks above 9, same loss), so the clock's own role, which concerns topic shifts that this task does not
  have, is untested; how often a quotation starts is not calibrated (quoted fraction 20.9% at T = 0.8 and 9.3% at T = 1,
  against 15.6% in the real text); and it is one synthetic task at d = 64.
- **Retrieval refinements: not separable on these saturated tasks.** The exact suffix (`sin_sufijo`, MQAR 99.26%), the
  confirmation (`sin_confirmacion`, 99.57%) and the number of tables refine retrieval; their individual contribution
  cannot be separated on copy and MQAR. `dos_tablas` (1 + 1 tables) learned copy in 1 of 3 seeds, which is
  suggestive, not conclusive.
- **Candidate, not adopted: `mezcla_lse`.** Mixing tables by log-sum-exp leaves the copy plateau 600–800 steps earlier,
  but does not generalize better at 16× (74.7% against 67.6%, p = 0.70) and is about 3× slower (PyTorch only).
- **Group B: off by default.** It showed no measurable cost or effect in the ablation.
- **Next.** The large-scale ablation of the regulation mechanisms on natural corpora with distractors and topic shifts
  is planned for v1.1 (see the [roadmap](#roadmap--future-work-v11)).

**Untested combinations and other limits.**
- FSDP, `compilar_partes`, `PasoGrafado` and the GPU checks are tested with the core layer only, not with the stable
  layer. `RecorteDinamico` is untested with FSDP.
- FSDP2 is covered by a two-process test on CPU (gloo) and a one-process NCCL check on the A100; it has not yet been
  run across several GPUs.
- Sharded saving gathers full weights and AdamW state on process 0 (~12 bytes per parameter).
- Sharded `evaluar()` repeats the same computation on every process.
- Behaviour beyond ~51 M parameters has not been measured yet; the 103.5 M kit (`examples/train_100m/`) is ready, and
  its first run is on the roadmap.
- The layer uses ~40 KB per token per layer on the A100 (twice attention).

---

## Roadmap / Future work (v1.1+)

ASRN 1.0 trains a ~50 M-parameter model at a flat 170–173k tokens/s from 1,024 to 32,768 tokens per sequence on a
single A100. To scale beyond 100 M parameters, the release includes
[`examples/train_100m/`](../examples/train_100m/README.md), a ready-to-run Colab kit for a 103.5 M-parameter model on
FineWeb, and FSDP2 sharding (`repartir_fsdp`), covered by a two-process FSDP test on CPU in `tests/test_nucleo.py` and a
one-process NCCL check on the A100. The next versions build on this:

- **A Triton kernel for log-normalizer table mixing (`mezcla_lse`)**, to see whether its earlier exit from the copy
  plateau holds at the cost of the base layer.
- **O(1)-time generation**, with per-bucket ring buffers and n-gram hash maps.
- **The first 100 M-parameter run** on FineWeb with `examples/train_100m/`.
- **A large-scale ablation of the regulation mechanisms** (the gate and its signals, the clock, Hawkes and the streak)
  on corpora with distractors and topic shifts.
- **Wider learning-rate grids** (including Transformer++ at 3·10⁻⁴ and 6·10⁻⁴), and re-runs of `mezcla_lse` on MQAR
  and of the Transformer++ prefix memory with the corrected wrapper.
- **Compiled runs** (PyTorch ≥ 2.14) and Mamba-2 with `causal-conv1d`.
- **Kernel proposals** from the technical report (estimated from the code, not measured): a persistent sliding window
  (−34% kernel bytes), sharing the n-gram sort across layers, a 14-bit radix sort, a grid-parallel scan, packed
  per-position records and autotuning.

---

## Verification

| Where | What | Result |
|---|---|---|
| CPU (4 cores, Python 3.13, PyTorch 2.14.1, Triton 3.8 in interpreter mode), from a clean export of the release commit, 15 October 2026 | `python pruebas/test_nucleo.py`; `python pruebas/test_estable.py` (now in `tests/`; 62-test and 17-test suites at that time) | **62 / 62** pass (~4.5 min) and **17 / 17** pass (~50 s) |
| CPU (4 cores, Python 3.13, PyTorch 2.14.1, Triton 3.8, NumPy 2.5.3), 16 October 2026, after the copy-test fix and the English aliases | `python pruebas/test_nucleo.py`; `python pruebas/test_estable.py` (now in `tests/`; 62-test core suite at that time) | **62 / 62** pass (~3 min) and **18 / 18** pass (~40 s) |
| Same CPU, PyTorch 2.11.0 (the version of the Colab runs), Triton 3.6, NumPy 2.3.5, 16 October 2026 | Same two suites (62-test core suite at that time) | 60 pass and 2 skipped (`torch.compile`, needs 2.14); **18 / 18** pass. With NumPy ≥ 2.4, Triton 3.6's interpreter fails in the three kernel-versus-PyTorch tests (`TypeError: only 0-dimensional arrays can be converted to Python scalars`), a Triton issue that Triton 3.8 does not have |
| Same CPU, PyTorch 2.11.0 and 2.14.1, 12 threads (`torch.set_num_threads(12)`), 16 October 2026 | `test_entrenar_aprende_a_copiar_y_reanuda` | Passes on both. The previous version of the test (lr 3e-3) fails on 2.11 with copy loss 4.199, the value seen on Colab |
| Same CPU, one thread (`OMP_NUM_THREADS=1`), after the reorganization of 1.0 (folder names in English, v85/v87 comparisons removed), 16 October 2026 | `python tests/test_nucleo.py`; `python tests/test_estable.py` | PyTorch 2.14.1 (Triton 3.8, NumPy 2.5.3): **55 / 55** and **18 / 18** pass. PyTorch 2.11.0 (Triton 3.6, NumPy 2.3.5): 53 pass and 2 skipped (`torch.compile`, needs 2.14), **18 / 18** pass |
| Fresh virtual environment (Python 3.13, PyTorch 2.14.1), 15 October 2026 | `pip install .` (no build isolation, no dependency resolution) | Installs `asrn 1.0.0` and the `asrn-train` entry point |
| CPU, PyTorch 2.14.1 | Exact cost (FLOPs, saved bytes), latency, generation, small-scale copy; probes for the clock, leak, shift and gradients | `results/banco_cpu/`, `history/probes/` |
| NVIDIA A100-SXM4-80GB (Colab; PyTorch 2.11.0+cu130, CUDA 13.0, Python 3.13; `mamba_ssm` 2.3.2.post1, `flash-linear-attention` 0.5.2; nothing compiled), runs of 9 October 2026 (from a ZIP, without a code fingerprint) and 11 October 2026 (code hash `176cfe250773`) | GPU stability, single layer, ~50 M model, generation, copy, MQAR, WikiText-103, ablation | `results/banco_a100/` |
| Same A100, pre-1.0 file names | `test_asrn_v89.py` (now `tests/test_nucleo.py`; 62 tests at that time) | 59 pass, 2 skipped (`torch.compile`, needs 2.14), 1 fails (`test_entrenar_aprende_a_copiar_y_reanuda`; cause found and fixed since, see Problems resolved) |
| Same A100, pre-1.0 file names | `test_asrn_estable.py` (now `tests/test_estable.py`; 14 tests at that time) | 13 pass, 1 failed because of a bug in the test (device), since fixed |
| Same A100 | The 7 GPU checks of `verificar_gpu_v89.py` (now `tests/verificar_gpu.py`) | 6 pass, `torch.compile` skipped: bf16 training of a 30 M model (loss 9.806 → 0.203); checkpointing levels 2,009 / 1,708 / 1,099 MB; FSDP with NCCL in one process identical to unsharded; GPU = CPU (max difference 6.1·10⁻⁷, gradient 4.4·10⁻⁷ relative); causality (1.8·10⁻⁷); step-by-step generation = full text (2.3·10⁻⁷) |

**Not yet run on a GPU machine:** the renamed test files, including the three new package tests (package API, package
command line and English aliases) and the copy test at its new learning rate.

The test suites run from the repository checkout: they import `asrn` from the root, and the core suite also uses
`benchmarks/rivales_lineales.py`. To reproduce the A100 benchmark, run `benchmarks/asrn_colab.ipynb` in Colab (PyTorch 2.14; it also runs every test and the
bounded-quotation experiment). It saves to Drive and resumes where it left off.
