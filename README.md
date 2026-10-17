# ASRN — Adaptive Sparse Recurrence Network

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KIROKOWA/ASRN-1/blob/main/benchmarks/asrn_colab.ipynb)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Version 1.0.0](https://img.shields.io/badge/version-1.0.0-informational.svg)](docs/RELEASE_NOTES.md)
[![Tests: 73 passed](https://img.shields.io/badge/tests-73%20passed-brightgreen.svg)](#running-the-tests)
[![DOI: pending (Zenodo)](https://img.shields.io/badge/DOI-pending%20(Zenodo)-lightgrey.svg)](#citation)

**Exact long-range copying for language models, with bounded work per token: learned hash tables find where the
current context appeared before, and a gated layer copies what came next.**

[Versión en español](README.es.md) · [Architecture](docs/ARCHITECTURE.md) ·
[Technical report](docs/TECHNICAL_REPORT.md) · [Release notes](docs/RELEASE_NOTES.md) · [Results](results/README.md) ·
Version 1.0.0 · Apache License 2.0

---

**ASRN** is a sequence-mixing layer for language models, shipped as a PyTorch package that builds, trains, saves and
runs complete models. It is specialized in one job: finding where the current context occurred earlier in the text and
copying the token that followed. Attention compares every token with every earlier token, so its work per token grows
with the context; fixed-state models such as Mamba-2 and RWKV-7 have constant cost per token but compress the past into
a state of fixed size, which limits exact recall and copying. ASRN keeps exact access to earlier occurrences without
the growing comparison. Learned sign hashes (8 tables of 14 bits) put every position in a bucket, and each position
scores only its 32 most recent bucket mates per table. The score combines hash similarity, a learned confirmation term,
exact suffix matches of up to 4 tokens, and a learned, data-dependent *proper-time clock*. The layer copies the
embedding of the token that followed each match. A gate decides how much to copy. It reads Hawkes intensities over
repeated n-grams (1 to 4 tokens) and a repetition streak, the streak through a learned non-monotone response. All
recurrences run as a parallel associative scan, with fused Triton kernels on GPU. Activation memory is O(N), and in
training each token scores at most 8 × 32 candidates per layer whatever the sequence length (the bucket and n-gram sorts
are radix sorts on GPU); step-by-step generation is O(t) per token in 1.0, and O(1)-time generation is on the
[roadmap](#roadmap--future-work-v11).

The full model stacks causal local blocks (a short convolution and an MLP) and places one ASRN layer after every
second block. It has no positional table. The [architecture document](docs/ARCHITECTURE.md) has the diagrams, and the
[technical report](docs/TECHNICAL_REPORT.md) has every formula.

> Code identifiers and docstrings are in Spanish, the author's language. The package also exports English aliases for
> its main names (`asrn.ASRNLayer`, `asrn.create_model`, `asrn.train`, ...; see [Quick start](#quick-start)). A short
> glossary: *pieza* = token, *casillero* = bucket, *reloj* = clock, *racha* = repetition streak, *puerta* = gate,
> *entrenar* = train, *escribir* = generate, *guardar*/*cargar* = save/load, *largo* = sequence length, *lote* = batch.

### Where to start

1. **Install** the package: [Installation](#installation) (`pip install .`).
2. **Try it** on CPU in seconds: [Quick start](#quick-start) builds a layer and a full model, and the
   [command line](#command-line) trains one.
3. **Check it**: [Running the tests](#running-the-tests) (73 tests on CPU, 7 checks on GPU).
4. **Reproduce the benchmark** on CPU or in Colab on an A100: [Reproducing the benchmark](#reproducing-the-benchmark).
   The shipped results are in [`results/`](results/README.md).
5. **Read how it works**: the [architecture](docs/ARCHITECTURE.md) (diagrams), the
   [technical report](docs/TECHNICAL_REPORT.md) (every formula, every figure with its caveats) and the
   [release notes](docs/RELEASE_NOTES.md).
6. **Find your way around**: the [repository layout](#repository-layout) says what each folder holds.

### What 1.0 contains

- **An installable package** (`pip install .`). `import asrn` builds models whose ASRN layers are the
  *stable layer* (`CapaASRNEstable`), with numerical protection group A switched on. It has the same parameters as
  the v89 core layer and computes the same function up to rounding (1.3·10⁻⁷ in the logits). Checkpoints load in
  either layer, and `asrn.cargar` reads models saved by v83 through v89.
- **A training command line**: `python -m asrn` (also installed as `asrn-train`), with FSDP for several processes.
- **A benchmark on an NVIDIA A100** against the official Mamba-2 (`mamba_ssm`) and RWKV-7
  (`flash-linear-attention`) and against our Transformer++. The benchmark records what favours ASRN and what does not.
- **The development history** of v85–v89 in [`history/`](history/README.md). It is not part of the release.

See the [release notes](docs/RELEASE_NOTES.md) for the full list of changes.

---

## Key results (A100 benchmark)

The models were trained and timed on one NVIDIA A100-SXM4-80GB in Colab on October 9 and 11, 2026, in bf16. For the
quality rows, each model used the better of two learning rates (10⁻³, 3·10⁻³), and the figures are the mean ± standard
deviation of 3 seeds. ASRN is the 1.0 stable layer (group A). Every number in the table is in
[`results/banco_a100/`](results/banco_a100/RESUMEN.md). The p-value in footnote ³ is computed from its per-seed
values in [the stability and benchmark report](history/docs/ESTABILIDAD_Y_BANCO.md) §5.6, and the earlier
development run it cites is in [`history/results/`](history/results/README.md).

| Measurement | ASRN 1.0 | Transformer++ | Mamba-2 | RWKV-7 |
|---|---|---|---|---|
| One layer, forward + backward, 1,024 tokens (ms) | 12.2 | 3.2 | 7.7 | 11.2 |
| One layer, forward + backward, 262,144 tokens (ms) | **66.2** | 1,488.9 | 180.9 | 519.7 |
| One layer, peak memory at 262,144 tokens (GB) | 10.9 | 5.5 | 8.5 | 21.1 |
| ~50M model, training throughput at 1,024 tokens/sequence (tokens/s) | 173,346 | 182,654 | 116,745 | 49,431 |
| ~50M model, training throughput at 32,768 tokens/sequence (tokens/s) | **170,460** | 78,378 | 113,211 | 45,143 |
| ~50M model, generation with a 65,536-token context (ms/token) | 41.0 | **14.3** ⁴ | 25.4 | 35.5 |
| Copy, accuracy at 4× the training length (%) | **99.9 ± 0.2** | 0.2 ± 0.0 | 0.2 ± 0.0 ¹ | 0.3 ± 0.0 ¹ |
| MQAR, accuracy with 4× the training pairs (%) | **98.5 ± 1.8** | 0.2 ± 0.2 ² | 54.4 ± 5.9 | 30.0 ± 0.3 |
| WikiText-103 perplexity, 1,024-token context (~45M params) | 67.78 ± 0.88 | 93.70 ± 1.19 ⁵ | 74.17 ± 1.03 | 72.35 ± 4.03 ³ |
| WikiText-103 perplexity, 4,096-token context | 63.00 ± 0.86 | 125.56 ± 3.83 | 72.98 ± 1.03 | 70.24 ± 4.05 |

¹ Mamba-2 did not learn the copy task even at the training length (0.2%), and RWKV-7 had not finished learning it
within the budget (30.5% ± 25.7 at the training length), so neither row tests length extrapolation.
² Transformer++ did not learn MQAR with either learning rate in this budget. That reflects the budget or learning rate
of this protocol, not a limit of attention.
³ ASRN is ahead of RWKV-7 in each seed, but the difference is not significant (paired p = 0.15, n = 3). In an earlier
development run with another protocol and a reimplemented RWKV-7, RWKV-7 was the best on text (47.87 vs 57.02 for
ASRN).
⁴ Per-token time at batch 1, measured after the prefix. For Transformer++, the harness also computed logits for all
65,536 prefix positions (4.3 GB in bf16), which inflates its prefix time and memory (not shown here) but leaves its
per-token time unaffected.
⁵ On WikiText, Transformer++ chose the lower edge of the two-rate grid (10⁻³; with 3·10⁻³, seed 0 reached 144.9) and
the other three models the upper edge (3·10⁻³).

**Caveats that change the reading.** Nothing was compiled: the benchmark ran on PyTorch 2.11, and `torch.compile` of this
model needs 2.14. Transformer++ is our own Llama-recipe implementation, with FlashAttention-2 through SDPA and with
RMSNorm, RoPE and SwiGLU unfused. Mamba-2 ran without `causal-conv1d`, so its speed is pessimistic and the
ASRN-vs-Mamba-2 speedups are upper bounds. The single-layer rows compare different units: Mamba-2's whole block has
2.6× the parameters of the ASRN layer. At 262,144 tokens the layer ratio is 2.7×, but the ratio between whole ~50M
models is 1.5×. Quality was measured at small scale: 2.5–46M parameters, and WikiText-103 training saw 20M
positions (≈0.44 per parameter), far from convergence. The protocol used two learning rates, three seeds and one text
corpus that rewards copying. ASRN also has exact token-id matching built in, an inductive bias aligned with copy and
MQAR. The [technical report](docs/TECHNICAL_REPORT.md) analyses every figure, with its caveats.

<p align="center">
  <img src="results/banco_a100/capa_tiempo.png" width="49%" alt="Time of one layer (forward and backward) against sequence length, 1,024 to 262,144 tokens: ASRN stays near 12 ms up to 16k tokens and reaches 66 ms at 262k; Transformer++ reaches 1,489 ms, Mamba-2 181 ms and RWKV-7 520 ms">
  <img src="results/banco_a100/modelo_velocidad.png" width="49%" alt="Training throughput of ~50M models against sequence length: ASRN flat at 170-173k tokens/s; Transformer++ falls from 183k to 78k; Mamba-2 about 115k; RWKV-7 45-49k">
</p>
<p align="center">
  <img src="results/banco_a100/calidad_copia.png" width="49%" alt="Copy accuracy against evaluation length, trained at 1,024 tokens: ASRN 100% and 99.9% at 4x, 67.6% at 16x with a wide range across seeds; Transformer++ falls to chance beyond its training length; Mamba-2 at chance; RWKV-7 30% at the training length">
  <img src="results/banco_a100/calidad_wikitext.png" width="49%" alt="WikiText-103 perplexity at 1,024 and 4,096 tokens of context: ASRN 67.8 and 63.0, RWKV-7 72.4 and 70.2, Mamba-2 74.2 and 73.0, Transformer++ 93.7 and 125.6">
</p>

*Chart labels are in Spanish: largo = sequence length, piezas por segundo = tokens per second, exactitud = accuracy,
perplejidad = perplexity, semillas = seeds. The same folder also has charts for MQAR, layer memory, generation and the
ablation.*

### Where ASRN leads and where it does not

**Leads, in this benchmark:**

- **Training throughput is nearly flat with sequence length** (−1.7% from 1,024 to 32,768 tokens). A ~50M model
  trains at 170–173k tokens/s from 1,024 to 32,768 tokens per sequence. ASRN overtakes Transformer++ between 1k and 4k
  tokens (~2.3k interpolated) and is 2.17× faster at 32k. It is 1.5× faster than the unfused Mamba-2 at every length
  and 3.5–3.8× faster than RWKV-7.
- **Single layers on very long inputs.** From ~19k tokens the ASRN layer is the fastest layer measured. At 262,144
  tokens it is 22.5× faster than attention, 2.7× faster than a Mamba-2 block and 7.8× faster than RWKV-7. In exchange
  it uses 2.0× the memory of attention and 1.3× that of Mamba-2, and about half that of RWKV-7.
- **Exact retrieval beyond the training length.** ASRN copies at 4× the training length (≥ 99.67% in every seed),
  where Transformer++ falls to chance. With 2× and 4× the MQAR pairs it scores 99.6% and 98.5%, against 83.4% and
  54.4% for Mamba-2 and 59.2% and 30.0% for RWKV-7. These are the tasks that match ASRN's built-in exact matching.
- **WikiText-103 perplexity at this small budget**, with all the caveats above.

**Does not lead:**

- **Short inputs at batch 1.** Up to 16k tokens one ASRN layer takes about 12 ms regardless of length, against
  3.2–9.9 ms for attention and 7.7–11.1 ms for Mamba-2. The floor is probably the cost of launching many small kernels
  without compilation (it was not profiled in this run). In development, CUDA Graphs brought one layer at 1,024 tokens
  from 11.4 to 1.6 ms. In the ~50M model at 1,024 tokens, Transformer++ is 5% faster.
- **Memory per layer.** One ASRN layer needs about 40 KB of peak training memory per token, against 20 KB for
  attention and 31 KB for a Mamba-2 block (RWKV-7: 79 KB).
- **Generation.** It is the slowest of the four at batch 1 (41 ms/token). The GPU time is flat with context, probably
  because kernel launches dominate (not profiled). The algorithm is O(t) per new token: on CPU, with a small model, it
  takes 3.8 ms/token at 512 tokens of context and 14.6 ms/token at 32,768.
- **Learning speed within the training length.** Transformer++ learns the copy task in ≤ 200 steps, and ASRN in
  1,000–1,200 steps at the same learning rate. No comparison was made at equal compute.

### What the ablation shows

The ASRN layer separates two design responsibilities. **Retrieval** decides *where to copy from*: the bucketed sparse
attention (learned hash tables, candidate windows, and scores with exact suffix, confirmation and the time term)
performs exact retrieval. **Regulation** decides *whether to copy and when to stop*: the gate, the proper-time clock and
the Hawkes and streak signals regulate copying in open-ended generation. On the A100, each component was removed in turn
on copy and MQAR, with 3 seeds.

1. **The retrieval core solves copy and MQAR.** Without the ASRN layer (`solo_local`) both tasks stay at chance in 3 of
   3 seeds. This holds by construction, since the local blocks see only the last 13 tokens.
2. **The regulation mechanisms are non-intrusive on pure-copy tasks.** In copy and MQAR, 100% of the evaluated
   positions require copying, so the retrieval core is sufficient on its own. The presence of the regulation mechanisms
   does not degrade exact retrieval (99.9% on copy at 4× the training length, 98.5% on MQAR with 4× the pairs), and
   removing them does not change it either. Across the ablation, every copy run that left the initial plateau scores
   ≥ 99.06% at 4×, and the MQAR means with 4× the pairs are 98.51 (base), 98.88 (`sin_puerta`), 98.49
   (`puerta_sin_senales`), 99.25 (`sin_reloj`), 97.81 (`sin_hawkes_racha`), 99.26 (`sin_sufijo`) and 99.57
   (`sin_confirmacion`). Copy learning is bimodal: 3 of the 24 runs of the base and the light variants did not leave
   the plateau within 2,000 steps (one each without the gate, the clock or the suffix), and with 3 seeds a single
   failure does not distinguish a variant from the base.
3. **Their active role is validated in controlled open-ended generation.** In a controlled synthetic experiment with
   bounded quotations ([`benchmarks/experimento_citas.py`](benchmarks/experimento_citas.py): random tokens with
   occasional quotations of 6–12 tokens; 2 layers, d = 64, 6,000 steps, 3 seeds; [results](results/citas/RESUMEN.md)),
   the full 1.0 layer was compared with the same layer without the Hawkes and streak signals, with a gate that sees only
   the hidden state, with no gate, and without the proper-time clock. From the language-modelling loss alone, without
   explicit supervision, the full layer's gate learned to push copying when a quotation starts (+0.6 to +0.8 at a streak
   of one token) and to close hard once a streak outgrows the quotations in the data (−7.7 to −9.2 from 12 tokens on).
   This brakes *state aliasing*: without the streak, a 5-token and a 50-token quotation are the same state. With default
   sampling (T = 0.8, top-k 40), the longest written repetition streak is 10 tokens with the full layer (real text: 10),
   against 21 without the Hawkes and streak signals, 27 with a signal-blind gate and 23 with no gate; streaks longer
   than 9 tokens are 0.3% of all streaks (real text: 0.9%), against 7.2%, 9.3% and 11.8%. Removing only the Hawkes and
   streak signals leaves the validation loss practically unchanged (3.703–3.706 against 3.707–3.708), so the effect
   shows in what the model writes, not in its loss. Without the clock the layer writes like the full one (longest streak
   10, 0.2% of streaks above 9, same loss): this task has no topic shifts, which is what the clock is for, so its role
   is still to be tested. A known limit: how often quotations start is not calibrated (quoted fraction 20.9% at T = 0.8
   and 9.3% at T = 1, against 15.6% in the real text).
4. **Retrieval refinements.** The exact suffix, the confirmation and the number of tables refine retrieval; their
   individual contribution is not separable on these saturated tasks. With only two tables, copy was learned in 1 of 3
   seeds, which is suggestive. Mixing the tables by log-sum-exp (`mezcla_lse`) left the copy plateau 600–800 steps
   earlier but did not generalize better and is about 3× slower per run (PyTorch only); it is a candidate, not adopted
   in 1.0. Protection group B, off by default, showed no measurable cost or effect.

The large-scale ablation of the regulation mechanisms on natural corpora with distractors and topic shifts is planned
for v1.1 (see the [roadmap](#roadmap--future-work-v11)). Section 7 of the [technical report](docs/TECHNICAL_REPORT.md)
audits each component.

*Method note.* On MQAR, the experimental `mezcla_lse` variant diverged (NaN from step 400) because of an implementation
error in that variant, since fixed; it is not part of 1.0 and is excluded from the MQAR figures above.

### Numerical stability (new in 1.0)

A review of the v89 core layer reproduced the following failures. The stable layer closes each one.

| Failure of the core layer | Measured (A100 unless noted) | Stable layer |
|---|---|---|
| The causal mask is a score of −10⁹, not −∞. With an extreme time kernel, the softmax moves its mass to invalid keys, including future tokens | The future changes the past by 0.016 with γ = 10⁹ (Triton kernel) | 0 exactly (`mascara_exacta`) |
| The 32-bit clock B_t = Σβ, computed with CUDA `cumsum` | The error of B_t − B_{t−1} is 2.2% at 2²⁰ tokens, 8.6% at 2²² and 50% at 2²⁴. The clock stops advancing on 1.1% of steps at ~4M tokens and on 16% at ~16M | 64-bit clock, split into two 32-bit halves in the kernel (`reloj_64`) |
| The score cancels large clock values | With the clock offset by 10⁶, 1.6·10⁷ and 10⁹, the output drifts by 9.4·10⁻⁵, 2.8·10⁻³ and 8.8·10⁻² | 5.5·10⁻⁸, the same at every offset (TF32 off) |
| TF32 in the clock projection | B_t moves 2.0 units over 65,536 tokens | 1.2·10⁻¹⁰ (`_ProyeccionIEEE`) |
| β has no upper bound | B overflows and the layer outputs NaN (reproduced in a CPU test) | β ≤ 10⁴ (`beta_max`) |

Group A also includes two preventive bounds, `log_alfa_min` and `mejor_max`. The failures they guard against were
deduced from the code and were not measured. On the A100, group A as a whole costs +3% time at 262,144 tokens and
+4–5% memory at every length (measured before `_ProyeccionIEEE` was added). The protection is advisable from ~1M tokens
per sequence and necessary from ~16M. Group B (`tope_puerta`, `kappa_min`) changes the function, so it is off by
default and intended for training from scratch on long inputs. `RecorteDinamico` clips the gradient per parameter group
(clock, gate, rest) with an adaptive threshold.

---

## Installation

```bash
git clone https://github.com/KIROKOWA/ASRN-1.git
cd ASRN-1
pip install .                  # Python >= 3.11, PyTorch >= 2.9, NumPy
pip install ".[bench]"         # optional, for the benchmark: flash-linear-attention, datasets, tiktoken, einops, matplotlib
```

`requirements.txt` lists the same runtime dependencies (`torch>=2.9`, `numpy`) for running from the clone without
installing. `mamba-ssm` is not part of the `bench` extra and is installed separately (the A100 notebook installs it).

- **GPU and Triton.** On CUDA, the bucket attention and the associative scan run as Triton kernels when Triton is
  importable. Triton is optional: without it, or on CPU, every kernel has a PyTorch path that computes the same values
  up to rounding. `ASRN_TRITON=0` disables the kernels, and `TRITON_INTERPRET=1` runs them in the Triton interpreter on
  CPU, which checks the arithmetic but not the speed.
- **Precision.** Keep the weights in float32 and get bf16 speed through autocast (`entrenar(..., precision='bf16')`, or
  `torch.autocast` at inference). The layer mixes 32- and 64-bit arithmetic, so converting a model with
  `.to(torch.bfloat16)` or `.half()` is rejected with an explicit error.
- **Compilation.** `torch.compile` of this model requires PyTorch ≥ 2.14. Compiling by parts (`compilar='partes'`,
  `--compilar` or `asrn.compilar_partes(model)`) compiles the local blocks and the small parts of each ASRN layer and
  keeps the Triton kernels. During development it was the fastest GPU setting for the core model (+26% training
  throughput on an A100). The 1.0 benchmark in `results/banco_a100/` ran uncompiled (PyTorch 2.11); the Colab notebook
  below also measures the stable layer compiled, with PyTorch 2.14.
- **Colab.** [`benchmarks/asrn_colab.ipynb`](benchmarks/asrn_colab.ipynb)
  ([open in Colab](https://colab.research.google.com/github/KIROKOWA/ASRN-1/blob/main/benchmarks/asrn_colab.ipynb))
  runs every test, the full A100 benchmark and the bounded-quotation experiment with PyTorch 2.14, and [`examples/train_100m/`](examples/train_100m/README.md)
  ([open in Colab](https://colab.research.google.com/github/KIROKOWA/ASRN-1/blob/main/examples/train_100m/entrenar_asrn_100m.ipynb))
  is a ready-to-run Colab kit to train a 103.5M-parameter model on FineWeb (its first run is on the
  [roadmap](#roadmap--future-work-v11)).

## Quick start

The package exports English aliases for its main names. They are the same objects (`asrn.train is asrn.entrenar`):
`ASRNLayer` (= `CapaASRNEstable`, the default layer), `ASRNCoreLayer` (= `CapaASRN`, the unprotected core layer),
`ASRNModel`, `ASRNConfig`, `LocalBlock`, `Protections`, `DynamicClip`, `create_model`, `create_from_config`, `convert`,
`train`, `evaluate`, `generate`, `save` and `load`. Keyword arguments and methods keep their Spanish names (`V`, `d`,
`n_capas`, `semilla`, `largo`, `lote`, `pasos`, ...).

**A standalone layer and a full model** (runs on CPU in seconds):

```python
import torch
import asrn

# One ASRN layer for a model of width d = 64: asrn.ASRNLayer(d, protecciones=None, **layer options).
layer = asrn.ASRNLayer(64)                       # the stable layer, protection group A
E = torch.randn(2, 256, 64)                      # token embeddings  (batch, length, d)
h = torch.randn(2, 256, 64)                      # hidden state      (batch, length, d)
ids = torch.randint(0, 32000, (2, 256))          # token ids         (batch, length), for exact matching
out = layer(E, h, ids)                           # (batch, length, d): h plus what the layer copied

# A complete language model: local blocks, with an ASRN layer after every second block.
model = asrn.create_model(V=32000, d=64, n_capas=4, semilla=0)
logits = model(ids)                              # (batch, length, V)
```

Inside the model, `E` is the token embedding and `h` the output of the preceding local block.

**Size, train, load, evaluate and generate.** `tokens` is a 1-D tensor of token ids from any tokenizer.

```python
import asrn

# ASRNConfig.para_parametros finds a shape for any target size (exact count, no memory used).
cfg = asrn.ASRNConfig.para_parametros('50m', V=32000)
print(cfg.d, cfg.n_capas, cfg.contar_parametros())      # 600 9 48623832
model = asrn.create_from_config(cfg, semilla=0).to('cuda')
# or by hand: model = asrn.create_model(V=32000, d=512, n_capas=12, semilla=0)

# Train: AdamW, warmup + cosine, bf16 autocast on GPU, NaN steps skipped, Ctrl+C saves.
# Writes modelo.pt (weights, optimizer and step, for resuming) and modelo.mejor.pt (best validation, weights only).
history = asrn.train(model, tokens, validacion=tokens_val, largo=1024, lote=16, pasos=20000, lr=1e-3,
                     guardar_en='modelo.pt',
                     recorte=asrn.DynamicClip(model))   # optional; the default is a global clip at 1.0
# Resume later with asrn.train(model, tokens, ..., reanudar='modelo.pt').

# Load, evaluate and generate.
model = asrn.load('modelo.mejor.pt', dispositivo='cuda')
print(asrn.evaluate(model, tokens_val, largo=1024))      # {'perdida': ..., 'perplejidad': ..., 'piezas': ...}
sequences, logits = asrn.generate(model, prompt, n_nuevos=200, temperatura=0.8, top_k=40)
# prompt: (length,) or (batch, length). generate returns (prompt + new tokens, per-step logits) on the CPU;
# pass devolver_logits=False to get (sequences, None). asrn.save(model, 'file.pt') saves config + weights.
```

**Training from scratch on long inputs.** Add protection group B, which bounds the gate logit and sets a floor on the
Hawkes and streak decay rates so that intensities stay in the range seen in training:

```python
protection = asrn.Protections.textos_largos(largo_entrenamiento=4096)
model = asrn.create_model(V=32000, d=512, n_capas=12, semilla=0, protecciones=protection)
```

**The unprotected core.** `asrn.nucleo` is the v89 code with the original `CapaASRN` (`asrn.ASRNCoreLayer`), and
`Protections.ninguna()` reproduces it bit for bit. `asrn.convert` swaps the ASRN layers of a model for stable ones in
place, keeping the weights:

```python
import asrn.nucleo
core = asrn.nucleo.crear_modelo(V=32000, d=512, n_capas=12, semilla=0)   # CapaASRN, no protections
asrn.convert(core)                                                        # now CapaASRNEstable, group A, same weights
```

**Choosing a size.** `ConfigASRN.para_parametros(target, V, **fixed)` takes a number or a string ('3k', '50m', '1.5b',
7e9). It searches width and depth with an exact closed-form parameter count, and keeps any field you fix (for example
`d=512` or `n_capas=12`). Among the shapes within 3% of the target, it picks the one whose width-to-depth ratio is
closest to 64. That is a reasonable shape rule, not a measured optimum. If no shape comes within 50%, it raises an error
that explains why. `asrn.TALLAS` holds example configurations from `'nano-3k'` to `'27b'`. Being able to build and
shard a model of a given size says nothing about how well it learns. With the 1.0 recipe, the largest model trained
for quality has ~45M parameters (WikiText-103; the ~51M models of the speed benchmark were only timed). Earlier
versions, with a different shape, trained one of ~300M. The `'1b'` configurations and larger have never
been trained.

Other entry points: `checkpoint='asrn'` or `'todo'` recomputes layers in the backward pass to save memory.
`crear_desde_config(cfg, dispositivo='meta')`, followed by `repartir_fsdp` and `materializar`, builds a sharded model
that never exists whole in one process. `PasoGrafado` records a whole training step as a CUDA Graph.

## Command line

`python -m asrn` (or `asrn-train` after `pip install .`) trains a model with the stable layer.
`python -m asrn.nucleo` takes the same flags and trains the unprotected core. (For this form Python prints a
`RuntimeWarning` from `runpy`, because the package has already imported `asrn.nucleo`; training runs normally.)

```bash
# one GPU: choose a size with --parametros (needs --V), or take an example with --talla
python -m asrn --datos tokens.bin --V 32000 --parametros 125m --guardar modelo.pt
asrn-train --datos tokens.bin --talla 125m --largo 1024 --lote 16 --pasos 20000 --checkpoint todo --guardar modelo.pt

# several GPUs with FSDP (launch with torchrun; use --ancho rather than --d)
torchrun --nproc_per_node=8 -m asrn --fsdp --parametros 1b --V 32000 --datos tokens.bin --guardar modelo.pt

# resume from the --guardar file (it holds the optimizer state and the step); pass the original --pasos
python -m asrn --datos tokens.bin --reanudar modelo.pt --guardar modelo.pt --pasos 20000
```

| Flag | Meaning |
|---|---|
| `--datos`, `--validacion` | Token ids: `.pt` (1-D tensor), `.bin` / `.u16` (raw uint16), `.i32` / `.u32` (raw int32). Without `--validacion`, the last `--fraccion_val` of the data (default 0.01) is held out |
| `--V`, `--parametros`, `--talla` | Vocabulary size; target parameter count (`3k`, `50m`, `1.5b`); or an example from `TALLAS` |
| `--ancho` / `--d`, `--capas`, `--largo_cada` | Width, number of local blocks, one ASRN layer every *n* blocks (default 2) |
| `--mezcla`, `--memoria_max`, `--dropout` | Local block: `conv` (the release recipe) or `memoria` (experimental); with `memoria`, tokens it remembers (1024); dropout (0) |
| `--largo`, `--lote`, `--acumular`, `--pasos` | Tokens per sequence (512), sequences per batch (16), accumulated batches (1), steps (20000) |
| `--lr`, `--calentamiento`, `--decaimiento` | Learning rate (1e-3), warmup steps (default 2% of the steps, at most 2,000), weight decay (0.1) |
| `--precision` | `auto` (bf16 on GPUs that support it), `fp32`, `bf16`, `fp16` |
| `--checkpoint [asrn\|todo]` | Recompute the ASRN layers, or everything, in the backward pass |
| `--compilar [partes\|todo]` | `torch.compile` by parts (no value; PyTorch ≥ 2.14) or the whole model |
| `--fsdp` | Shard the model across the torchrun processes |
| `--evaluar_cada`, `--guardar`, `--guardar_cada`, `--reanudar`, `--semilla` | Validation interval (500), output file (`modelo.pt`), save interval (1000), resume file, seed (0) |

`python -m asrn --help` lists every flag. The `.mejor.pt` file holds only the weights, so load it with `asrn.cargar()`.

## Running the tests

```bash
python tests/test_nucleo.py          # 55 tests of the core (a few minutes on CPU)
python tests/test_nucleo.py fsdp     # only the tests whose name contains "fsdp"
python tests/test_estable.py         # 18 tests of the stable layer, the package API and the English aliases
python tests/verificar_gpu.py        # 7 GPU checks: bf16, checkpoint memory, FSDP with NCCL, torch.compile,
                                     #   GPU = CPU, causality, step-by-step generation = full sequence
```

The core tests cover the Triton kernels against their PyTorch paths, gradient checkpointing, saving, loading and
resuming, meta-device construction, FSDP2 with two CPU processes, causality and edge cases. On CPU, the Triton kernels
run in the interpreter. For 1.0.0 both suites pass in full on CPU with PyTorch 2.14.1: 55 / 55 and 18 / 18. With
PyTorch 2.11.0, 53 core tests pass and the two `torch.compile` tests are skipped (they need 2.14), and the stable suite
passes 18 / 18; on that version, Triton 3.6 runs the kernel tests in its interpreter only with NumPy < 2.4. See the
[release notes](docs/RELEASE_NOTES.md#verification).

## Reproducing the benchmark

**On CPU**, to get the exact cost per layer (FLOPs and bytes saved for the backward pass), latency, generation and
small-scale quality:

```bash
python benchmarks/banco_asrn.py costo latencia escritura            # ~5 min
TRITON_INTERPRET=1 python benchmarks/banco_asrn.py costo_kernel     # saved bytes with the Triton kernel
python benchmarks/banco_asrn.py calidad ablacion --tareas copia,mqar   # hours on CPU
python benchmarks/banco_asrn.py resumir                             # tables in results/banco_cpu/RESUMEN.md
```

These commands write to `results/banco_cpu/` and replace the shipped results; add `--salida /tmp/banco_cpu` to each
command to keep them.

The CPU text task reads the Vim 9.1 documentation from `/usr/share/vim/vim91/doc` (package `vim-runtime`).

**On an A100**, open [`benchmarks/asrn_colab.ipynb`](benchmarks/asrn_colab.ipynb) in Colab with an A100 runtime and
choose *Run all*. This one notebook runs everything on the GPU with PyTorch 2.14: it installs PyTorch 2.14.1 (the
session restarts once; then *Run all* again), the test suites and the 7 GPU checks, the GPU stability checks, one layer,
the ~50M model (also compiled), generation, copy, MQAR, WikiText-103, the ablation and the bounded-quotation experiment.
It installs the official rivals; if an original rival does not train on that GPU, it falls back to the reimplementation
in `rivales_lineales.py` and records this in the `implementacion` column. It saves every section to Google Drive as soon
as the section finishes and resumes after a disconnection. A full run is estimated at ~4–4.5 h (~55 Colab compute
units), and a quick mode at ~1 h 45 min.

**The bounded-quotation experiment** (CPU; the Colab notebook also runs it on the GPU) trains the full 1.0 stable layer
and four variants (`sin_hawkes_racha`, `puerta_sin_senales`, `sin_puerta`, `sin_reloj`) on synthetic text with bounded
quotations, and compares what each one writes with the real continuation:

```bash
python benchmarks/experimento_citas.py --semillas 0 1 2   # one run per seed -> results/citas/semilla_<s>.json
python benchmarks/experimento_citas.py --resumir          # joins the seeds: results/citas/resultados.json, RESUMEN.md
```

Seeds can run in separate processes, and an interrupted run resumes from the last finished model. The development
probes stay in `history/` (for example `python history/probes/reloj.py`).

## Repository layout

```text
asrn/                     the package (pip install .)
├── __init__.py           public API: crear_modelo, crear_desde_config, cargar (stable layer, group A), entrenar,
│                         evaluar, escribir, guardar, ConfigASRN, TALLAS, Protecciones, RecorteDinamico, convertir, ...
│                         and their English aliases (ASRNLayer, create_model, train, generate, ...)
├── __main__.py           python -m asrn / asrn-train: the training command line with the stable layer
├── estable.py            CapaASRNEstable, Protecciones, convertir(), RecorteDinamico
└── nucleo.py             the v89 core: CapaASRN and its Triton kernels (incl. the ESTABLE mode), BloqueLocal,
                          ModeloASRN, ConfigASRN/TALLAS, entrenar, evaluar, escribir, guardar/cargar, FSDP, CLI
tests/                    the test suites: test_nucleo.py (55 tests of the core), test_estable.py (18 tests of the
                          stable layer and the API), verificar_gpu.py (7 GPU checks)
benchmarks/               the 1.0 benchmark and the experiments, with the Colab notebooks that run them
├── asrn_colab.ipynb      the Colab notebook: every test, the A100 benchmark and the quotation experiment
│                         (PyTorch 2.14)
├── banco_asrn.py         the benchmark entry point (CPU and A100 profiles); banco_gpu.py (GPU-only measurements),
│                         banco_modelos.py (ASRN, its ablation variants and the reference layers)
├── modelos_oficiales.py  Transformer++ and the official Mamba-2 and RWKV-7; rivales_lineales.py (reimplementations)
├── experimento_citas.py  the bounded-quotation experiment with the 1.0 stable layer (CPU or GPU)
└── builders/             scripts that generate the Colab notebooks (asrn_colab.ipynb and the 100M kit's)
results/                  measured results, as they came out
├── banco_a100/           A100 runs, Oct 9 and 11, 2026: JSON, summary, charts
├── banco_cpu/            CPU runs: JSON, summary
└── citas/                the bounded-quotation experiment: per-seed JSON and logs, then the joined summary
examples/train_100m/      ready-to-run Colab kit to train a 103.5M-parameter ASRN on FineWeb
docs/                     ARCHITECTURE.md, TECHNICAL_REPORT.md, RELEASE_NOTES.md (each also in Spanish, *_es.md)
paper/                    the preprint: LaTeX sources (English and Spanish), figures, bibliography, Zenodo metadata
history/                  development history of v85-v89 (docs, experiments, results, probes); not part of the release
pyproject.toml            package metadata; also requirements.txt, LICENSE, README.md, README.es.md
```

Folder guides, each with what is there, how to run it and where its outputs go: [benchmarks/](benchmarks/README.md) ·
[results/](results/README.md) · [examples/train_100m/](examples/train_100m/README.md) · [paper/](paper/README.md) ·
[history/](history/README.md).

## Documentation

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [español](docs/ARCHITECTURE_es.md) | Package layout, model and layer data flow (Mermaid diagrams), the clock pipeline, training and generation paths |
| [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) · [español](docs/TECHNICAL_REPORT_es.md) | Full method and equations, numerical stability, every benchmark figure with its caveats, the ablation and a per-component evidence audit |
| [docs/RELEASE_NOTES.md](docs/RELEASE_NOTES.md) · [español](docs/RELEASE_NOTES_es.md) | Changes in 1.0 and compatibility |
| [results/README.md](results/README.md) | Index of the raw results |
| [benchmarks/README.md](benchmarks/README.md) · [examples/train_100m/README.md](examples/train_100m/README.md) | The benchmark files and the 100M training kit |
| [history/README.md](history/README.md) | Development history, with a map from pre-1.0 paths to the 1.0 layout |
| [paper/README.md](paper/README.md) | Preprint drafts in LaTeX (English and Spanish) and their bibliography |

## Limitations

- **Scale.** Quality was measured with 2.5–46M parameters and speed with ~50M, and WikiText-103 training was far from
  convergence. Behaviour at larger scale has not been measured yet; the first 100M-parameter run is on the roadmap.
- **Protocol.** The study used two learning rates, three seeds and one text corpus, and the learning rates were chosen
  on the same evaluation that is reported. With the same learning rate of 10⁻³ (one seed), Mamba-2 was ahead of ASRN on
  WikiText (86.0 vs 88.6). No comparison was made at equal compute.
- **Text quality against RWKV-7 is unresolved.** In this benchmark ASRN scored 67.8 and RWKV-7 72.4 (not significant).
  In an earlier run, with another protocol and a reimplemented RWKV-7, RWKV-7 was better (47.87 vs 57.02).
- **Inductive bias.** ASRN receives token ids and has exact matching built in. The MQAR variant used here is at
  ceiling for ASRN.
- **Robustness of copy learning.** Generalization to 16× the training length ranges from 43% to 97% depending on the
  seed. 3 of 24 light ablation runs did not leave the initial plateau within 2,000 steps. The same sensitivity made one
  core test (`test_entrenar_aprende_a_copiar_y_reanuda`) fail on the Colab A100 machine during development: at a
  learning rate of 3e-3, whether a small model leaves the plateau in 600 steps depends on the order of floating-point
  sums (thread count, MKL instruction set, PyTorch version). The test now trains at 6e-3, which left the plateau in
  every seed, thread count and PyTorch version tried; the plateau itself remains a property of copy learning.
- **Speed and memory.** There is a ~12 ms floor per layer on short inputs. The layer uses about twice attention's memory
  per token. Generation is the slowest of the four models and O(t) per token; O(1)-time generation is on the roadmap.
- **Regulation mechanisms on natural text.** The gate, the clock and the Hawkes and streak signals are non-intrusive on
  copy and MQAR. The active role of the gate and of the Hawkes and streak signals is validated in one controlled
  synthetic experiment (3 seeds, d = 64); the clock had no measurable effect there, and its intended role (topic shifts)
  is untested. Their ablation on natural corpora with distractors and topic shifts is planned for v1.1. The suffix and
  the confirmation are retrieval refinements whose individual contribution is not separable on these saturated tasks.
- **Engineering.** FSDP has been tested with two CPU processes and with one GPU process (NCCL), but not yet across
  several GPUs. `RecorteDinamico` is untested with FSDP and re-warms after a resume. fp16 with FSDP is rejected (use
  bf16). Saving a sharded model gathers the full weights and AdamW state in the RAM of process 0, about 12 bytes per
  parameter. `log_alfa_min` and `mejor_max` have no dedicated tests.

## Roadmap / Future work (v1.1+)

ASRN 1.0 trains a ~50M-parameter model at a flat 170–173k tokens/s from 1,024 to 32,768 tokens per sequence on a single
A100. To scale further, the release includes FSDP2 sharding (`repartir_fsdp`), covered by a two-process FSDP test on CPU
in `tests/test_nucleo.py` and a one-process NCCL check on the A100, and
[`examples/train_100m/`](examples/train_100m/README.md), a ready-to-run Colab kit for a 103.5M-parameter model on
FineWeb. The next versions build on this:

- **Kernels.** A Triton kernel for log-normalizer table mixing (`mezcla_lse`), and the kernel proposals of the
  [technical report](docs/TECHNICAL_REPORT.md): a persistent sliding window, a shared n-gram sort, a 14-bit radix sort
  and a grid-parallel scan.
- **Generation in O(1) time per token**, with per-bucket ring buffers and n-gram hash maps.
- **Scale.** The first 100M-parameter run on FineWeb with `examples/train_100m/`.
- **Regulation at scale.** A large-scale ablation of the gate, the clock and the Hawkes and streak signals on natural
  corpora with distractors and topic shifts.
- **Protocol.** Wider learning-rate grids (including Transformer++ at 3·10⁻⁴ and 6·10⁻⁴), and re-runs of `mezcla_lse`
  on MQAR and of the Transformer++ prefix memory.
- **Toolchain.** Compiled runs (PyTorch ≥ 2.14) and Mamba-2 with `causal-conv1d`.

## Citation

If you use ASRN, please cite the software:

```bibtex
@software{calvario2026asrn,
  author  = {Calvario, Alexis},
  title   = {{ASRN}: Adaptive Sparse Recurrence Network},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/KIROKOWA/ASRN-1}
}
```

The accompanying preprint, *ASRN: Adaptive Sparse Recurrence Networks — Linear-memory long-range copying with a learned
proper-time clock and a Hawkes-gated copy gate* (Alexis Calvario, 2026), is prepared for Zenodo in
[`paper/`](paper/README.md), with its metadata in `paper/zenodo.json`. Once the preprint is published, please cite its
DOI as well.

**DOI.** The DOI badge at the top is a placeholder. The DOI will be filled in here from the Zenodo record of
`paper/zenodo.json` once it is registered.

## License

The code is released under the [Apache License 2.0](LICENSE). The paper sources and figures in
[`paper/`](paper/README.md) are released under CC BY 4.0 ([`paper/LICENSE.md`](paper/LICENSE.md)). Everything else in
the repository (tests, benchmarks, results, examples, documentation and history) follows the code license.

**Author:** Alexis Calvario — conception, architecture, implementation, experiments and direction of the project.
Every measured figure in this repository is traceable to runnable code or to the published results; what was deduced
rather than measured is marked as such. If something does not hold, please open an issue.
