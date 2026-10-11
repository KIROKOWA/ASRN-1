# ASRN — Adaptive Sparse Recurrence Network

**A copy layer for language models that finds earlier occurrences of the current context with learned hash tables and copies what came next — with memory linear in sequence length.**

[Versión en español](README.es.md) · [How it works](docs/ARQUITECTURA.md) · [Technical report](docs/ASRN_v89_Whitepaper.md) · [Results](resultados/LEEME.md) · License: Apache 2.0

> Code identifiers and comments are in Spanish (the author's language). The math and the API are documented in the technical report.

---

## What it is

Transformers compare every token with every previous token: O(N²) time and memory. ASRN takes a different route for one specific job — **finding and reusing what already appeared in the text** — and does it sparsely:

1. **Learned hash tables.** Each of T tables assigns every position to a bucket (n_bits sign bits of a learned projection). A query only looks at its C most recent bucket-mates, so the cost per token is constant.
2. **Exact suffix confirmation.** Candidates that share an exact suffix (up to 4 tokens) with the current position get a learned bonus.
3. **Data-dependent proper time.** Each token advances a learned clock β_t ≥ 0. Memory decays with a continuous kernel α_s·e^(−κ(B_t − B_s)) measured in that proper time, not in raw token count.
4. **Hawkes intensity and repetition streak.** A per-n-gram Hawkes intensity and a repetition-streak counter tell the copy gate *how long* the current quotation has been running, and a learned non-monotonic response lets the gate learn when to stop copying.
5. **Associative parallel scan.** All the recurrences above run as an even–odd parallel prefix scan: O(N) work, O(log N) depth, O(N) saved activations, stable in fp32 and bf16.

The full model stacks causal local blocks (short convolution + MLP) and places **one ASRN layer every two blocks**
(`largo_cada=2`, the default). There is no positional table.

![Inside an ASRN layer: where to copy (green) and whether to copy (orange)](docs/arquitectura_capa.svg)

**[How it works, with every formula →](docs/ARQUITECTURA.md)** (in Spanish; the diagrams and math read in any language).

**Complexity, stated precisely:** activation memory is **O(N)**; time is **O(N log N)** because of the bucket sorts. Both are far below the O(N²) of full attention.

## Results on an A100 GPU

ASRN against a Transformer with FlashAttention and against **Mamba-2** and **RWKV-7**, the other linear-time layers.
Same data and same size for every model, the best of two learning rates and 3 seeds each. Every number is in
[`resultados/`](resultados/LEEME.md); **the interactive charts** (hover shows each value, the legend toggles models)
are in [`resultados/graficas.html`](resultados/graficas.html): download it and open it in a browser. Plot labels are
in Spanish.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="resultados/graficas/capa_tiempo_oscuro.svg">
  <img alt="Time of a single layer vs sequence length: ASRN barely grows; at 262k tokens it takes 60 ms and FlashAttention 1,485 ms" src="resultados/graficas/capa_tiempo_claro.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="resultados/graficas/modelo_velocidad_oscuro.svg">
  <img alt="Training tokens per second of a 50M model: ASRN stays at ~200k at any length; the Transformer drops from 232k to 96k" src="resultados/graficas/modelo_velocidad_claro.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="resultados/graficas/texto_perplejidad_oscuro.svg">
  <img alt="WikiText-103 perplexity: RWKV-7 47.9, ASRN 57.0, Mamba-2 59.5, Transformer 64.3; on 4x longer inputs the Transformer rises to 123" src="resultados/graficas/texto_perplejidad_claro.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="resultados/graficas/copia_oscuro.svg">
  <img alt="Long-range copy accuracy: only ASRN learns it and keeps doing it on inputs 4 and 16 times longer" src="resultados/graficas/copia_claro.svg">
</picture>

In short:

- **Long inputs, fast.** One ASRN layer takes 60 ms at 262k tokens: 25× less than FlashAttention, 3.6× less than
  Mamba-2 and 9.2× less than RWKV-7. On short inputs FlashAttention and Mamba-2 are faster.
- **Training does not slow down.** A 50M model trains at ~200k tokens/s with sequences of 1k or 32k tokens. The
  Transformer is 1.16× faster at 1,024 tokens, ties at 4,096 and is 1.45× and 2.1× slower at 16k and 32k. Compiling
  both (PyTorch 2.14): ASRN 214k tokens/s, Transformer 272k at 1,024 tokens and 104k at 32k.
- **Copying that generalizes.** Only ASRN learns to copy from far back: 99.97% on sequences like the training ones and
  99.3% on sequences 4× longer (at 16×, 77% ± 23: it varies across seeds). Transformer, Mamba-2 and RWKV-7 are at
  chance on longer sequences.
- **Where it loses.** RWKV-7 models text better: perplexity 47.9 vs 57.0 for ASRN (Mamba-2 59.5, Transformer 64.3).
  On 4× longer sequences ASRN improves to 53.1 and the Transformer breaks down (122.6).

How it was sped up (from 45k to 214k tokens/s) and why the Transformer is still ahead on short inputs (in Spanish):
[`docs/RENDIMIENTO.md`](docs/RENDIMIENTO.md).

## Status (October 2026)

This is research code. We separate what has been measured from what has not.

**Confirmed by automated tests (62 tests, CPU):**
- Same function as previous versions: models saved by v85 and v87 load and produce the same outputs (up to 32-bit
  rounding, ~1e-7).
- Gradient checkpointing (`'asrn'` / `'todo'` levels): identical loss and gradients; saved activation memory 631 MB → 175 MB → 94 MB on a d=256, 8-layer test model at L=1024.
- Meta-device construction + `materializar()`: bit-identical to normal construction with the same seed, without ever holding the full model in one process.
- FSDP2 with 2 processes (CPU, gloo): forward, gradient norm and AdamW step match a single process; training, saving and resuming work in both directions (1 process ↔ several).
- `torch.compile` produces a single graph with the same results (CPU, PyTorch 2.14).
- Causality: changing future tokens never changes earlier outputs; edge cases (length 1, batch 1, vocabulary of 2) run; bad options and files fail with clear messages.

**Confirmed in experiments (see the technical report):**
- Synthetic quotation task: the copy gate learns by itself to stop at the maximum quotation length in the data; the longest copied run drops from 63 to 10–11 tokens with default sampling and no inference-time knobs.
- −44% saved activation memory per ASRN layer versus v85, same math.

**Measured on A100 GPUs** (five full notebook runs; [`resultados/`](resultados/LEEME.md), in Spanish):
- GPU output matches CPU, causality holds, bf16 training works, and FSDP with NCCL matches the unsharded model.
- One ASRN layer every two blocks (`largo_cada=2`) has almost the same parameter count, learns the same (WikiText 57.0
  vs 56.5, within seed variation; copying holds) and trains 13–18% faster. That is why it became the default in
  October 2026; `largo_cada=1` gives the previous shape.
- Local blocks: replacing the convolution with a fading memory (`mezcla='memoria'`) lowers perplexity by 5.7% but
  breaks copying on longer sequences (35% at 4×). The convolution stays the default.

**Stability review (October 2026, CPU and A100; [report in Spanish](docs/ESTABILIDAD_Y_BANCO.md)):** two numerical defects found
in `asrn_v89.py` and fixed in [`asrn_estable.py`](asrn_estable.py), which keeps the same weights and gives the same
outputs in normal use (to rounding, 1e-7): (1) the bucket mask is a score of −1e9, not −∞, so with an extreme time
kernel the softmax moves its mass to invalid keys, including the query itself and later tokens (a causality leak,
reproduced in PyTorch and in the Triton kernel); (2) the proper-time clock is a 32-bit running sum, which loses 2% of
precision between neighbouring tokens at 1M tokens, 10% at 4M, and stops advancing from 16M (CUDA's `cumsum` on an
A100 gives the same: 2.2%, 8.6%, and stopped on 16% of the steps at 16M). The stable layer uses an exact mask and a
64-bit clock (two 32-bit parts in the kernel; on GPU its projection avoids TF32), plus bounds on β, log α and the gate
signals, and an optional per-group dynamic gradient clipping (`RecorteDinamico`). On an A100 it closes the leak
exactly and costs +3% time and +4–5% memory at 262k tokens.

**Against the rivals on an A100 (October 2026):** with our Transformer++ (Llama recipe with FlashAttention-2; its
norms, RoPE and SwiGLU are not fused), the official Mamba-2 (`mamba_ssm`, without `causal-conv1d`) and the official
RWKV-7 (`flash-linear-attention`), nothing compiled. A ~50M ASRN model trains at 170–173k tokens/s from 1k to 32k
tokens per sequence; Transformer++ drops from 183k to 78k (ASRN is 2.17× faster at 32k, 5% slower at 1k), Mamba-2
stays at ~115k and RWKV-7 at 45–49k. One layer alone is among the slowest below 16k tokens (a ~12 ms launch floor) and
the fastest from ~19k (at 262k: 22.5× attention, 2.7× a whole Mamba-2 block and 7.8× RWKV-7, with 2.0×, 1.3× and 0.5×
their memory). Generation is the slowest (41 ms per token; Transformer++ 14, Mamba-2 25, RWKV-7 35). Quality at small
scale (3 seeds, two learning rates): copy at 4× the training length 99.9% (Transformer++ at chance; Mamba-2 did not learn it and RWKV-7
had not finished learning it within the budget), MQAR with 4× the pairs 98.5% vs 54.4% for Mamba-2 and 30.0% for RWKV-7
(Transformer++ did not learn MQAR in this budget), and WikiText-103 perplexity (45M parameters, 20M training
positions) 67.8 vs 72.4 (RWKV-7, high seed variance, not significant), 74.2 (Mamba-2) and 93.7 (Transformer++).
Caveats in the report: an earlier run with another protocol and a reimplemented RWKV-7 had RWKV-7 best on text,
learning rates at the grid edges (at 1e-3 Mamba-2 beats ASRN), one corpus, far from convergence.

**Not yet tested:** multi-GPU training, large models (the [kit to train a 100M one](entrenar_100m/LEEME.md) is ready
but has not been run), compute-matched comparisons, Long Range Arena, and scaling curves. In the five runs above, Mamba-2 and RWKV-7
are reimplementations (not the official trained models), and their training speed there does not represent their
optimized versions; the October 2026 benchmark uses the official Mamba-2 code and RWKV-7 code instead.

## Train a 100M ASRN

[`entrenar_100m/`](entrenar_100m/LEEME.md) has everything to train a **103.5M-parameter** ASRN from scratch (12 layers
of width 768, like GPT-2 small) on Google Colab with **FineWeb** from Hugging Face: it downloads and tokenizes the
data, trains on ~2B tokens, saves to Google Drive every 100 steps and resumes by itself if Colab disconnects, and at the
end plots the curves, measures perplexity and writes sample text. About 5–7 hours on an A100 (instructions in Spanish).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KIROKOWA/ASRN-1/blob/main/entrenar_100m/entrenar_asrn_100m.ipynb)

## Any model size

Ask for the number of parameters you want; the code builds the configuration:

```python
import asrn_v89 as asrn

cfg = asrn.ConfigASRN.para_parametros('50m', V=32000)       # also '3k', '1.5b', 7e9 ...
print(cfg.d, cfg.n_capas, cfg.contar_parametros())          # 600 9 48623832 (exact count, no memory used)

cfg = asrn.ConfigASRN.para_parametros('50m', V=32000, n_capas=12)   # fix anything you want; the rest adapts
```

From the command line: `--parametros 50m --V 32000`. The search uses an exact closed-form parameter count, so it checks
thousands of shapes in under 4 seconds and lands within 3% of the target, from a few thousand parameters (with a reduced
ASRN layer) to tens of billions. Among shapes within 3%, it picks a width/depth ratio close to 64. That is a reasonable
shape rule, not a measured optimum. If the target cannot be reached (for example, a vocabulary so large that the
embedding table alone exceeds it, or fixed values that leave nothing to adjust), it warns, or raises an error that says
why when the closest shape is more than 50% off.

You can also set every field by hand with `asrn.ConfigASRN(V=..., d=..., n_capas=..., ...)`, and `asrn.TALLAS` holds a
few example configurations.

That the code can *build and shard* a model of any size says nothing about how well it *learns*. Models above ~300M
parameters have never been trained.

## Install

```bash
pip install -r requirements.txt      # torch>=2.9 and numpy
```

Needs PyTorch 2.9 or newer and NumPy (saving a sharded FSDP run uses it). All tests pass with PyTorch 2.14 and with
2.9 (where the `torch.compile` test is skipped); with 2.6–2.8 the FSDP tests fail. `torch.compile` is optional and
needs PyTorch 2.14 (2.6–2.13 fail or crash with this model). Fastest on GPU is compiling by parts
(`compilar='partes'`, `--compilar`, or `asrn.compilar_partes(model)`): the local blocks and the small parts of each
layer, keeping the layer's Triton kernels; on an A100 it raises training speed by ~25%. `compilar=True`
(`--compilar todo`) compiles the whole model and stops using the Triton kernels.

## Quick start

```python
import asrn_v89 as asrn

cfg = asrn.ConfigASRN.para_parametros('125m', V=32000)   # any size you want
print(cfg.contar_parametros())                  # exact count, no memory used

modelo = asrn.crear_desde_config(cfg, semilla=0).to('cuda')
asrn.entrenar(modelo, tokens, validacion=tokens_val, largo=1024, lote=16, pasos=20000,
              guardar_en='modelo.pt')           # bf16, warmup + cosine, resume, Ctrl+C saves
texto, _ = asrn.escribir(modelo, prompt_tokens, n_nuevos=200)
```

`tokens` is a 1-D tensor of token ids from any tokenizer.

## Command line

```bash
# one GPU
python asrn_v89.py --datos tokens.bin --parametros 125m --V 32000 --checkpoint todo --guardar modelo.pt

# several GPUs (FSDP); use --ancho instead of --d with torchrun
torchrun --nproc_per_node=8 asrn_v89.py --fsdp --parametros 1b --V 32000 --datos tokens.bin --guardar modelo.pt

# resume (also from 1 GPU to several, or back); pass the same --pasos as the original run
python asrn_v89.py --datos tokens.bin --reanudar modelo.pt --guardar modelo.pt
```

Data formats: `.pt` (1-D tensor), `.bin` or `.u16` (raw uint16), `.i32` or `.u32` (raw int32).

Resume from the file given to `--guardar` (it holds the optimizer state and the step). The `.mejor.pt` file (best
validation loss) holds only the weights: load it with `cargar()`. `--largo_cada 1` puts one ASRN layer in every block
(the previous shape) and `--mezcla memoria` replaces the local blocks' convolution with the fading memory.

## Tests

```bash
python pruebas/test_asrn_v89.py            # all 62 (2 to 4 minutes on CPU)
python pruebas/test_asrn_v89.py fsdp       # only tests whose name contains "fsdp"
python pruebas/test_asrn_estable.py        # 15 tests of the protected layer (asrn_estable.py)
python pruebas/verificar_gpu_v89.py        # 7 GPU checks: bf16, checkpoint memory, FSDP with NCCL, torch.compile,
                                           #   GPU = CPU, causality, step-by-step generation
```

**On a GPU (Google Colab, A100):** open [`experimentos/pruebas_gpu_a100.ipynb`](experimentos/pruebas_gpu_a100.ipynb)
in Colab and choose *Runtime → Run all*. It runs the tests and the GPU checks, measures memory and time against
attention (FlashAttention and the naive N×N version), Mamba-2 and RWKV-7, trains every model at the same size on a
long-range copy task and on WikiText-103 (two learning rates per model; the best one repeated with 3 seeds, reported
as mean ± standard deviation), and saves every number and plot in `resultados_gpu.zip`, including that run's
interactive page `graficas.html`. To make the repository charts use a new run, unzip it into `resultados/corrida_N/`
and run `python resultados/hacer_graficas.py --corrida resultados/corrida_N`.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KIROKOWA/ASRN-1/blob/main/experimentos/pruebas_gpu_a100.ipynb)

**Everything against the rivals:** [`experimentos/banco_a100.ipynb`](experimentos/banco_a100.ipynb) runs the
benchmark of [docs/ESTABILIDAD_Y_BANCO.md](docs/ESTABILIDAD_Y_BANCO.md) on an A100 against Transformer++ (our Llama
recipe with FlashAttention-2), the official Mamba-2 (`mamba_ssm`) and RWKV-7 (`flash-linear-attention`): stability
checks on the real GPU, per-layer cost, training and generation speed, copy, MQAR, WikiText-103 and the ablation
(~3 h 20 min, saved to Google Drive after every run and resumed automatically; results of the first run in
[`resultados/banco_a100/`](resultados/banco_a100/RESUMEN.md)).

**Speed:** [`experimentos/medir_velocidad_a100.ipynb`](experimentos/medir_velocidad_a100.ipynb) (about 10 minutes on an
A100) compares the current layer against the previous version in the same session and shows where the time goes.

## Repository layout

```
asrn_v89.py           all of ASRN in one file: the layer, the model, configuration, training, generation, FSDP, CLI
asrn_estable.py       the ASRN layer with numerical protections for very long inputs (same weights as asrn_v89)
requirements.txt      torch and numpy
docs/                 how it works (ARQUITECTURA.md), the technical report, speed (RENDIMIENTO.md) and the diagrams
resultados/           the A100 runs (resultados.json), the charts (SVG and the interactive page) and their summary
entrenar_100m/        everything to train a 103M ASRN on FineWeb in Colab
experimentos/         the Colab notebooks (GPU tests, speed), Mamba-2 and RWKV-7 (rivales_lineales.py), the
  fuentes/            benchmark suite (banco_asrn.py) and the quotation experiment; in fuentes/, the notebook builders
pruebas/              the automated tests and the GPU check
  versiones_anteriores/   v85 and v87, kept only so the tests and the quotation experiment can compare against them
```

## Known limitations

- ASRN's advantage comes from finding and reusing repetitions. On tokens that never repeat, earlier experiments found it slightly worse than a local-only baseline.
- In `asrn_v89.CapaASRN` the proper-time clock is 32-bit: beyond ~1M tokens per sequence use `asrn_estable` (64-bit
  clock and exact mask).
- Generation (`escribir`) scores the new token against the whole memory before keeping the C most recent per bucket:
  O(t) per new token (3.8 ms at 512 tokens of context, 14.6 ms at 32k on CPU). On an A100 it is flat at ~41 ms per
  token up to 64k of context (launch-bound) and 2.8× slower than Transformer++. An O(1) design is described in
  [docs/ESTABILIDAD_Y_BANCO.md](docs/ESTABILIDAD_Y_BANCO.md), section 2.4.
- fp16 with FSDP is rejected on purpose; use bf16.
- Keep the weights in float32 and get bf16/fp16 speed through autocast (`entrenar(..., precision='bf16')`, or
  `torch.autocast` when you run the model). Converting the model with `.to(torch.bfloat16)` or `.half()` is rejected
  with a clear error: the layer mixes 32- and 64-bit arithmetic (clock, signatures, n-gram keys).
- Saving while sharded (FSDP) gathers the full weights and the AdamW state in the RAM of process 0 (about 12 bytes per
  parameter: ~84 GB for 7B). When resuming, the processes of one machine share a single memory-mapped copy of the file.

## How ASRN was made

ASRN was conceived and directed by **Alexis Calvario**. The idea of a copy layer that finds earlier occurrences of the
current context, and the direction of each version (what to try next, which results to keep and which to discard)
came from Alexis.

The code, the tests, the bug fixes and the optimizations were written with AI assistance (Claude, by Anthropic),
working under Alexis's direction across every version of ASRN. Alexis does not write code; the role was the research
one: proposing the ideas, deciding the experiments, and judging the results.

Because of that, every claim in this repository is backed by something you can run: the automated tests
(`python pruebas/test_asrn_v89.py`), the quotation experiment (`experimentos/experimento_cita_v87.py`), the GPU check
(`pruebas/verificar_gpu_v89.py`) and the Colab notebooks. What has not been measured is marked as untested. If you find something that does not hold,
please open an issue.

## Citation

```bibtex
@misc{asrn2026,
  title  = {ASRN: Adaptive Sparse Recurrence Network},
  author = {Alexis Calvario},
  year   = {2026},
  note   = {https://github.com/KIROKOWA/ASRN-1}
}
```

## License

Apache License 2.0. You may use, modify and distribute this code, including commercially, as long as you keep the license and copyright notices.
