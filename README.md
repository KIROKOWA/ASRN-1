# ASRN — Adaptive Sparse Recurrence Network

**A copy layer for language models that finds earlier occurrences of the current context with learned hash tables and copies what came next — with memory linear in sequence length.**

[Versión en español](README.es.md) · [Technical report](ASRN_v89_Whitepaper.md) · License: Apache 2.0

> Code identifiers and comments are in Spanish (the author's language). The math and the API are documented in the technical report.

---

## What it is

Transformers compare every token with every previous token: O(N²) time and memory. ASRN takes a different route for one specific job — **finding and reusing what already appeared in the text** — and does it sparsely:

1. **Learned hash tables.** Each of T tables assigns every position to a bucket (n_bits sign bits of a learned projection). A query only looks at its C most recent bucket-mates, so the cost per token is constant.
2. **Exact suffix confirmation.** Candidates that share an exact suffix (up to 4 tokens) with the current position get a learned bonus.
3. **Data-dependent proper time.** Each token advances a learned clock β_t ≥ 0. Memory decays with a continuous kernel α_s·e^(−κ(B_t − B_s)) measured in that proper time, not in raw token count.
4. **Hawkes intensity and repetition streak.** A per-n-gram Hawkes intensity and a repetition-streak counter tell the copy gate *how long* the current quotation has been running, and a learned non-monotonic response lets the gate learn when to stop copying.
5. **Associative parallel scan.** All the recurrences above run as an even–odd parallel prefix scan: O(N) work, O(log N) depth, O(N) saved activations, stable in fp32 and bf16.

The full model stacks causal local blocks (short convolution + MLP) with ASRN layers between them. There is no positional table.

![Inside an ASRN layer: where to copy (green) and whether to copy (orange)](docs/arquitectura_capa.svg)

**[How it works, with every formula →](ARQUITECTURA.md)** (in Spanish; the diagrams and math read in any language).

**Complexity, stated precisely:** activation memory is **O(N)**; time is **O(N log N)** because of the bucket sorts. Both are far below the O(N²) of full attention.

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

**Measured on an A100 GPU (full details, in Spanish, in [`resultados_gpu/`](resultados_gpu/LEEME.md)):**
- GPU output matches CPU, causality holds, bf16 training works, and FSDP with NCCL matches the unsharded model.
- Long-distance copy (3 runs, 9 seeds): ASRN reaches 99.9–100%, and on sequences 4× longer than trained on, 99.8% ± 0.3,
  95.5% ± 7.7 and 99.9% ± 0.2. At 16× it varies across seeds (30% to 99.8%; 90.9% ± 9.4 in the latest run). A same-size
  Transformer scores at chance on longer sequences.
- WikiText-103 with the same data (30M tokens, ~44M parameters), in all 3 runs: perplexity 56.8, 57.2 and 57.0 for ASRN
  vs 63.8, 63.4 and 63.4 for the Transformer; ~53 vs ~121–128 on 4× longer sequences. ASRN takes **1.45× longer** (4.0
  vs 2.8 minutes; 12.7 minutes before the speed work); a compute-matched comparison has not been run.
- Speed (after the speed work with Triton kernels, [`docs/RENDIMIENTO.md`](docs/RENDIMIENTO.md)): a 50M model trains
  at ~162k tokens/s at any sequence length, 4.6× its starting speed. **It is faster than the Transformer from 16k
  tokens** (1.18× at 16k, 1.68× at 32k) and slower on short sequences (1.24× at 4k, 1.41× at 1k). A single layer is
  20× faster than FlashAttention at 262k tokens (A100 80 GB). Compiled by parts
  (`compilar='partes'`, PyTorch 2.14) it trains at ~183k tokens/s; the compiled Transformer gains too, so the
  comparison holds: ASRN 1.20× and 1.76× faster at 16k and 32k, 1.26× and 1.45× slower at 4k and 1k.
- One ASRN layer every two blocks (`largo_cada=2`, same parameter count) learns the same (WikiText 57.06 vs 56.97;
  long-range copy holds) and trains 16–18% faster: it is the recommended shape
  ([`docs/RENDIMIENTO.md`](docs/RENDIMIENTO.md), section 5f).

- **Against Mamba-2 and RWKV-7** (the other linear-time models, `rivales_lineales.py`; same data and size, 3 seeds;
  [`resultados_gpu/`](resultados_gpu/LEEME.md), fifth run):
  - **RWKV-7 models text better**: WikiText-103 perplexity 47.9 vs 56.5 for ASRN (Mamba-2 59.5, Transformer 64.3).
  - **Only ASRN copies from far back**: 100% at 1,024 tokens and 99.6% at 4,096; Mamba-2 and RWKV-7 stay at chance
    (0.2% and 2.4%).
  - **On very long inputs the ASRN layer is the fastest**: 60 ms at 262k tokens vs 216 for Mamba-2, 547 for RWKV-7
    and 1,485 for FlashAttention. On short inputs Mamba-2 and attention are faster.

**Not yet tested:** multi-GPU training, large models, compute-matched comparisons, Long Range Arena, and scaling
curves. Mamba-2 and RWKV-7 here are reimplementations (not the official trained models), and their training speed
here does not represent their optimized versions.

## Any model size

Ask for the number of parameters you want; the code builds the configuration:

```python
import asrn_v89 as asrn

cfg = asrn.ConfigASRN.para_parametros('50m', V=32000)       # also '3k', '1.5b', 7e9 ...
print(cfg.d, cfg.n_capas, cfg.contar_parametros())          # 576 9 48785808 (exact count, no memory used)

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
layer, keeping the layer's Triton kernels; on an A100, doing that only for the layers cut the training step by 15%.
`compilar=True` (`--compilar todo`) compiles the whole model and stops using the Triton kernels.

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
validation loss) holds only the weights: load it with `cargar()`.

## Tests

```bash
python test_asrn_v89.py            # all 60 (2 to 4 minutes on CPU)
python test_asrn_v89.py fsdp       # only tests whose name contains "fsdp"
python verificar_gpu_v89.py        # 7 GPU checks: bf16, checkpoint memory, FSDP with NCCL, torch.compile,
                                   #   GPU = CPU, causality, step-by-step generation
```

**On a GPU (Google Colab, A100):** open `pruebas_gpu_a100.ipynb` in Colab and choose *Runtime → Run all*. It runs
the tests and the GPU checks, measures memory and time against attention (FlashAttention and the naive N×N version),
trains ASRN and a Transformer of the same size on a long-range copy task and on WikiText-103 (two learning rates per
model; the best one repeated with 3 seeds, reported as mean ± standard deviation), and saves every number and plot in
`resultados_gpu.zip`.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KIROKOWA/ASRN-1/blob/main/pruebas_gpu_a100.ipynb)

**Speed:** `medir_velocidad_a100.ipynb` (about 10 minutes on an A100) compares the current layer against the previous
version in the same session and shows where the time goes. Why ASRN trains slower than a Transformer and the plan to
speed it up (in Spanish): [`docs/RENDIMIENTO.md`](docs/RENDIMIENTO.md).

## Files

| File | Contents |
|---|---|
| `asrn_v89.py` | The layer, the model, configuration, training, generation, FSDP, CLI |
| `test_asrn_v89.py` | Test suite |
| `verificar_gpu_v89.py` | GPU verification script |
| `medir_velocidad_v89.py`, `medir_velocidad_a100.ipynb` | GPU speed: before vs after, and where the time goes |
| `rivales_lineales.py` | Mamba-2 and RWKV-7 (Triton kernels from flash-linear-attention), the linear-time rivals in the GPU tests |
| `pruebas_gpu_a100.ipynb` | GPU notebook for Google Colab: checks, benchmarks against a Transformer, copy task, WikiText-103 |
| `ARQUITECTURA.md`, `docs/` | How it works: diagrams and every formula of the layer; speed in `docs/RENDIMIENTO.md` |
| `ASRN_v89_Whitepaper.md` | Technical report: math, memory analysis, experiments, limitations |
| `experimento_cita_v87.py` | Synthetic quotation experiment |
| `versiones_anteriores/` | v85 and v87, kept only so the tests and the quotation experiment can compare against them (not for use) |
| `resultados_gpu/` | Results of one notebook run on an A100: summary, tables, plots and the executed notebook |
| `acantilado_racha.png` | Figure 1 of the technical report |

## Known limitations

- ASRN's advantage comes from finding and reusing repetitions. On tokens that never repeat, earlier experiments found it slightly worse than a local-only baseline.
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
(`python test_asrn_v89.py`), the quotation experiment (`experimento_cita_v87.py`) and the GPU check
(`verificar_gpu_v89.py`). What has not been measured is marked as untested. If you find something that does not hold,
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
