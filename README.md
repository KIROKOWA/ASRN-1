# ASRN — Adaptive Sparse Recurrence Network

**A copy layer for language models that finds earlier occurrences of the current context with learned hash tables and copies what came next — with memory linear in sequence length.**

[Versión en español](README.es.md) · [Technical report](ASRN_v88_Whitepaper.md) · License: Apache 2.0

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

**Complexity, stated precisely:** activation memory is **O(N)**; time is **O(N log N)** because of the bucket sorts. Both are far below the O(N²) of full attention.

## Status (October 2026)

This is research code. We separate what has been measured from what has not.

**Confirmed by automated tests (41 tests, CPU):**
- Same function as previous versions: models saved by v85–v87 load and produce identical outputs.
- Gradient checkpointing (`'asrn'` / `'todo'` levels): identical loss and gradients; saved activation memory 631 MB → 175 MB → 94 MB on a d=256, 8-layer test model at L=1024.
- Meta-device construction + `materializar()`: bit-identical to normal construction with the same seed, without ever holding the full model in one process.
- FSDP2 with 2 processes (CPU, gloo): forward, gradient norm and AdamW step match a single process; training, saving and resuming work in both directions (1 process ↔ several).
- `torch.compile` produces a single graph with the same results (CPU).

**Confirmed in experiments (see the technical report):**
- Synthetic quotation task: the copy gate learns by itself to stop at the maximum quotation length in the data; the longest copied run drops from 63 to 10–11 tokens with default sampling and no inference-time knobs.
- −44% saved activation memory per ASRN layer versus v85, same math.

**Not yet tested:** GPU validation of v88 (script included: `verificar_gpu_v88.py`), multi-GPU training, Long Range Arena, a speed/memory comparison of v88 against a Transformer, and scaling curves. Earlier versions of the layer measured favorable speed against a Transformer at long context, but those numbers will be re-measured with this version before being reported.

## Model sizes

`ConfigASRN` describes the whole model in one object. `TALLAS` ("sizes") provides ready-made configurations; parameter counts are exact.

| Size | Parameters | d | Layers |
|---|---|---|---|
| `nano-3k` | 2,948 | 10 | 2 (reduced ASRN layer, V=48) |
| `esp32-12m` | 11,980,218 | 256 | 14 (V=8000) |
| `30m` | 31,069,686 | 384 | 12 |
| `125m` | 121,207,806 | 768 | 16 |
| `350m` | 331,822,742 | 1024 | 28 |
| `1b` | 1,076,708,878 | 2048 | 24 |
| `7b` | 6,849,740,846 | 4096 | 40 |
| `27b` | 27,053,854,766 | 8192 | 40 |

That the code can *build and shard* a size says nothing about how well it *learns*. Sizes above ~300M have never been trained.

## Install

```bash
pip install "torch>=2.6"
```

Tested with PyTorch 2.14. FSDP needs PyTorch ≥ 2.6.

## Quick start

```python
import asrn_v88 as asrn

cfg = asrn.TALLAS['125m'].con(V=32000)        # change any field; the config is validated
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
python asrn_v88.py --datos tokens.bin --talla 125m --V 32000 --checkpoint todo --guardar modelo.pt

# several GPUs (FSDP); use --ancho instead of --d with torchrun
torchrun --nproc_per_node=8 asrn_v88.py --fsdp --talla 1b --V 32000 --datos tokens.bin --guardar modelo.pt

# resume (also from 1 GPU to several, or back)
python asrn_v88.py --datos tokens.bin --reanudar modelo.pt --guardar modelo.pt
```

Data formats: `.pt` (1-D tensor), `.bin` (raw uint16), `.i32` (raw int32).

## Tests

```bash
python test_asrn_v88.py            # all 41 (about 2–3 minutes on CPU)
python test_asrn_v88.py fsdp       # only tests whose name contains "fsdp"
python verificar_gpu_v88.py        # GPU checks: bf16, checkpoint memory, FSDP with NCCL, torch.compile
```

## Files

| File | Contents |
|---|---|
| `asrn_v88.py` | The layer, the model, configuration, training, generation, FSDP, CLI |
| `test_asrn_v88.py` | Test suite |
| `verificar_gpu_v88.py` | GPU verification script |
| `ASRN_v88_Whitepaper.md` | Technical report: math, memory analysis, experiments, limitations |
| `experimento_cita_v87.py` | Synthetic quotation experiment |
| `asrn_v85.py` | Baseline version used by the tests |
| `asrn_v87.py` | Previous version, used by the quotation experiment and a compatibility test |
| `acantilado_racha.png` | Figure 1 of the technical report |

## Known limitations

- Running inside a microcontroller (ESP32) requires a separate C export and 8-bit quantization. Standard TinyML toolchains have no bucket-sort operator. `nano-3k` and `esp32-12m` describe models to *train*, not a deployment path.
- ASRN's advantage comes from finding and reusing repetitions. On tokens that never repeat, earlier experiments found it slightly worse than a local-only baseline.
- fp16 with FSDP is rejected on purpose; use bf16.

## Citation

```bibtex
@misc{asrn2026,
  title  = {ASRN: Adaptive Sparse Recurrence Network},
  author = {Alberto},
  year   = {2026},
  note   = {https://github.com/KIROKOWA/ASRN-1}
}
```

## License

Apache License 2.0. You may use, modify and distribute this code, including commercially, as long as you keep the license and copyright notices.
