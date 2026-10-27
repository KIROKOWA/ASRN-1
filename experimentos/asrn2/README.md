# ASRN 2.0 Event Memory — isolated experiment

**Do not edit or overwrite `asrn/`.** It contains the stable, final ASRN 1.0 implementation.
This research component lives exclusively under `experimentos/asrn2/` in branch
`experimentos/asrn2-event-memory`.

## Current state
- `memoria_eventos.py`: causal periodic anchor memory with contextual query/key
  retrieval, top-k value combination, and trainable multiscale exponential decay.
- Gated output begins as identity, so existing model behavior is preserved if the
  module is inserted in a future *separate* experiment.
- `test_memoria_eventos.py`: identity, causal past invariance, gradients and invalid config.

Run: `python -m pytest experimentos/asrn2/test_memoria_eventos.py -q`

## Honest limitations
The current prototype computes similarities against **every historical anchor**,
so the search is *not* bounded-time; top-k only bounds the number of values
aggregated. Anchors are periodic, not semantic event boundaries. Time decay
uses token distance, not yet ASRN's proper-time clock. No trained language
improvement or GPU performance is claimed. CI has not yet run these tests.

## Next experiments
1. Build a reproducible semantic retrieval dataset with held-out paraphrases.
2. Implement an incremental bounded-probe index and measure recall vs cost.
3. Compare against the unchanged ASRN 1.0 and an equally trained Transformer.
4. Add full-sequence vs token-by-token parity and long-context stability tests.
