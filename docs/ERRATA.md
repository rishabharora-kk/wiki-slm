# Errata

## 2026-11-29: label double-shift (all earlier checkpoints invalid)
The first training runs (trunk to 4B tokens, branches at 0.5B/1B/2B) passed pre-shifted labels to HuggingFace's
`LlamaForCausalLM`, which shifts internally again. Models were trained to predict token t+2. Caught when llama.cpp
perplexity was ~1000 on every checkpoint and a known-good control (SmolLM2-135M) disagreed with our own scorer.
Those checkpoints and all numbers derived from them were discarded. `train/test_shift.py` now guards this.
