"""--qat_embed: tied embedding/head are quantized in forward, share one master param, and plain_sd loads into a plain Llama."""
import sys, torch, torch.nn as nn, torch.nn.utils.parametrize as P
sys.path.insert(0, "train")
from fakequant import q4_0_ste, q4_0
from transformers import LlamaConfig, LlamaForCausalLM
cfg = LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=1, num_attention_heads=2,
                  num_key_value_heads=2, tie_word_embeddings=True)
raw = LlamaForCausalLM(cfg)
class Q(nn.Module):
    def forward(self, w): return q4_0_ste(w)
for m in raw.modules():
    if isinstance(m, nn.Linear): P.register_parametrization(m, "weight", Q())
P.register_parametrization(raw.model.embed_tokens, "weight", Q())
raw.lm_head.parametrizations.weight.original = raw.model.embed_tokens.parametrizations.weight.original
assert raw.lm_head.parametrizations.weight.original is raw.model.embed_tokens.parametrizations.weight.original
W = raw.model.embed_tokens.parametrizations.weight.original
assert torch.equal(raw.model.embed_tokens.weight, q4_0(W)) and torch.equal(raw.lm_head.weight, q4_0(W))
raw(torch.randint(0, 256, (2, 8))).logits.sum().backward(); assert W.grad is not None
assert len({id(p) for p in raw.parameters()}) == len(list(dict.fromkeys(id(p) for p in raw.parameters())))
sd = {k.replace("parametrizations.weight.original", "weight"): v for k, v in raw.state_dict().items() if "parametrizations" not in k or k.endswith("original")}
LlamaForCausalLM(cfg).load_state_dict(sd); print("qat_embed ok")
