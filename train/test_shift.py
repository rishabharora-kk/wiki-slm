"""Regression test for the 2026-11-29 bug: the loss must train logits[i] to predict token i+1 (not i+2).
Tiny model, synthetic sequences where next token = (cur + 1) % 50; after a few steps argmax must equal cur+1."""
import os, sys, torch, torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM
torch.manual_seed(0)
V = 50
cfg = LlamaConfig(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2,
                  num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=True)
m = LlamaForCausalLM(cfg); opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
def lm_loss(model_, x, y): return F.cross_entropy(model_(x).logits.float().view(-1, V), y.reshape(-1))
for _ in range(300):
    start = torch.randint(0, V, (16, 1)); t = (start + torch.arange(33)) % V
    loss = lm_loss(m, t[:, :-1], t[:, 1:]); opt.zero_grad(); loss.backward(); opt.step()
x = ((torch.randint(0, V, (4, 1)) + torch.arange(16)) % V)
pred = m(x).logits.argmax(-1)
acc_next = (pred[:, :-1] == x[:, 1:]).float().mean().item()
print("next-token acc", acc_next, "final loss", loss.item()); assert acc_next > 0.95
# and prove the old call pattern was wrong: HF's built-in loss double-shifts
l_hf = m(x[:, :-1], labels=x[:, 1:]).loss.item(); l_ok = lm_loss(m, x[:, :-1], x[:, 1:]).item()
assert l_hf > 5 * l_ok, (l_hf, l_ok); print("old pattern loss", l_hf, "vs correct", l_ok); print("shift test ok")
