"""Short real-data run with the fixed loss, then an INDEPENDENT scorer (explicit shift) on val.bin."""
import glob, os, subprocess
import numpy as np, torch, torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM
os.environ["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"
def sh(c): print("$",c[:150],flush=True); return subprocess.run(c,shell=True).returncode
sh("git clone --depth 1 https://github.com/rishabharora-kk/wiki-slm /kaggle/working/repo")
D=os.path.dirname(glob.glob("/kaggle/input/**/meta.json",recursive=True)[0])
sh(f"torchrun --nproc_per_node=2 /kaggle/working/repo/train/train.py --data {D} --out /kaggle/working/fc --lr 2e-3 --micro 8 --compile --max_steps 300 --val_every 100 --warmup 100 --ckpt_every_min 999 2>&1 | grep -E 'VAL|step 300|rror'")
cfg=LlamaConfig(vocab_size=49152,hidden_size=512,intermediate_size=1536,num_hidden_layers=8,num_attention_heads=8,num_key_value_heads=4,max_position_embeddings=1024,tie_word_embeddings=True,rms_norm_eps=1e-5)
m=LlamaForCausalLM(cfg); m.load_state_dict(torch.load("/kaggle/working/fc/ckpt_latest.pt",map_location="cpu")["model"]); m=m.cuda().half().eval()
v=np.fromfile(f"{D}/val.bin",dtype=np.uint16,count=16*1025).astype(np.int64)
t=torch.from_numpy(v).view(16,1025).cuda()
with torch.no_grad():
    lg=m(t[:,:-1]).logits.float(); nxt=F.cross_entropy(lg.view(-1,49152),t[:,1:].reshape(-1)).item()
    nxt2=F.cross_entropy(lg[:,:-1].reshape(-1,49152),t[:,2:].reshape(-1)).item()
print("INDEPENDENT next-token loss",nxt,"| t+2 loss",nxt2,"(next-token must be the lower one)")
