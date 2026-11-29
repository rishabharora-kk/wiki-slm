import glob, os, re, subprocess
import numpy as np, torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
W="/kaggle/working"; T="/kaggle/temp"; os.makedirs(T, exist_ok=True)
def sh(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True); print("$",c[:170],"->",r.returncode,flush=True); return (r.stdout or "")+(r.stderr or "")
sh(f"git clone https://github.com/ggml-org/llama.cpp {W}/llama.cpp")
sh(f"cd {W}/llama.cpp && cmake -B build -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4 --target llama-tokenize llama-perplexity")
B=f"{W}/llama.cpp/build/bin"
D=os.path.dirname(glob.glob("/kaggle/input/**/meta.json",recursive=True)[0])
tok=AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M"); eos=tok.eos_token_id
test=np.fromfile(f"{D}/test.bin",dtype=np.uint16,count=6000).astype(np.int64).tolist()
seg=[t for t in test if t!=eos][:3500]; text=tok.decode(seg); open(f"{T}/s.txt","w").write(text)
def ppl(gguf, extra="", c=512):
    o=sh(f"{B}/llama-perplexity -m {gguf} -f {T}/s.txt -c {c} -t 4 {extra}")
    return re.findall(r"Final estimate: PPL = ([\d.]+)",o) or o[-300:]
# CONTROL: known-good SmolLM2-135M through the same convert + perplexity path
ctl=snapshot_download("HuggingFaceTB/SmolLM2-135M")
print(sh(f"python {W}/llama.cpp/convert_hf_to_gguf.py {ctl} --outfile {T}/ctl.gguf --outtype f32")[-200:])
print("CONTROL SmolLM2-135M c=512:", ppl(f"{T}/ctl.gguf")); print("CONTROL SmolLM2-135M c=1024:", ppl(f"{T}/ctl.gguf",c=1024))
ctlm=LlamaForCausalLM.from_pretrained(ctl).float().eval()
x=torch.tensor([tok(text,add_special_tokens=False)["input_ids"][:1024]])
with torch.no_grad(): print("CONTROL HF ppl 1024tok:", float(np.exp(ctlm(x[:,:-1],labels=x[:,1:]).loss.item())))
# MY MODEL
cfg=LlamaConfig(vocab_size=49152,hidden_size=512,intermediate_size=1536,num_hidden_layers=8,num_attention_heads=8,num_key_value_heads=4,max_position_embeddings=1024,tie_word_embeddings=True,rms_norm_eps=1e-5,bos_token_id=0,eos_token_id=0)
ck=torch.load(glob.glob("/kaggle/input/**/br/0.5B_C0_s0/final.pt",recursive=True)[0],map_location="cpu")["model"]
m=LlamaForCausalLM(cfg); m.load_state_dict(ck); m=m.float().eval()
d=f"{T}/my"; m.save_pretrained(d); tok.save_pretrained(d)
sh(f"python {W}/llama.cpp/convert_hf_to_gguf.py {d} --outfile {T}/my.gguf --outtype f32")
g=f"{T}/my.gguf"
for name,extra,c in [("base","",512),("no-bos","--override-kv tokenizer.ggml.add_bos_token=bool:false",512),("fa-off","-fa off",512),
                     ("f32-kv","-ctk f32 -ctv f32",512),("1thread","-t 1",512),("c1024","",1024),("c256","",256)]:
    print("MY",name,ppl(g,extra,c))
sh(f"python {W}/llama.cpp/convert_hf_to_gguf.py {d} --outfile {T}/my16.gguf --outtype f16"); print("MY f16",ppl(f"{T}/my16.gguf"))
x=torch.tensor([tok(text,add_special_tokens=False)["input_ids"][:1024]])
with torch.no_grad(): print("MY HF ppl 1024tok:", float(np.exp(m(x[:,:-1],labels=x[:,1:]).loss.item())))
# my model: ppl on the SAME text as llama-style windows: HF over 3 consecutive 512-windows (second half scored like llama)
ids=tok(text,add_special_tokens=False)["input_ids"]; ls=[]
for s in range(0,len(ids)-512,512):
    xx=torch.tensor([ids[s:s+512]])
    with torch.no_grad(): lg=m(xx).logits[0,:-1].float(); lp=torch.log_softmax(lg,-1)
    t=xx[0,1:]; ls+=(-lp[torch.arange(len(t)),t])[255:].tolist()
print("MY HF ppl llama-style (2nd half of 512 windows):", float(np.exp(np.mean(ls))), "n",len(ls))
