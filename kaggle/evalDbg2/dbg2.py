import glob, json, os, re, shutil, subprocess
import numpy as np, torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
W="/kaggle/working"; T="/kaggle/temp"; os.makedirs(T, exist_ok=True)
def sh(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True); print("$",c[:140],"->",r.returncode,flush=True); return (r.stdout or "")+(r.stderr or "")
sh(f"git clone https://github.com/ggml-org/llama.cpp {W}/llama.cpp")
sh(f"cd {W}/llama.cpp && cmake -B build -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4 --target llama-tokenize llama-perplexity")
B=f"{W}/llama.cpp/build/bin"
D=os.path.dirname(glob.glob("/kaggle/input/**/meta.json",recursive=True)[0])
tok=AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M"); eos=tok.eos_token_id
cfg=LlamaConfig(vocab_size=49152,hidden_size=512,intermediate_size=1536,num_hidden_layers=8,num_attention_heads=8,num_key_value_heads=4,max_position_embeddings=1024,tie_word_embeddings=True,rms_norm_eps=1e-5)
ck=torch.load(glob.glob("/kaggle/input/**/br/0.5B_C0_s0/final.pt",recursive=True)[0],map_location="cpu")["model"]
m=LlamaForCausalLM(cfg); m.load_state_dict(ck); m=m.float().eval()
test=np.fromfile(f"{D}/test.bin",dtype=np.uint16,count=6000).astype(np.int64).tolist()
seg=[t for t in test if t!=eos][:3500]
text=tok.decode(seg); open(f"{T}/s.txt","w").write(text)
hf_ids=tok(text,add_special_tokens=False)["input_ids"]; print("n hf ids",len(hf_ids),"roundtrip ok",hf_ids==seg)
snap=snapshot_download("HuggingFaceTB/SmolLM2-135M",allow_patterns=["tokenizer*","vocab.json","merges.txt","special_tokens_map.json","generation_config.json"])
print("snapshot files", os.listdir(snap))
def run(name, cfgfix, origtok):
    d=f"{T}/{name}"; os.makedirs(d,exist_ok=True); m.save_pretrained(d)
    if origtok:
        for f in os.listdir(snap): shutil.copy(f"{snap}/{f}", d)
    else: tok.save_pretrained(d)
    if cfgfix:
        c=json.load(open(f"{d}/config.json")); c.pop("rope_parameters",None); c["rope_theta"]=10000.0; c["rope_scaling"]=None
        c["bos_token_id"]=0; c["eos_token_id"]=0
        json.dump(c,open(f"{d}/config.json","w"),indent=1)
    out=sh(f"python {W}/llama.cpp/convert_hf_to_gguf.py {d} --outfile {T}/{name}.gguf --outtype f32")
    print(name,"convert warnings:",[l for l in out.split("\n") if "WARN" in l or "rror" in l][:6])
    o=sh(f"{B}/llama-tokenize -m {T}/{name}.gguf -f {T}/s.txt --ids --no-bos")
    mm=re.search(r"\[([\d, ]+)\]",o); ids=[int(x) for x in mm.group(1).split(",")] if mm else []
    n=min(len(ids),len(hf_ids)); first=next((i for i in range(n) if ids[i]!=hf_ids[i]),None)
    print(name,"llama ids",len(ids),"vs hf",len(hf_ids),"first mismatch",first,"match frac",sum(a==b for a,b in zip(ids,hf_ids))/max(n,1))
    if first is not None: print(" llama:",ids[max(0,first-3):first+8]," hf:",hf_ids[max(0,first-3):first+8])
    p=sh(f"{B}/llama-perplexity -m {T}/{name}.gguf -f {T}/s.txt -c 512 -t 4")
    print(name,"ppl:",re.findall(r"Final estimate: PPL = ([\d.]+)",p))
run("A_v5cfg_v5tok",False,False); run("B_legacycfg_origtok",True,True); run("C_legacycfg_v5tok",True,False); run("D_v5cfg_origtok",False,True)
x=torch.tensor([hf_ids[:1024]]); 
with torch.no_grad(): l=m(x[:,:-1],labels=x[:,1:]).loss.item()
print("HF ppl on same text (1024 tok)", float(np.exp(l)))
