import glob, os, subprocess, sys
import numpy as np, torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
W="/kaggle/working"; T="/kaggle/temp"; os.makedirs(T, exist_ok=True)
def sh(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True); o=(r.stdout or "")+(r.stderr or ""); print("$",c[:160],"->",r.returncode,flush=True); return o
sh(f"git clone https://github.com/ggml-org/llama.cpp {W}/llama.cpp")
sh(f"cd {W}/llama.cpp && cmake -B build -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4 --target llama-tokenize llama-perplexity")
B=f"{W}/llama.cpp/build/bin"
D=os.path.dirname(glob.glob("/kaggle/input/**/meta.json",recursive=True)[0])
tok=AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
cfg=LlamaConfig(vocab_size=49152,hidden_size=512,intermediate_size=1536,num_hidden_layers=8,num_attention_heads=8,num_key_value_heads=4,max_position_embeddings=1024,tie_word_embeddings=True,rms_norm_eps=1e-5)
ck=torch.load(glob.glob("/kaggle/input/**/br/0.5B_C0_s0/final.pt",recursive=True)[0],map_location="cpu")["model"]
m=LlamaForCausalLM(cfg); m.load_state_dict(ck); m=m.float().eval()
hf=f"{T}/hf"; m.save_pretrained(hf); tok.save_pretrained(hf)
print(open(f"{hf}/config.json").read())
print(sh(f"python {W}/llama.cpp/convert_hf_to_gguf.py {hf} --outfile {T}/m.gguf --outtype f32")[-3500:])
# sample text from test tokens (no EOS)
test=np.fromfile(f"{D}/test.bin",dtype=np.uint16,count=4096).astype(np.int64).tolist()
eos=tok.eos_token_id
seg=[t for t in test[:600] if t!=eos]
text=tok.decode(seg)
open(f"{T}/s.txt","w").write(text)
hf_ids=tok(text,add_special_tokens=False)["input_ids"]
print("orig ids == retok ids:", seg==hf_ids, len(seg), len(hf_ids))
print("llama-tokenize:", sh(f"{B}/llama-tokenize -m {T}/m.gguf -f {T}/s.txt --ids --no-bos")[-600:])
print("hf first ids:", hf_ids[:30])
x=torch.tensor([hf_ids[:512]])
with torch.no_grad(): l=m(x[:,:-1],labels=x[:,1:]).loss.item()
print("HF loss on retokenized text", l, "ppl", float(np.exp(l)))
for c in [256,512]:
    print(f"llama-perplexity c={c}:", sh(f"{B}/llama-perplexity -m {T}/m.gguf -f {T}/s.txt -c {c} -t 4")[-700:])
