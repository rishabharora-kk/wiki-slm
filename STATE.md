# wiki-slm operator state (repo is the only memory)

Goal: execute docs/PLAN.md ("Does it survive Q4?"). Owner: Claude as CEO/operator, user authorized 24/7 autonomy
(2026-11-26). Hard limits: no spending, never read/print Kaggle credentials, user's HF_TOKEN is theirs to add.

## Done
- Repo public; plan + draft PREREG.md; data/prepare.py; train/train.py + fakequant.py (CPU smoke: trunk, QAT branch, resume all pass).

## In flight
- Kaggle CPU kernel `kingkiller2164/wiki-slm-prep` (private) tokenizing wikimedia/wikipedia 20231101.en -> /kaggle/working/out (uint16 shards, meta.json). Pushed 2026-11-26; started RUNNING.

## Decisions (2026-11-26)
- Second research pass (docs/research-pass2.md) narrowed the claim; PREREG.md rewritten to v2 (still DRAFT). Trainer cooldown is now 1-sqrt with --final_lr_frac.
- HF_TOKEN is NOT needed until final model upload; user adds it as a Kaggle Secret on the training notebook then.
- Training kernel can use prep kernel output via kernel_sources (no local copy needed).

## TODO from pass 2
- C3 (post-hoc QAT) arm: needs a branch mode from a finished C0 final.pt (no optimizer state) - add --init_from.
- Reserve cooldown/eval shards (check meta.json token total vs 4B trunk + 0.8B cooldown); separate imatrix calibration split; OOD eval set (FineWeb-Edu sample).
- Pin llama.cpp commit; --pure quants; gguf-dump type table; fakequant bit-match test (max abs diff 0).
- SmolLM2-135M/360M anchor through same eval; 3 seeds C0/C2 @20 tok/param.

## Next (in order)
1. When prep COMPLETE: `kaggle kernels output kingkiller2164/wiki-slm-prep -p <dir>` check meta.json (~4-5B tokens, no id overlap), upload as Kaggle dataset `wiki-smollm2-u16` (private first).
2. Phase 0 GPU kernel (T4x2, ~2h): measure tok/s (>=40k), torch.compile on sm_75?, LR sweep {1e-3,2e-3,4e-3} @80M tokens, resume test. Adjust --micro/--lr.
3. Read arXiv 2510.06213 fully, then freeze PREREG.md (commit SHA predates trunk).
4. write fakequant bit-exact check vs llama-quantize --pure Q4_0 (needs llama.cpp build) ; GGUF F16 ppl parity.
5. Trunk in commit-mode chained sessions (resume auto); then branches; eval; edge bench; write-up.

## Blocked
(none)

## Log
- 2026-11-30: evalF1 COMPLETE (clean, parity-checked pipeline; results_evalF1.jsonl; seed 0, 64x1024 test tokens, no CIs yet). KLD x1e3 at --pure Q4_0: 0.5B R 19.7 / C0 23.2 / C0ema 20.5 / C2 22.5; 1.0B R 26.0 / C0 33.0 / C0ema 28.9 / C2 29.8. Q2_K 1.0B: R 466 C0 606 C0ema 474 C2 489. Reads (preliminary, single seed): (1) error rises with tokens 0.5B->1B (Kumar direction, 2 points only); (2) cooldown raises error vs raw R (replicates Geiping); (3) EMA recovers most of it (H4 direction ok); (4) C2 beats C0 only modestly (-3%/-10% at Q4_0) - SUSPECT CAUSE: --pure also quantizes the tied embedding/head (25M of 50M params), which QAT leaves fp. Next unit: QAT incl. tied embedding (arm C2e) + eval default-mixed Q4_0; log as a PREREG deviation.
- 2026-11-30: branchF1 COMPLETE (~3.3 GPU-h, clean): final val (step 2200/4500, raw weights) 0.5B C0 3.0018 vs C2 3.0120 (+0.0103); 1.0B C0 2.8622 vs C2 2.8742 (+0.0120). QAT FP cost slightly EXCEEDS H3's 0.01 bound at both milestones (to be reported as is). Finals in kernel wiki-slm-branchF1 output br/<tag>_<arm>_s0/. Launched evalF1 (CPU): R/C0/C0ema/C2 x {0.5B,1.0B}, 7 --pure quants, KLD vs F32. GPU this week ~ +3.3h since F3.
- 2026-11-30: PARITY CHECK PASSED (kernel wiki-slm-evalP, CPU): clean R_1.0B, llama.cpp F32 ppl 20.16 vs HF scorer 20.80 on the same text (3% gap, attributable to tokenizer 

 merging/BOS; earlier broken pipeline was ~1000). Clean R_1.0B pure Q8_0 KLD 0.00029, Q4_0 KLD 0.0260 (dNLL 0.026) -> quantization pipeline trustworthy. Next: full sweep via evalA-style kernel once branchF1 finals exist.
- 2026-11-30: trunkF2 COMPLETE (~10.3h): resumed at 6241 OK (rank-synced stop worked, no NCCL error), reached step 13250 / 3.47B tok, val 2.879, max jump 0.003. Milestones 0.5B, 1.0B (F1) and 2.0B (F2) saved in trunkF2 output. Launched trunkF3 (wall 200 min, ~2000 steps) to finish 4.0B. GPU ~20h since the valid restart. Next: branches from F-chain milestones (kernel sources trunkF3), then GGUF eval with a llama.cpp-vs-HF ppl parity check FIRST.
- 2026-11-30: trunkF3 COMPLETE: clean 4B trunk done (step 15258, val 2.868, ckpt_0.5B/1.0B/2.0B/4.0B exist in kernel wiki-slm-trunkF3 output trunk/). PREREG v2 FROZEN at commit 43dc8ab (before any branch/eval). Launched branchF1 (C0+EMA and C2 QAT at 0.5B and 1.0B, seed 0, ~3h). Next: llama.cpp-vs-HF ppl parity check (CPU kernel), then GGUF eval, then 2B/4B branches, C3, seeds.
- 2026-11-29: trunkF1 ended by NCCL collective timeout at its wall limit (ranks hit the wall-clock stop on different steps; rank0 saved while rank1 waited in allreduce). Lost only the final save; ckpt_latest (28 min earlier, ~step 6.5k / ~1.7B tok), ckpt_0.5B, ckpt_1.0B intact. Healthy: val 4.84 -> 2.94 @1.64B tok (next-token), max jump 0.0004. FIX: stop decision all-reduced every 10 steps. Launched trunkF2 (resumes from F1, wall 620 min, ~2.2B tok -> reaches 2.0B milestone, maybe ~3.9B). GPU this week ~9.6h(F1)+0.25 since the invalid runs; quota status unknown.
- 2026-11-29: fix VERIFIED on real data (kernel wiki-slm-fixcheck, 0.25 GPU-h): independent scorer next-token loss 5.19 vs t+2 loss 8.98; train val 4.49 @ step 300 (old buggy run: 5.72). Relaunching clean trunk chain 'trunkF*' (sources prep only; old trunk1-3/branchA/B/eval* kernels are INVALID, ignore). trunkF1 wall 560 min -> expect ~2.1B tok incl. 0.5/1/2B milestones; then trunkF2 (sources trunkF1) to reach 4B. Chose full 4B per prereg (user hasn't answered); milestones give graceful degradation if quota runs out. Before any quantization eval: sanity-check GGUF ppl matches HF llama-style ppl on a control.
- 2026-11-29 **MAJOR BUG, ALL PRIOR TRAINING INVALID.** train.py passed `labels=y` (already shifted) to HF's LlamaForCausalLM, which shifts again, so every checkpoint (trunk 0-4B, branches 0.5/1/2B; ~25 GPU-h) was trained to predict token t+2, not t+1. Found because GGUF/llama.cpp ppl was ~1000 on every model (and a control, SmolLM2-135M, scored 12-16 in llama.cpp but 22,136 under our double-shifted scorer). All earlier val losses (4.2 etc.), cooldown/QAT deltas, and the KL tables are for the wrong objective and MUST NOT be cited. Fix: explicit CE in train/train.py (`lm_loss`) + train/test_shift.py regression test (old pattern loss 7.8 vs 0.003 on a toy). Lesson: sanity-check against an external scorer (llama.cpp) BEFORE the long run, not after. Retrain from scratch; validate with a short GPU run first.
- 2026-11-28: evalA v2 produced pipeline-valid numbers but test.txt had literal <|endoftext|> strings (ppl ~800 vs ~67 expected; Q2_K 'better' than F32 = tell-tale) -> provisional only. Provisional KLD@Q4_0: R .0254, C0 .0312, C2 .0289 (cooldown raises quant error, QAT recovers part). llama.cpp pinned 16f090f9. Fixed text (split on EOS, join with blank lines) + dnll regex; relaunched evalA (1.0B) and evalB (0.5B, 2.0B). Note --pure quantizes the tied embedding too (25M of 50M params).
- 2026-11-28: branchB COMPLETE: 2.0B C0 val 4.108 vs C2 4.121 (+0.014 FP cost; H3 bound is 0.01 - watch). GPU ~28h this week -> paused GPU; 4.0B branches, C3, seeds deferred to next quota window. Launched evalA (CPU only, no GPU quota): builds llama.cpp, exports R/C0/C2 @1.0B, --pure quants Q8_0..Q2_K, KL+PPL vs F32 on 64 chunks of test.bin. No llama.cpp installed on laptop (user hasn't answered; chose Kaggle). Evaluate 2.0B + 0.5B after debugging evalA.
- 2026-11-28: branchA COMPLETE (~3h): QAT works under torch.compile (~62k tok/s). Final-ish val (step 2200 / 4500): 0.5B C0 4.365 vs C2 4.374 (+0.009); 1.0B C0 4.209 vs C2 4.220 (+0.011, slightly over H3's 0.01 FP-cost bound - early, note). Cooldown beats trunk constant-LR val by ~0.09 at 0.5B. finals in kernel wiki-slm-branchA output br/<tag>_<arm>_s0/final.pt (+final_ema.pt for C0). Launched branchB (2.0B C0/C2, ~3.6h). GPU ~24h this week.
- 2026-11-28: trunk3 COMPLETE: resumed at 9449, reached 4.0B tok (step 15250), val 4.2028; milestones 0.5/1.0/2.0/4.0B in kernel wiki-slm-trunk3 output (trunk/ckpt_*B.pt). TRUNK DONE (~8h). GPU total ~21h this week (quota unverified; check Kaggle account page).
- Launched branchA (kernel wiki-slm-branchA): C0(+EMA) and C2(QAT) arms at 0.5B and 1.0B milestones, seed 0, cooldown 20% of milestone. Tests QAT+compile (auto-fallback without compile). Outputs final.pt/final_ema.pt/val.jsonl in br/<tag>_<arm>_s0. Next: branchB = 2.0B C0/C2 (~3.6h), then 4.0B (~7h, likely next week's quota), C3 post-hoc arm (needs --branch_from C0 final.pt with low lr), seeds.
- 2026-11-28: fakequant.py fixed: ggml quantizes with the UNROUNDED fp32 scale and only stores/dequantizes with fp16 (we rounded both -> 0.04% mismatches). Now bit-exact (max abs diff 0) vs gguf-py Q4_0 reference (train/test_fakequant_gguf.py). STILL TODO: confirm against real llama-quantize binary once llama.cpp is built (no cmake/compiler found on laptop; need prebuilt release or WSL).
- 2026-11-28: trunk2 COMPLETE (~9h): resumed at 2278 OK, reached 2.42B tok, val 4.238 (max val jump 0.003, no instability). Milestones saved: 0.5B (trunk1), 1.0B, 2.0B (trunk2 output). Launched trunk3 (wall 600 min, sources prep+trunk2) to finish 4B (needs ~1.58B tok, ~7.2h). GPU used ~16h of ~30h/wk quota (check account page).
- 2026-11-27: trunk1 COMPLETE (~2.7 GPU-h): 2250 steps / 0.59B tok, val 4.455, scale stable, ~61k tok/s, ckpt_0.5B.pt + ckpt_latest.pt saved. (First attempt failed on missing wall.txt: Kaggle uploads only the code file - inline per-session constants.) Launched trunk2 (wall 540 min, sources prep+trunk1). Then trunk3 sources trunk2 to reach 4B. GPU used ~7h so far.
- 2026-11-27: Speed test: torch.compile = 65k tok/s (2.5x; same loss), micro 12 no gain. 4B trunk ~17 GPU-h fits. LAUNCHED trunk session 1 (kernel wiki-slm-trunk1, wall 170 min, lr 2e-3, micro 8, --compile, from scratch). Sessions chain: trunkN sources trunk(N-1) (kaggle/trunk/trunk.py carries ckpts via /kaggle/input/**/trunk/). Splits: val.bin = imatrix calibration, test.bin = sealed eval. GPU used so far ~1.5h (+ this session). QAT+compile untested.
- 2026-11-27: Phase 0 v2 COMPLETE (~1h GPU). 27k tok/s on T4x2 (target 40k MISSED -> 4B trunk = ~41h, over budget). LR sweep @78M tok val: 1e-3 5.721, 2e-3 5.720, 4e-3 5.778 -> use 2e-3. No instability (scale 65536). Resume works (continues sanely; not bit-compared). Next: speed kernel (compile, micro12), then rescope trunk to fit ~35 GPU-h.
- 2026-11-27: Phase 0 v1 FAILED fast (~2.5 min GPU): CUDA OOM at --micro 16 (3GB fp32 logits). Fixed to micro 8, relaunched as v2 (commit 'Fix OOM'). GPU used so far: <0.1h.
- 2026-11-26: prep COMPLETE (4.88B train tok). Phase 0 GPU kernel kingkiller2164/wiki-slm-phase0 pushed (T4x2, kernel_sources=prep; est ~2 GPU-h). Read its log/outputs next: tok/s, LR sweep val losses (lr1e-3/2e-3/4e-3), resume check.
