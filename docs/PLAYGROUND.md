# Playground: autonomous improvement loop on the final system

## Round 4 summary

**A neutral/negative result, not a finding.** Round 4 (branch `playground4`, 2026-11-15, 20:07–23:10 of a 4 h limit) tested whether a much stronger cross-encoder helps. BAAI/bge-reranker-v2-m3 (XLM-RoBERTa large) was fine-tuned with LoRA on train and used as a third stage that re-ranks the champion `final_r2`'s top 30. **It was rejected on holdout and nothing was kept**, so dev was not scored and there is no dev CI. The champion stays `final_r2`. Details: [Round 4](#round-4).

| | tune_val | holdout | Δ holdout | w/o iota | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: |
| `final_r2` (champion) | 0.4224 (in-sample) | **0.3858** | | 0.3541 | 2573 |
| + zero-shot v2-m3 (reference) | 0.3480 | | | | 5928 |
| + LoRA v2-m3 | 0.3756 | 0.3765 | −0.0093 | 0.3561 (+0.0019) | 5744 |

- **LoRA fine-tuning helped v2-m3 itself:** +0.028 over zero-shot on tune_val, close to the other participant's +0.033. **It did not beat the champion:** holdout −0.0093 (CI [−0.045, +0.023]).
- **Mixed per-query evidence.** 94 holdout queries improve and 53 get worse, and averaged over queries the change is +0.031: history +0.059 over 112 queries, economics +0.090, cardano +0.108. The macro loss comes from four small-domain queries: two in quant, one in iota, one in workplace. The rule uses the macro, so it is rejected. A version trained on all of tune, or judged on dev, might come out differently, but this round cannot show that.
- **Compute limited the test.** On the 16 GB M4, training ran at ~18.5 s per step in any precision. The adapter was trained on only **40% of tune_train** (88 min) instead of all of it (~230 min), and step 4 (retraining on all of tune) did not fit. A first 60% run was stopped after it appeared to stall under memory pressure (decisions 3 and 6).
- The adapter is saved in `models/lora_v2m3/` (gitignored) with `scripts/build_lora_v2m3.sh` to rebuild it.
- Round 3 (branch `playground3`) also kept nothing; see [Round 3 summary](#round-3-summary). Both branches were merged into `main` on 2026-12-05 as documentation; neither changes `final` or `final_r2`.

## Round 3 summary

A third loop on branch `playground3` (2026-11-15, 14:20–16:25 of a 4-hour limit) started from the round-2 champion `final_r2`. It used the same split and keep rule as before (holdout ≥ champion + 0.003), with the latency cap relaxed to 3×. It tested the brief's two externally motivated ideas and its backup. **None was kept, and the champion stays `final_r2`.** Details: [Round 3](#round-3) below.

| | change | holdout | Δ holdout | w/o iota | better / worse | ms/query | |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| R3-E0 | `final_r2` (starting champion) | 0.3858 | | 0.3541 | | 2573 | champion |
| R3-B | TongSearch-QR-1.5B reasoned query as an extra BM25 list | 0.3875 | +0.0017 | +0.0019 | 49 / 46 | 5305 | rejected |
| R3-A | mxbai-embed-large-v1 rescoring of the fusion top 50 as an extra RRF list | 0.3881 | +0.0023 | +0.0025 | 58 / 34 | 2624 | rejected |
| R3-C | A + B | | | | | | skipped |
| R3-D | cross-encoder max-pooling over 256-token windows, top 100 | 0.3805 | −0.0053 | −0.0057 | 24 / 68 | 3801 | rejected |

- **Dev:** with nothing kept, the round-3 champion is `final_r2` itself. Re-run once on dev it reproduces byte for byte: **0.3771 (0.3520 without iota), Δ = 0 vs the starting champion, CI [0, 0].** No candidate was scored on dev.
- **This is a neutral/negative result, not a finding.** No change passed the holdout bar, so there is no dev CI that excludes zero. Two of the three ideas pointed the right way on holdout (+0.002 each, CIs well across zero) and the backup hurt.
- **Why the two borrowed ideas did not transfer:**
  - **TongSearch-QR (B):** the champion already fuses a Qwen2.5-1.5B rewrite (round 2). A second, longer LLM expansion added little, and it doubled latency (3.1 s of generation per query).
  - **mxbai (A):** under the 90-minute encoding limit only the fusion top 50 could be rescored (K 50). That leaves the top 200 sent to the cross-encoder unchanged, so mxbai could only nudge the interpolated fusion score. The other participant's gain came from replacing the first-stage retriever (recall), which this setup could not test.
- **Window max-pooling (D)** hurt. A likely reason, not checked: the cross-encoder was fine-tuned on document openings, and the maximum over later windows rewards the ones it over-scores.

## Round 2 summary

> **Merged into `main` on 2026-11-15, without replacing `final`.** The round-2 champion is kept as `final_r2` (`configs/final_r2.yaml`, runs `runs/{train,dev}/final_r2.trec`, the same ranking as `playground2_final`). It is not significantly better than `final` on dev (p = 0.27) and is 2.3× slower, so **`final` stays the main system**. Build the round-1 fine-tuned models with `scripts/build_finetuned_models.sh` and the Qwen rewrites with `scripts/build_rewrites.sh` first. Its leave-one-out ablation on dev is `results/ablation_final_r2.csv` ([below](#ablation-of-final_r2-dev-resultsablation_final_r2csv)).

A second loop on branch `playground2` (2026-11-14/15, about 6 h of active time) started from the round-1 champion `configs/final.yaml`. It used the same tune/holdout split of TRAIN and the same keep rule: holdout nDCG@10 ≥ champion + 0.003 at ≤ 2× the champion's latency. It ran **8 experiments; 3 were kept and 5 rejected.** It stopped after backlog items 1–5 and three own ideas, the last two rejected in a row. Details: [Round 2](#round-2) below.

**Round-2 champion: `playground2_final`** (= `configs/pg2_e6a.yaml`, now also `configs/playground2_final.yaml`). It is the round-1 champion with three changes:

1. **Fusion back to k 20 / w_dense 0.5** (R2-E3, undoing round-1 E5).
2. **Local LLM query rewriting** (R2-E4). Qwen2.5-1.5B-Instruct on MPS writes a ≤ 16-word search query for each post. BM25 and the dense model each retrieve with it, and both lists join the RRF at half weight.
3. **A second cross-encoder pass** (R2-E6a). The same fine-tuned MiniLM scores the top 200 again with the rewritten query, and the two z-scored logits are averaged.

| | holdout nDCG@10 | dev nDCG@10 | dev w/o iota | dev R@100 | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: |
| round-1 champion (`final`) | 0.3671 | 0.3679 | 0.3457 | 0.7397 | 1112 |
| **round-2 champion (`playground2_final`)** | **0.3858** | **0.3771** | 0.3520 | **0.7551** | 2607 |
| Δ | +0.0187 | **+0.0092** | +0.0063 | +0.0154 | 2.3× |

**The dev comparison** (scored once at the end, nothing changed afterwards; the round-1 run was regenerated and is byte-identical to the logged one): **+0.0092 macro nDCG@10, 95% CI [−0.006, +0.024]** (domain-stratified paired bootstrap, 10k), randomization p = 0.27. 158 dev queries improve, 150 get worse, 211 are unchanged. Without iota +0.0063, CI [−0.010, +0.022]. Law gains +0.104 (11 queries), politics +0.037 and genealogy +0.025. Cardano (−0.034), monero (−0.033), quant (−0.028) and bitcoin (−0.014) lose, and history (240 queries) is unchanged.

| kept | change | Δ holdout | Δ w/o iota | ms/query |
| --- | --- | ---: | ---: | ---: |
| R2-E3 | fusion reverted to k 20 / w_dense 0.5 (backlog 3) | +0.0052 | +0.0070 | 1111 |
| R2-E4 | local LLM query rewrite as extra first-stage lists (backlog 4) | +0.0039 | +0.0068 | 1523 |
| R2-E6a | second cross-encoder view with the rewritten query (own idea) | +0.0095 | +0.0039 | 2573 |

- **The round-2 gain is small and not significant on dev.** +0.009 is a third of round 1's dev gain (+0.028), and the CI includes 0. Holdout overstated it twice over (+0.019), as in round 1, after keeping the 3 best of 8 tries on the same 243 queries.
- **What helped is the LLM rewrite.** It is in both of the larger kept changes and its effect shows on dev in recall (R@100 +0.015). The fusion revert (R2-E3) is the third holdout swing of about ±0.006 between the same two settings across two rounds, which is noise.
- **The cross-encoder line of work did not continue round 1's gains.** A larger cross-encoder (MiniLM-L-12, R2-E1: −0.025 on holdout, −0.008 without iota, 1.9× latency), more negatives (R2-E2: −0.0085) and a cross-encoder trained on the rewrites (R2-E6b: −0.0013) were all rejected. With ~1,000 training queries the 6-layer model trained with the round-1 recipe is hard to beat.
- **The full bi-encoder fine-tune (R2-E5) improved the dense model but failed its gate.** Fair pool check: 0.2384 vs 0.2060 for round-1's query-only fine-tuning. The small-domain gate set for the 2.4 h re-encode failed on iota's single query, so the corpus was not re-encoded. This is the best candidate for a later round with more compute.
- **Cost: latency more than doubled** (1112 → 2607 ms per query on dev). Each kept step was ≤ 2× the champion at the time, as the rule requires, but together they add 0.46 s of LLM generation and a second 1 s cross-encoder pass. That buys +0.009 on dev, which is not significant. Whether that trade is worth it is a decision for the user; the loop applied the rule as written.
- **Memory on the 16 GB M4 shaped the round.** Claude Code stopped two L-12 training runs for low memory. After that, every training job released the MPS cache periodically and saved a resumable state, and the bi-encoder used gradient checkpointing (Round 2, decisions 7, 8 and 10).
- **Reuse:** `playground2_final` needs the round-1 fine-tuned models (`scripts/build_finetuned_models.sh`) and the cached Qwen rewrites for the split (`scripts/build_rewrites.sh`, about 9 min for train + 4 min for dev on an M4). The rewrites live in the gitignored `cache/llm_local/`.

## Round 1 summary

> **Merged into `main` on 2026-11-11.** The champion below is now the final system, `configs/final.yaml` (runs `runs/{train,dev}/final.trec`). The system the loop started from was renamed `final_v1` (`configs/final_v1.yaml`, `runs/{train,dev}/final_v1.trec`); the rest of this page uses the names from the loop, where "original `final`" means `final_v1` and `playground_final` means the new `final`. Build the two fine-tuned models first with `scripts/build_finetuned_models.sh`.


An autonomous loop on branch `playground` tried **15 changes** to the final system (then `configs/final.yaml`, now `configs/final_v1.yaml`). It tuned only on a fixed 80% "tune" part of TRAIN, judged only on the 20% "holdout" part, and kept a change only if holdout nDCG@10 rose by ≥ 0.003 at ≤ 2× latency. **5 were kept and 10 rejected.** The loop stopped after 4.5 h: every backlog item was done, and the last two ideas were tried after three rejections in a row.

**Final champion: `playground_final`** (= `configs/pg_e20.yaml`; now `configs/final.yaml`). Tuned BM25 + bge-small, now with a **fine-tuned query encoder** (frozen document vectors) → RRF (k 10, w_dense 0.4) → **MiniLM cross-encoder fine-tuned on train qrels with hard negatives, on 128-token queries**, top 200 → interpolation (a 0.35, z-score) → the unchanged temporal and near-duplicate stages. Same latency as before: ~1110 ms per query, 96% of it the cross-encoder.

| | holdout nDCG@10 | dev nDCG@10 | dev w/o iota | dev R@100 | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: |
| original `final` (now `final_v1`) | 0.3155 | 0.3403 | 0.3105 | 0.7436 | 1101 |
| **`playground_final`** (now `final`) | **0.3671** | **0.3679** | **0.3457** | 0.7397 | 1110 |
| Δ | +0.0516 | **+0.0276** | +0.0353 | −0.0039 | |

**The one dev comparison** (scored once at the end; nothing was changed afterwards): +0.0276 macro nDCG@10, 95% CI [+0.010, +0.046] (domain-stratified paired bootstrap, 10k). 226 dev queries improve, 123 get worse, 170 are unchanged. It is better in 9 of 13 domains: history +0.076 (240 queries), genealogy +0.076, workplace +0.100, quant +0.079, hsm +0.050. It is worse in law −0.062 (11 queries), iota −0.064 (3 queries), politics −0.020 and bitcoin −0.019. The original system was re-run through the pipeline and reproduces its logged 0.3403 exactly.

**What helped: fine-tuning, and nothing else clearly.**

| kept | change | Δ holdout | Δ w/o iota |
| --- | --- | ---: | ---: |
| E1 | fine-tune the MiniLM cross-encoder (hard negatives from the hybrid top 200) | +0.0237 | +0.0383 |
| E5 | re-tune fusion k / w_dense with the reranker on top | +0.0054 | −0.0068 |
| E8 | fine-tune only the bge-small query encoder against frozen doc vectors (own idea) | +0.0060 | +0.0065 |
| E3 | cross-encoder retrained on 128-token queries (more room for the document) | +0.0074 | +0.0093 |
| E20 | both fine-tuned models retrained on all of tune with fixed hyperparameters | +0.0092 | +0.0086 |

- **The cross-encoder fine-tuning (E1) is the main result.** The MS MARCO reranker was the weak link in `docs/RERANK.md` (alone far below the first stage). Trained on ~800 train queries for 15 minutes, it improves alone by +0.06 on tune_val and lifts the whole system by +0.024 on holdout.
- **E5 is probably noise.** Its holdout gain comes entirely from iota's 2 holdout queries; without iota it is negative, and E19 later found the opposite fusion setting on tune_val, which lost on holdout. It was kept because the rule was fixed in advance (decision 11).
- **Rejected:** per-domain interpolation weight (E2), three-way RRF (E4), rerank depth 300 (E12), re-tuned temporal/dedup (E9), query shortening (E7), a cross-encoder ensemble (E14), fusion re-tuned again (E19), e5-small-v2 as a third retriever (E6, which cannot be encoded within the 2 h cap) and 64-token queries (E16). Every "re-tune a few weights" idea was rejected: with 194–243 queries those tweaks sit inside the noise, and the big temporal grid (E9) overfit outright.
- **Holdout overstated the gain**: +0.052 on holdout vs +0.028 on dev. That is expected after picking the 5 best of 15 tries on the same 243 queries, and iota's 2 holdout queries swing the macro by up to ±0.015 by themselves (E5, E14).
- **Caveat for reuse:** the champion needs two fine-tuned models that live in the gitignored `cache/playground/` (~90 MB each); `scripts/build_finetuned_models.sh` rebuilds both (the exact commands are also at the top of `configs/pg_e20.yaml` and `configs/pg_e20_dense.yaml`). A test rebuild changed holdout nDCG@10 by −0.0004 (see Rebuild check), which is the expected run-to-run variation.

## Setup

- Branch `playground` from `main` (bd11165). `main` is never modified, nothing is pushed. After the loop, the branch was merged into `main` and deleted; its commits are in `main`'s history (`ceb0f4f`..`5189fe6`).
- **Split** (`configs/playground_split.json`, `python -m reteco.playground.common --make-split`): TRAIN only, stratified per domain, seed 13. Holdout = max(2, round(0.2 n)) queries per domain, the rest is tune: **968 tune / 243 holdout**. Dev is not used during the loop.
- **Champion** = `configs/final.yaml` (now `configs/final_v1.yaml`). Its holdout score is the baseline.
- **Harness** (`python -m reteco.playground.harness --config <yaml> --name <run>`): runs the full pipeline (`reteco.pipeline.run_pipeline`) on train and scores macro nDCG@10 over the 13 domains on the tune and holdout queries separately. First-stage lists are cached under `cache/playground/first/`.
- **Keep rule**: holdout nDCG@10 ≥ champion + 0.003 and latency ≤ 2 × champion. Parameters tuned on tune only; holdout only judges.
- Log: `results/playground.csv` (one row per experiment) and the table below.

## Experiments

In run order. "tune" is the tune part, or tune_val (194 queries) where a model trained on tune_train is involved (decision 8). Holdout = 243 queries, macro over 13 domains. Δ is against the champion at that time. Latency is ms per query for the whole pipeline (M4, MPS). All rows are in `results/playground.csv`.

| id | experiment | tune | holdout | Δ holdout | holdout w/o iota | ms/query | min | decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| E0 | baseline: `configs/final.yaml` (now `final_v1.yaml`) | 0.2957 | 0.3155 | | 0.2805 | 1100 | 15 | champion |
| E1 | fine-tuned MiniLM cross-encoder | 0.3306 (tv; was 0.2852) | **0.3392** | **+0.0237** | 0.3188 | 1113 | 46 | **KEPT** |
| E2 | per-domain interpolation weight | CV 0.2961 vs 0.2949 | 0.3349 | −0.0043 | 0.3142 | 1112 | 20 | rejected |
| E4 | three-way RRF instead of interpolation | 0.3333 (tv) | 0.3406 | +0.0014 | 0.3189 | 1111 | 25 | rejected |
| E12 | rerank depth 100 / 200 / 300 | d300 = d200 ± 0.001 | not scored | | | | 10 | rejected (tuning kept 200) |
| E9 | re-tune temporal + dedup on top | 0.3384 (tv) | 0.3324 | −0.0068 | 0.3115 | 1112 | 20 | rejected |
| E5 | re-tune fusion k / w_dense | 0.3336 (tv) | **0.3446** | **+0.0054** | 0.3121 | 1114 | 30 | **KEPT** (iota only, see below) |
| E8 | fine-tuned query encoder, frozen doc vectors | 0.3399 (tv) | **0.3505** | **+0.0060** | 0.3185 | 1120 | 55 | **KEPT** |
| E7 | extractive query shortening, first stage | full query best | not scored | | | | 25 | rejected (tuning kept full) |
| E3 | cross-encoder on 128-token queries (retrained) | 0.3443 (tv) | **0.3579** | **+0.0074** | 0.3279 | 1105 | 50 | **KEPT** |
| E14 | ensemble original + fine-tuned cross-encoder | 0.3410 (tv) | 0.3594 | +0.0015 | 0.3281 | ~2160 | 20 | rejected |
| E19 | re-tune fusion again after E8 | 0.3499 (tv) | 0.3511 | −0.0068 | 0.3220 | 1100 | 15 | rejected |
| E6 | e5-small-v2 as a third retriever (small domains) | small: 0.3361 vs 0.3276 | small: 0.3326 vs 0.3433 | −0.0107 (small) | | | 35 | rejected (cap) |
| E16 | cross-encoder on 64-token queries (retrained) | interp 0.3309 vs 0.3419 | not scored | | | | 45 | rejected (tuning kept 128) |
| E20 | retrain both fine-tuned models on all of tune | n/a | **0.3671** | **+0.0092** | 0.3365 | 1109 | 35 | **KEPT** (final champion) |

Total time in experiments: about 4.5 h (20:59–01:30), plus the dev runs.

### Notes per experiment

- **E1, fine-tuned cross-encoder (backlog 1).** The single big win. MS MARCO MiniLM alone was far below the first stage (`docs/RERANK.md`). Fine-tuned on 774 tune_train queries for one epoch, it scores 0.2461 alone on tune_val (was 0.1846) and the interpolated run 0.3304 (was 0.2881). Holdout +0.0237, 95% CI [+0.002, +0.050], 104 queries better / 33 worse. Without iota the gain is +0.038. Epoch 2 fit tune_train better (loss 1.23 vs 1.70) but was no better on tune_val (0.3302 vs 0.3304) and worse alone. Latency is unchanged: same architecture.
- **E2, per-domain a (backlog 2).** Shrinkage toward the global a was chosen by 5-fold CV inside the tuning set. On the original cross-encoder the CV preferred the global a outright (m = ∞: 0.2891 vs 0.2747 for unshrunk per-domain a). On E1 it picked a weak shrinkage (m = 10, CV +0.001), which lost 0.0043 on holdout. There aren't enough queries per domain to estimate a per-domain weight.
- **E4, three-way RRF (backlog 4).** Below linear interpolation at the interpolation stage on both tune (original CE: 0.2837 vs 0.2890) and tune_val (E1: 0.3272 vs 0.3304). After temporal and dedup it was slightly higher on tune_val, and +0.0014 on holdout: under the bar.
- **E12, depth.** Depth 300 tied depth 200 on tune_val (0.3309 vs 0.3304) at 1.5× latency; depth 100 lost 0.004. The tie rule from `docs/RERANK.md` keeps 200.
- **E9, re-tune temporal and dedup.** A large grid (thousands of temporal settings) on 194 queries: +0.008 in-sample, −0.007 on holdout (quant 0.314 → 0.214). The clearest overfitting case of the loop.
- **E5, fusion re-tuned with the reranker on top (backlog 5, fusion part).** Kept by the rule, but see decision 11: the whole gain is iota's 2 queries (+0.151), the other 12 domains lose 0.0068 on average, and more queries got worse (57) than better (39). E19 later re-tuned fusion on top of E8 and E3, chose the original k = 20 / w = 0.5, and lost 0.0068 on holdout. So both directions of this change "lose" on one set. My reading: fusion weights in this range are inside the noise of both sets. Sparse k1/b were not re-tuned: a per-domain grid needs new cross-encoder pairs for every setting, and the sparse tuning in `docs/SPARSE.md` was already done on all of train.
- **E8, query-encoder fine-tuning (own idea).** Only the query tower of bge-small is trained, against the frozen cached document vectors, so no corpus re-encoding (2.4 h) is needed and every hard negative is a precomputed vector. It took 3 min per epoch. First-stage hybrid nDCG@10 on tune_val went 0.2771 → 0.3020 (epoch 2); the full system on holdout +0.0060, +0.0065 without iota. Per query it is mixed (62 better / 68 worse): history (112 holdout queries) lost 0.026 while law (+0.077), workplace (+0.048) and monero (+0.034) gained.
- **E7, query shortening (backlog 7).** 34 variants, none better than the full post on tune_val, in nDCG@10 or in Recall@200. Keeping only the title and the first sentence costs about 0.07. Consistent with `docs/SPARSE.md`, where long queries with a large k1 worked best.
- **E3, cross-encoder input (backlog 3).** A 128-token query cap (the first ~100 words: title and opening) leaves ~380 tokens of each document instead of ~250. Retrained with the same recipe: CE alone on tune_val 0.2497 vs 0.2235, holdout +0.0074 (+0.0093 without iota). E16 tried 64 tokens: clearly worse on tune_val, so 128 is the sweet spot among those tried. Title-only and document-window variants were not run (decision 15).
- **E14, cross-encoder ensemble.** +0.0015 on holdout at ~2× latency.
- **E20, retrain on all of tune.** With epochs and weights fixed from E3/E8, the cross-encoder and query encoder were retrained on all 968 tune queries (25% more than tune_train). Holdout +0.0092 (73 better / 47 worse), with no tuning involved, so it is the cleanest of the later gains.
- **E6, second dense model (backlog 6).** e5-small-v2 encodes at 170 docs/s on this machine, so the full corpus would take 1.9 h, plus cross-encoder scoring and tuning: over the 2 h cap. On the 5 small domains (first stage only) it hurt holdout (0.3326 vs 0.3433). e5 alone scores 0.106 there vs 0.348 for bge with the fine-tuned query encoder. I checked the embeddings (fp16 matches fp32, mean pooling, no NaN): e5-small is just weak on long posts.

## Reproduce

```
source .venv-dense/bin/activate && export PYTHONPATH="$PWD/src"
python -m reteco.playground.harness --config configs/final_v1.yaml --name pg_champion0      # E0 on tune + holdout
# E20 models (= scripts/build_finetuned_models.sh; about 25 min on an M4)
python -m reteco.playground.finetune_ce --config configs/final_v1.yaml --name minilm_ft_q128_all \
    --epochs 2 --n-neg 7 --groups-per-step 4 --max-query-tokens 128 --train-on tune
python -m reteco.playground.finetune_qenc --name bge_q_all --epochs 2 --train-on tune
python -m reteco.playground.harness --config configs/pg_e20.yaml --name pg_e20 --parts holdout
python -m reteco.playground.compare runs/train/pg_e3.trec runs/train/pg_e20.trec          # paired holdout comparison
python -m reteco.pipeline --config configs/final.yaml --splits dev                       # the dev run (done once, as playground_final)
```

The models of the intermediate champions (E1, E3, E8) are rebuilt with the commands at the top of their configs. Scripts for every experiment, kept or rejected, are in `src/reteco/playground/`.

## Rebuild check (after the merge)

`scripts/build_finetuned_models.sh` was run once from scratch (31 min on the M4) to test whether the champion's models can be rebuilt. The canonical models were backed up first and restored afterwards. The rebuilt copies were scored under a separate path (`cache/playground/rebuild/`), because the cross-encoder score cache is keyed by model path. Holdout only; dev was not scored with the rebuilt models.

| | max abs weight diff vs canonical | holdout nDCG@10 | w/o iota |
| --- | ---: | ---: | ---: |
| canonical models (logged `playground_final` / `final`) | | 0.3671 | 0.3365 |
| rebuilt with the script | CE 3.4e-5, query encoder 7.7e-6 | 0.3667 | 0.3360 |
| Δ | | −0.0004, 95% CI [−0.0011, 0.0000] | −0.0004 |

- **The rebuild is not bit-identical.** MPS training is not deterministic even with a fixed seed. The query encoder's per-epoch tune_val scores matched the original log to four decimals.
- **The rebuild nearly matches.** 240 of 243 holdout queries score the same. The other three move slightly (1 better, 2 worse), a net loss in history (−0.002) and workplace (−0.003).
- **Expected run-to-run variation is therefore about ±0.001 nDCG@10.** That is a tenth of the +0.003 keep threshold and far below the measured gains.
- **The canonical models remain the reference.** With them restored, `configs/final.yaml` reproduces dev 0.3679, and `runs/dev/final.trec` is byte-identical to the logged run.

## Ablation of the final system (dev, `results/ablation_final.csv`)

Leave-one-out ablation of `final` (= `playground_final`), run after the loop with `python -m reteco.pipeline --config configs/final.yaml --ablation-only`. Each row changes one thing and keeps every other setting fixed, as in the `final_v1` ablation (`docs/RERANK.md` section 6, now `results/ablation_final_v1.csv`). The two last rows swap a fine-tuned model back to the original one. Scored once on dev; **nothing was changed because of it**.

| Removed | dev nDCG@10 | Δ vs final | Δ w/o iota | dev R@100 | ms/query | Δ in `final_v1` ablation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nothing (`final`) | 0.3679 | | (0.3457) | 0.7397 | 1115 | |
| sparse retrieval (dense only) | 0.3046 | −0.0633 | −0.0658 | 0.6035 | 1103 | −0.0321 |
| dense retrieval (sparse only) | 0.3502 | −0.0177 | −0.0160 | 0.7125 | 1113 | −0.0440 |
| cross-encoder (fusion → temporal → dedup) | 0.3171 | −0.0508 | −0.0535 | 0.7102 | 68 | −0.0140 |
| interpolation (cross-encoder score only) | 0.2651 | −0.1028 | −0.0837 | 0.7226 | 1111 | −0.0759 |
| temporal rescorer | 0.3685 | +0.0005 | +0.0006 | 0.7397 | 1111 | +0.0003 |
| query cleaning for the cross-encoder | 0.3617 | −0.0062 | −0.0067 | 0.7423 | 1153 | −0.0055 |
| near-duplicate demotion | 0.3617 | −0.0063 | −0.0067 | 0.7397 | 1088 | −0.0100 |
| cross-encoder fine-tuning (original ms-marco MiniLM, 128-token queries) | 0.3447 | −0.0232 | −0.0283 | 0.7424 | 1124 | |
| query-encoder fine-tuning (original bge-small, `dense_best`) | 0.3727 | **+0.0048** | +0.0021 | 0.7612 | 1109 | |

Paired comparisons with `final` for the two fine-tuning rows (domain-stratified bootstrap, 10k; randomization test):

- **The fine-tuned cross-encoder holds up on dev.** Swapping in the original loses 0.0232, 95% CI [−0.038, −0.009], p = 0.004 (without iota, CI [−0.044, −0.012]); 216 dev queries get worse and 99 better. It is the one playground change confirmed on its own on dev.
- **The fine-tuned query encoder does not.** The original bge-small query encoder scores +0.0048 *higher*, CI [−0.006, +0.016], p = 0.44 (without iota +0.0021, CI [−0.010, +0.014]); 151 queries better, 130 worse. The difference is within noise either way, but the holdout gains of E8 (+0.0060) and of its part in E20 do not carry over, and recall is lower with the fine-tuned encoder (R@100 0.7397 vs 0.7612). It stays in `final`: removing it now would be a choice made on dev.
- **The fine-tuned cross-encoder shifted the weight of the stages.** The cross-encoder is now worth +0.051 (was +0.014 in `final_v1`), but its score alone is still far below the combination (interpolation −0.103). Sparse retrieval matters more (−0.063 vs −0.032) and dense less (−0.018 vs −0.044), in line with E5's lower dense weight in the fusion (w_dense 0.4, k 10).
- **The other components behave as in `final_v1`.** Dedup (+0.006) and query cleaning (+0.006) help a little. Temporal is again the only component whose removal helps (+0.0005).
- Each variant is logged in `results/experiments.csv` as `final_no_*` dated 2026-11-14. The `final_v1` ablation used the same names before the rename (dated 2026-11-10).

## Decisions made

1. **At least 2 holdout queries per domain.** With round(0.2 n), iota (7 train queries) would have had one holdout query, which alone moves the macro by up to 1/13. It has 2 (so 2/7 instead of 1/7); every other domain is exactly round(0.2 n).
2. **The champion was tuned on all of train, including holdout.** Its holdout score (0.3155) is therefore slightly optimistic, while every challenger is tuned on tune only. This biases the loop toward rejecting. I did not re-tune the champion on tune, because the brief defines the champion as `configs/final.yaml` (now `final_v1.yaml`) as it is.
3. **Holdout without iota is reported next to the macro** as a diagnostic (iota has 2 holdout queries, and the champion scores 0.735 on them). Decisions use the macro, as the rule says.
4. **Order: E1 (fine-tuned cross-encoder) first.** It has the largest expected gain, and it changes the cross-encoder scores that E2–E5 build on. E2 and E4 were run once on the original cross-encoder while E1 was training (CPU only, cached scores); they are re-run on top of the champion when the champion changes.
5. **Playground runs are not written to `results/experiments.csv`.** They are scored on parts of train, which that file has no column for; they go to `results/playground.csv`. Only the two dev runs at the end are logged there. Playground run files (`runs/train/pg_*`) are gitignored.
6. **Latency** is the pipeline's measured total per query over the queries that were run (cross-encoder time from the measured per-call timings in the score cache, as in `docs/RERANK.md`).
7. **Temporal and dedup configs stay fixed** when an earlier stage changes. Re-tuning them on top is a separate experiment (E9).
8. **Models trained on tune are validated on a split of tune.** E1 and E8 train on `tune_train` (80% of tune per domain, seed 13, `reteco.playground.common.subsplit_tune`) and choose the epoch and interpolation weight on `tune_val` (the other 20%, 194 queries). After E1, every parameter that depends on the cross-encoder's scores is tuned on tune_val only, because its scores on tune_train are in-sample. For E1, E4, E5, E8 and later the "tune" column is the tune_val score.
9. **E1 fine-tuning hyperparameters were fixed a priori, not tuned**: softmax cross-entropy over 1 positive + 7 hard negatives, lr 2e-5 with 10% warmup and linear decay, 4 groups (32 pairs) per step, 2 epochs, fp32 on MPS. 7 negatives instead of 15 to keep an epoch near 15 minutes. Negatives within word 5-gram Jaccard ≥ 0.6 of a positive (or identical text) were dropped (304 of them), so unjudged copies of gold documents are not trained as negatives.
10. **When tuning selects the champion's own setting, holdout is not scored** (E7, E12). There is no change to judge, and scoring it anyway would only invite choosing by holdout.
11. **E5 was kept although its gain is all iota.** Holdout +0.0054 passes the rule, but without iota it is −0.0068 and 57 holdout queries got worse vs 39 better. Decision 3 fixed the macro as the criterion before any result, and overriding it after seeing a result would make the rule selective, so it was kept and flagged. It is the weakest of the kept changes.
12. **Rejected experiments are reverted in the system code** (pipeline hooks for per-domain a, RRF3 and query shortening were removed), but their playground scripts stay under `src/reteco/playground/` as a record, and their configs are moved to `cache/playground/configs/` (not committed).
13. **Fine-tuned models live in `cache/playground/` (gitignored, ~90 MB each)**. The configs that use them name the exact command that rebuilds them.
14. **Latency on a subset of queries.** When only holdout is run, first-stage and fusion time (computed for all train queries) is rescaled to the queries run. Latencies printed during tune_val grids are not comparable: tune_val pairs were partly scored while a training job shared the GPU, and incremental scoring of a few new pairs per call inflates per-pair time. Kept/rejected decisions use holdout runs only.
15. **Backlog 3 was narrowed to query length.** With a fine-tuned cross-encoder, an input variant is only a fair test after retraining (~30 min plus scoring). I ran the variant with a clear mechanism (128 tokens, more room for the document) and its continuation (64), not title-only or alternative document windows.
16. **Order of the remaining backlog.** Done roughly by expected gain per hour: E1 → cheap tuning of interpolation (E2, E4, E12, E9) → fusion (E5) → own idea E8 → E7 → E3 → E14, E19 → E6 → E16 → E20. Two of my own ideas (E8, query-encoder fine-tuning; E3's retrain approach) gave real gains; the cheap re-tuning ideas did not.
17. **Continuing past 3 rejections in a row.** After E14, E19 and E6 were rejected I still had two ideas built on the only mechanism that had worked (fine-tuning): E16 (shorter query) and E20 (retrain on all of tune). I ran those and then stopped, at about 4.5 h of the 10 h budget.
18. **E20 fixes every hyperparameter in advance** (epochs, a, norm, query length from E3/E8) because training on all of tune leaves no tune-internal validation set. It is judged on holdout like everything else.
19. **Concurrent GPU jobs.** Two training jobs at once on the 16 GB M4 pushed the machine into swap (12.7 GB) and slowed both several-fold. After that, trainings ran one at a time.
20. **Commits follow the project rules**: short plain messages, no AI attribution or Co-Authored-By lines, nothing pushed, `main` untouched.

## Round 2

A second autonomous loop on branch `playground2` (from `main` at `da11bd9`), starting from the round-1 champion `configs/final.yaml`. Same split (`configs/playground_split.json`: 968 tune / 243 holdout), same harness and the same keep rule: holdout nDCG@10 ≥ champion + 0.003 and latency ≤ 2 × champion. Models are trained on tune (tune_train / tune_val where a validation set is needed), hyperparameters are fixed in advance where possible, dev is not touched until the end, and nothing is pushed. Experiments are logged in `results/playground.csv` with ids `R2-E<n>`, where `<n>` is the backlog item (0 = baseline). Configs are `configs/pg2_*.yaml`; run files are `runs/train/pg2_*.trec` (not committed).

### Experiments

| id | experiment | tune | holdout | Δ holdout | holdout w/o iota | ms/query | decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| R2-E0 | baseline: `configs/final.yaml` (round-1 champion) | 0.4322 (in-sample) | 0.3671 | | 0.3365 | 1112 | champion |
| R2-E3 | fusion reverted to round-1's original (k 20, w_dense 0.5), i.e. without E5 | n/a | **0.3723** | **+0.0052** | 0.3434 | 1111 | **KEPT** (simpler setting) |
| R2-E1 | MiniLM-L-12 cross-encoder, round-1 recipe | n/a | 0.3473 | −0.0250 | 0.3356 | 2084 | rejected |
| R2-E2 | cross-encoder with 15 hard negatives (was 7) | n/a | 0.3638 | −0.0085 | 0.3342 | 1087 | rejected |
| R2-E4 | local LLM query rewrite (Qwen2.5-1.5B), extra BM25 + dense lists in the RRF | first stage 0.3934 (was 0.3819) | **0.3762** | **+0.0039** | 0.3503 | 1523 | **KEPT** |
| R2-E5 | full bge-small bi-encoder fine-tuned (both towers) | small-domain gate: hybrid 0.2930 vs 0.3475 | not scored | | | | rejected (gate) |
| R2-E6a | second cross-encoder pass with the LLM-rewritten query, z-scored logits averaged (own idea) | n/a | **0.3858** | **+0.0095** | 0.3541 | 2573 | **KEPT** (flagged; final champion) |
| R2-E6b | second view scored by a cross-encoder fine-tuned on the rewrites (own idea) | n/a | 0.3845 | −0.0013 | 0.3553 | 2566 | rejected |
| R2-E6c | HyDE lists added to the first stage of R2-E6a (own idea) | first stage 0.3824 (was 0.3934) | not scored | | | ~3470 | rejected (tune) |

### Notes per experiment

- **R2-E0, baseline.** `configs/final.yaml` reproduces round-1 E20 exactly on holdout (0.3671). Its tune score is in-sample: both fine-tuned models were trained on tune. Latency 1112 ms/query on the holdout run, so the latency cap is 2223 ms.
- **R2-E3, revert E5 (backlog 3).** No tuning: the champion with fusion set back to k 20 / w_dense 0.5. Holdout 0.3723 vs 0.3671, so the champion *with* E5 is 0.0052 worse rather than ≥ 0.003 better, and the simpler original setting is preferred (it also passes the keep rule by itself). Paired: CI [−0.017, +0.027], 56 better / 50 worse. workplace (+0.169 over 5 queries) carries most of it. Together with round 1 (E5 +0.0054, E19 −0.0068) this is the third holdout swing of ±0.005–0.007 from the same two fusion settings: they are within noise, and the original is kept for being the setting chosen on all of train before the playground.
- **R2-E1, MiniLM-L-12 (backlog 1).** Latency probe first (30 holdout queries, top 200, two rounds): the L-12 cross-encoder takes 2080–2165 ms per query vs 1029–1098 for L-6, so the whole pipeline would be about 2170 ms, 1.95× the champion, just under the cap. Recipe fixed in advance as E20's (all of tune, epoch 1 of a 2-epoch schedule, 7 hard negatives from `final_v1`'s first stage, 4 groups per step, 128-token queries, a 0.35 z-score), with gradient accumulation because 32 pairs × 512 tokens did not fit in MPS memory. Holdout **0.3473, −0.0250** (CI [−0.051, +0.003], 74 better / 64 worse) at 2084 ms per query (1.88×). Half of the loss is iota (−0.230 over its 2 queries), but without iota it is still −0.0079: law (+0.060), politics (+0.028) and history (+0.017) gain, workplace (−0.112), cardano (−0.036), genealogy (−0.034) and monero (−0.029) lose. Its training loss was lower than L-6's under the same recipe (epoch-1 mean 1.528 vs 1.609), so the extra capacity fits tune better without ranking holdout better. With ~1 000 training queries the 6-layer model is enough. Rejected. It took three training attempts (decision 7).
- **R2-E2, 15 negatives (backlog 2).** L-6 retrained with 15 hard negatives per positive (16 documents per group), all else as E20. Holdout **0.3638, −0.0085** (CI [−0.029, +0.009]), −0.0092 without iota. Per query it looks better (66 better / 37 worse; history +0.021 over 112 queries, cardano +0.029), but the small domains lose (workplace −0.090 on 5 queries, law −0.030, quant −0.025) and the macro decides. Rejected. As with E14 in round 1, a different training signal for the same 6-layer model mostly reshuffles which queries win.
- **R2-E4, local LLM query rewriting (backlog 4).** Qwen2.5-1.5B-Instruct runs locally on MPS in fp16 (greedy, batches of 16, no API). Each post is cleaned like `sparse_best` and cut to 384 tokens. It is rewritten twice: into a short search query (≤ 16 words) and, separately, into a HyDE passage of ~80 words. Outputs are cached in `cache/llm_local/`. Generation cost was measured first: 0.41 s per query for the short query and 0.89 s for HyDE, so all 1,730 train + dev queries take about 12 + 26 min with the 1.5B model, far under the 3 h limit. Each rewrite is run through BM25 (`sparse_best` parameters) and the dense model (the query rewrite through the fine-tuned query encoder, the HyDE passage through the document encoder), and the two lists join the RRF with half the weight of their original counterpart (fixed in advance). Generation time counts as latency. Query + HyDE together would add ~1.3 s and break the 2× cap, so one variant was chosen on **tune** by first-stage nDCG@10 (fixed in advance). Query rewrite 0.3934 and HyDE 0.3800, vs 0.3819 without; HyDE had the better Recall@200 (0.8414 vs 0.8319 vs 0.8266). The query variant was judged on holdout: **0.3762, +0.0039** (+0.0068 without iota; CI [−0.008, +0.018], 54 better / 44 worse) at 1523 ms per query (1.37×). Kept. It passes the bar narrowly and the CI includes 0, so it is a modest gain, but it is the first non-fine-tuning change in two rounds to pass. Example rewrite: a long post about Brexit and EU case law becomes "How has Brexit impacted existing EU court precedents affecting UK law?".
- **R2-E5, full bi-encoder fine-tuning (backlog 5).** Both towers of bge-small trained on tune_train (`src/reteco/playground/finetune_bienc.py`). InfoNCE over the positive, 7 hard negatives from the champion's first stage (fusion top 200 of `pg2_e3`, near-copies of gold dropped as in E1) and in-batch negatives; tau 0.02, lr 2e-5, 4 queries per step, documents cut to 256 tokens in training, 1 epoch. All fixed in advance. 17 min with gradient checkpointing (decision 10). Validated against round-1 E8's query encoder, which was also trained on tune_train only. The champion's own query encoder was trained on all of tune, so it is in-sample on tune_val (0.3539 below) and is not a fair reference.
  - *Pool check*, all 194 tune_val queries, dense-only re-ranking of the fusion top 200: base bge-small 0.1971 (identical with cached and freshly encoded document vectors, so the check itself is sound), E8 0.2060, **full bi-encoder 0.2384**.
  - *Small-domain gate* (the brief's condition for the 2.4 h re-encode; criterion fixed before the result: hybrid nDCG@10 gain ≥ +0.01 on the small domains' tune_val, 19 queries): the 5 small corpora were re-encoded (162k documents, 17 min). Hybrid **0.2930 vs 0.3475**: iota's one tune_val query falls from 0.469 to 0.167. Without iota +0.0075, still under +0.01. Dense-only +0.0055, R@100 +0.037.
  - The gate was not passed, so the full corpus was not re-encoded and holdout was not scored. Rejected. The dense model itself did get better (pool +0.032, recall up), so this is the item most likely to pay off with more compute: the full re-encode, and training on all of tune as E20 did.
- **R2-E6a, second cross-encoder view (own idea, backlog 6).** The cross-encoder reads only the first 128 tokens of a post (title and opening, E3), and the LLM's short query (R2-E4) states the question in one line. The same fine-tuned MiniLM scores the top 200 a second time with the short query as the query. The two logits are z-scored per query and averaged with equal weight, then the unchanged interpolation follows. No training, nothing tuned. Holdout **0.3858, +0.0095** (+0.0039 without iota), at 2573 ms per query (1.69×). Kept by the rule, but **flagged** like round-1 E5: more holdout queries got worse than better (60 better / 69 worse, CI [−0.005, +0.026]), iota's 2 queries (+0.078) are about two-thirds of the macro gain, and the rest comes from cardano (+0.049) and economics (+0.038). Without iota it still clears +0.003, so the rule's criterion was met on both views. It adds a second full cross-encoder pass, so the system is now 2.3× the round-1 champion's latency (each step was ≤ 2× the champion at the time).
- **R2-E6b, a cross-encoder trained on the rewrites (own idea).** In R2-E6a the second view gives the cross-encoder a query format it never saw in training. A MiniLM trained with the E20 recipe on the rewritten queries (`finetune_ce.py --query-rewrite`, 15 min) replaced it in the second view. Holdout **0.3845, −0.0013** (+0.0012 without iota): 61 better / 42 worse, but cardano −0.061 and genealogy −0.028 against quant +0.058 and history +0.027. Rejected.
- **R2-E6c, HyDE lists on top (own idea).** HyDE had the best Recall@200 in R2-E4 and had been left out only because of latency at the time. With the cap now 2 × 2573 ms, both HyDE lists were added to R2-E6a's first stage at weight 0.25 each. Rule fixed in advance: holdout only if first-stage tune nDCG@10 does not drop. It dropped (0.3824 vs 0.3934) while recall rose (R@200 0.8450 vs 0.8319), so it was rejected without a holdout run.

### Decisions made

1. **Backlog order from the round-1 dev ablation.** The ablation of the round-1 champion (above, `results/ablation_final.csv`) showed that the fine-tuned cross-encoder's gain held up on dev while the fine-tuned query encoder's did not, so the backlog starts with the cross-encoder line of work. Dev results were used only to order the backlog, never for a keep/reject decision; the keep rule on holdout is unchanged.
2. **Backlog item 3 was run first.** It needs no training (about 5 minutes) and decides the fusion setting that items 1 and 2 are judged on, so running it first avoids judging the cross-encoder variants under two fusion settings.
3. **R2-E3's rule.** The brief's rule for item 3 (prefer the original setting unless the champion with E5 is better by ≥ 0.003) and the keep rule point the same way here, so no conflict arose.
4. **Hyperparameters fixed in advance for the cross-encoder items.** R2-E1 and R2-E2 use E20's recipe unchanged (training on all of tune, epoch 1 of a 2-epoch schedule, interpolation a 0.35 z-score) and change one thing each, the base model or the number of negatives. Nothing is selected on tune_val, since round 1 showed that small re-tunes are noise.
5. **Gradient accumulation for L-12.** The first L-12 smoke test ran out of MPS memory at 4 groups × 8 pairs × 512 tokens in fp32. `finetune_ce.py --micro-groups` splits a step into smaller forward passes and sums the loss over the step's groups, so the update is the same as one pass over 4 groups.
6. **Budget clock.** The 12 h budget counts active time. While a question to the user was open (17:21–00:03) the loop was blocked and that time is not counted.
7. **L-12 needed three training attempts; ~3.3 h of wall time, over the 3 h cap.** (a) The smoke test (100 steps on small domains) worked but hung on interpreter exit for 25 min and was killed. (b) The full run with 2 groups per forward pass was stopped by Claude Code at step ~110 because the machine was critically low on memory (swap 10.7 of 12 GB). On the user's instruction it was retried with 1 group (8 pairs) per forward pass and the in-memory document texts cut to the 4,000 characters training reads. (c) That run was stopped again at step ~800 of 874, before its checkpoint. The cause was PyTorch's MPS cache: wired memory grew to ~11 GB with variable input shapes and fell to 2.4 GB once the job stopped. (d) On the user's instruction the third run released the MPS cache every 50 steps and saved a resumable state every 200 steps (`finetune_ce.py --resume-every`). Wired memory stayed at 4–5 GB and epoch 1 was saved at 00:39. The user set a deadline of 01:15 for that checkpoint, with the instruction to reject L-12 as over the time cap if it was missed. It was met, so L-12 was judged on holdout and rejected on the score. These fixes (cache release, resumable state) are used for every later training job.
8. **R2-E2 memory handling.** The first R2-E2 launch (2 groups = 32 pairs per forward pass) reached 11.3 GB of wired memory by step 100, the level at which the L-12 runs were stopped. I stopped it myself and restarted with 1 group (16 pairs) per forward pass. At step 200 I resumed from the saved state with the MPS cache released every 10 steps instead of 50 (`--cache-every`). Neither change alters the update. It finished without a memory stop; wired memory moved between 3 and 8 GB.
9. **R2-E4 choices fixed before scoring.** The 1.5B model was kept because generation time was far under the 3 h limit. Rewrite-list weights are half of the original lists' (not tuned). The variant was chosen by first-stage nDCG@10 on tune, not by holdout, and HyDE was not scored on holdout. LLM latency is the batch wall time spread over its 16 queries, like the other batched first-stage parts; a single query generated alone would take longer (~1 s for the short query at 35 tokens/s).
10. **R2-E5 memory and reference.** The first bi-encoder run reached 10.3 GB of wired memory (swap 9.7 of 10 GB) by step 50. Trimming the in-memory documents and releasing the MPS cache every step did not help, because these are real activations (32 documents × 256 tokens + 4 queries × 512 tokens). Gradient checkpointing (same gradients) brought it down to 4.1 GB at 1.45 s per step. In validation the first reference was the champion's dense model, which is in-sample on tune_val. Round-1 E8's tune_train query encoder was used instead, and base bge-small was scored through both paths as a check.
11. **R2-E5 gate: small domains, as in the brief.** The pool check over all domains was positive, but the brief makes the small-domain tune_val gain the condition for the re-encode, so that decided. The small-domain gate is dominated by iota's single tune_val query. That is a weak test, but it was the test set in advance, and a 2.4 h re-encode on the strength of a positive pool check alone would also have overrun the item's 3 h cap.
12. **Latency is judged step by step, as the rule says.** Each kept step was ≤ 2× the champion at the time (R2-E4 1.37×, R2-E6a 1.69×), but together they take the system from 1112 to 2573 ms per query, 2.3× the round-1 champion. The rule was applied as written; the cumulative cost is reported in the summary.
13. **Stopping after R2-E6c (two rejections in a row, not three).** The ideas left were weaker than those tried. A seed ensemble of cross-encoders would need a second random seed (the project fixes seed 13). Another full cross-encoder pass would raise latency again for an effect like R2-E6a's. Re-weighting fusion or interpolation was shown to be noise in round 1 and in R2-E3. The full bi-encoder re-encode was ruled out by its own gate. Stopping at about 6 h of active time left the budget for the dev runs.
14. **The dev comparison.** `configs/playground2_final.yaml` (= `pg2_e6a.yaml` under a final name) was run on dev once and logged in `results/experiments.csv` as `playground2_final`. Dev query rewrites were generated first (system input only, no labels). The round-1 champion was re-run on dev without logging (it was logged in round 1) to confirm that it reproduces. `runs/dev/final.trec` came out byte-identical. The comparison uses `python -m reteco.playground.dev_compare`: domain-stratified paired bootstrap and paired randomization test, 10k each, seed 13. Nothing was changed after it.

### Resume point

Branch `playground2`. **Round 2 is finished.** Champion: **R2-E6a** (`configs/pg2_e6a.yaml` = `configs/playground2_final.yaml`, holdout 0.3858, dev 0.3771, 2607 ms/query on dev). Dev rewrites are generated (`cache/llm_local/`). All experiments are logged above; nothing is pending.

### Reproduce (round 2)

```
source .venv-dense/bin/activate && export PYTHONPATH="$PWD/src"
scripts/build_finetuned_models.sh                                                   # round-1 models, if missing
python -m reteco.playground.llm_rewrite --mode query --splits train dev             # Qwen2.5-1.5B rewrites, ~13 min
python -m reteco.playground.harness --config configs/pg2_e6a.yaml --name pg2_e6a --parts holdout
python -m reteco.pipeline --config configs/playground2_final.yaml --splits dev      # the dev run (done once)
python -m reteco.playground.dev_compare runs/dev/final.trec runs/dev/playground2_final.trec
```

The rejected experiments' models are rebuilt with the commands at the top of their configs (`configs/pg2_e1.yaml`, `pg2_e2.yaml`, `pg2_e5_dense.yaml`, `pg2_e6b.yaml`). Their scripts stay in `src/reteco/playground/`.

### Ablation of final_r2 (dev, `results/ablation_final_r2.csv`)

Run after the merge with `python -m reteco.pipeline --config configs/final_r2.yaml --ablation`. Each row turns one component off with everything else fixed. It is a description of the system on dev; nothing was changed because of it.

| removed | dev nDCG@10 | Δ vs full | w/o iota | R@100 | ms/query | Δ in `final`'s ablation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nothing (`final_r2`) | 0.3771 | | 0.3520 | 0.7551 | 2606 | |
| sparse retrieval | 0.3348 | −0.0423 | 0.3092 | 0.6297 | 2613 | −0.0633 |
| dense retrieval | 0.3588 | −0.0183 | 0.3413 | 0.7140 | 2624 | −0.0177 |
| cross-encoder (both views) | 0.3358 | −0.0413 | 0.3151 | 0.7340 | 523 | −0.0508 |
| score interpolation | 0.3119 | −0.0652 | 0.3009 | 0.7194 | 2605 | −0.1028 |
| temporal rescorer | 0.3801 | +0.0029 | 0.3519 | 0.7551 | 2603 | +0.0005 |
| query cleaning for the cross-encoder | 0.3772 | +0.0001 | 0.3487 | 0.7606 | 2668 | −0.0062 |
| near-duplicate demotion | 0.3715 | −0.0056 | 0.3459 | 0.7551 | 2584 | −0.0063 |
| cross-encoder fine-tuning | 0.3573 | −0.0198 | 0.3311 | 0.7520 | 2646 | −0.0232 |
| query-encoder fine-tuning | 0.3768 | −0.0003 | 0.3520 | 0.7720 | 2603 | +0.0048 |
| **LLM-rewrite first-stage lists** | 0.3731 | −0.0040 | 0.3509 | 0.7472 | 2152 | (new) |
| **second cross-encoder view (rewritten query)** | 0.3700 | −0.0071 | 0.3495 | 0.7522 | 1573 | (new) |

- **Both round-2 additions hold up on dev, but they are small.** Removing the second cross-encoder view costs −0.007 and removing the rewrite lists −0.004; without iota only −0.0025 and −0.0011. That matches the round-2 comparison with `final` (+0.009, not significant).
- **The fine-tuned cross-encoder is still the largest learned gain** (−0.020 without it). The fine-tuned query encoder again adds nothing on dev (−0.0003, and R@100 is higher without it).
- **Two components no longer help on dev:** the temporal rescorer (+0.003 without it) and query cleaning for the cross-encoder (+0.0001). Both are single dev numbers inside the noise, and the system was not changed.
- Latency: the LLM generation is 0.46 s and the second cross-encoder pass 1.03 s of the 2.6 s per query.

## Round 3

A third loop on branch `playground3` (from `main` at `605ca20`, 2026-11-15, hard limit 4 h: 14:20–18:20), starting from the round-2 champion `configs/final_r2.yaml` (= `pg2_e6a`). Same split, harness and keep rule as rounds 1–2 (holdout nDCG@10 ≥ champion + 0.003), except that **the latency cap is relaxed to 3 × the starting champion** (3 × 2573 = 7719 ms per query on the holdout), since the official evaluation is not timed. Hyperparameters are fixed in advance; dev is scored once at the end. Ids `R3-<letter>` follow the brief: A = large-encoder rescoring of the candidate pool (mxbai-embed-large-v1), B = trained query reasoner for BM25 (TongSearch-QR-1.5B), C = A + B, D = backup (cross-encoder max-pooling over document windows). Configs `configs/pg3_*.yaml`.

### Experiments

| id | experiment | holdout | Δ holdout | holdout w/o iota | ms/query | decision |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| R3-E0 | baseline: `configs/final_r2.yaml` (round-2 champion) | 0.3858 | | 0.3541 | 2573 | champion |
| R3-B | TongSearch-QR-1.5B reasoned query as an extra BM25 list (w 0.5) | 0.3875 | +0.0017 | 0.3560 | 5305 | rejected |
| R3-A | mxbai-embed-large-v1 cosine over the fusion top 50 as an extra RRF list (w 0.5) | 0.3881 | +0.0023 | 0.3566 | 2624 | rejected |
| R3-C | A + B together | not run | | | | skipped (A and B rejected) |
| R3-D | backup: cross-encoder max-pooling over document windows, top 100 | 0.3805 | −0.0053 | 0.3484 | 3801 | rejected |

### Notes per experiment

- **R3-E0** reproduces R2-E6a exactly (0.3858, 2573 ms per query), so the 3× latency cap is 7719 ms.
- **R3-B (rejected, +0.0017).** TongSearch-QR-1.5B is on Hugging Face (`TongSearch/TongSearch-QR-1.5B`, a GRPO-trained Qwen2.5-1.5B-Instruct). Its model card gives no prompt, so the prompt is the one in the authors' repository (`scripts/evaluation/question_rewriting.py`, no-think mode, no system prompt), and, as in their BM25 evaluation, the whole output is the query. A timing run on 32 queries gave 2.45 s per query at the full 500 new tokens (about 380 words of output), so all 1,730 would take about 71 min, under the 90-min limit, and the output was not capped. The full run took 79 min (2.74 s per query). The reasoned query goes through BM25 with the `sparse_best` parameters and joins the champion's RRF as a fifth list at w 0.5, the weight of the original sparse list. Holdout: 0.3875, +0.0017 (no iota +0.0019; CI [−0.013, +0.018]; 49 better, 46 worse). Economics (+0.058), quant (+0.060) and politics (+0.032) gain, workplace (−0.085) and genealogy (−0.027) lose. Latency 5305 ms (2.06×, within the 3× cap), almost all of it generation. The champion already fuses one LLM rewrite (R2-E4), which probably takes most of what a second expansion can add.
- **R3-A (rejected, +0.0023).** mxbai-embed-large-v1 encoded the holdout queries' fusion top-50 pool (11,355 new documents in 14 min, 13.6 per second) and all 1,730 queries. Its cosine over each query's fusion top 50 joined the RRF at w 0.5 (= w_dense). Holdout: 0.3881, +0.0023 (no iota +0.0025; CI [−0.007, +0.013]). The direction is consistent (58 queries better, 34 worse; cardano +0.034, hsm +0.032, economics +0.021, history +0.015), but workplace loses 0.069 on its 5 queries and the total stays under +0.003. Latency +50 ms (query encoding). **Why the effect is small:** the new list only reorders documents inside the fusion top 50, so the top 200 that the cross-encoder scores is the same set as before and both cross-encoder passes give the same scores. A changes only the fusion score that is interpolated with them (a 0.35). The participant's gain came from replacing the dense retriever, which changes recall; with K 50 under the 90-minute limit this experiment cannot do that. The real test would be mxbai as a first-stage retriever over the full corpus, which the brief ruled out for time.
- **R3-C** was not run: the brief tests A + B only if both are kept.
- **R3-D (rejected, −0.0053).** Both cross-encoder passes (original and rewritten query) scored each document in the fusion top 100 as up to 3 windows of 256 tokens with stride 192 (cut on the cross-encoder tokenizer's offsets within the first 4,000 characters; 1.85 windows per document on average), keeping the maximum logit. Ranks 100–200 kept their single-pass score. Holdout: 0.3805, −0.0053 (no iota −0.0057; CI [−0.017, +0.005]; 24 queries better, 68 worse). Bitcoin (−0.022), history (−0.015) and workplace (−0.041) lose. Latency 3801 ms (1.48×). A likely reason, not checked: the cross-encoder was fine-tuned on the opening 512 tokens of documents, so its scores on later, shorter windows are less reliable, and taking the maximum rewards any window it over-scores.

### Decisions made

1. **mxbai pooling: CLS, not mean.** The brief asked for "mean pooling as its model card specifies", but the model card and the checkpoint's `1_Pooling/config.json` specify CLS pooling ("works really well with cls pooling (default) but also with mean pooling"). Following the model card, R3-A uses CLS.
2. **TongSearch-QR prompt and decoding.** The prompt and the use of the raw output as the BM25 query come from the authors' repository, since the model card has none. Their evaluation samples (temperature 0.7, top-p 0.8, 500 tokens); here decoding is greedy with the same 500-token limit, so that the rewrites are reproducible. The post is cleaned and cut to 384 tokens, as for the round-2 rewrites.
3. **B before A.** B's smoke test (timing 32 queries, 1.5 min) was faster than A's (A first needs the dev first stage and the pool union), so B ran first, as the brief's order rule asks. GPU jobs ran one at a time.
4. **Caveat on B:** TongSearch-QR was trained on questions sampled from StackExchange (H4 stack-exchange-preferences), which may overlap with RETECO's posts. This does not break the project's leakage rules (no RETECO labels or dev data are used) but would favour B, which was rejected anyway.
5. **K = 50 for R3-A.** Throughput on 500 random pool documents: 13.6 documents per second (fp16, MPS, 512 tokens). The union of the champion's fusion top K over all 1,730 train and dev queries is 64,532 documents at K 50, 111,259 at K 100 and 182,174 at K 200, i.e. about 79, 136 and 223 minutes. Only K 50 fits the 90-minute limit.
6. **Holdout pool first.** A document's embedding does not depend on which query's pool it came from, so the holdout queries' pool (11,448 documents, about 14 min) was encoded first and A judged on it. The dev pool is encoded only if A is kept, which is needed for the dev comparison anyway. The tune pool is never used, since A has nothing to tune. This changes no score; it frees time for D or C under the 4-hour limit.
7. **C skipped, D run.** A and B were both rejected, so C (A + B) was not run, as the brief specifies, and the backup D was tried. D's settings (256-token windows, stride 192, at most 3, top 100) come from the brief. Two choices were made in advance: windowing applies to both cross-encoder passes, since they are one scoring function, and ranks 100–200 keep their single-pass score, since the brief limits windows to the top 100.
8. **Stopping.** The brief's list (A, B, C if both kept, D if both failed) was done at 16:14, after 1 h 54 min of the 4-hour limit, with three rejections and no kept change. No further ideas were tried: the brief defines the round's experiments, and round 1 showed small re-tunes are noise.
9. **Dev comparison.** Nothing was kept, so the round-3 champion is the starting champion `final_r2`, and the dev comparison is one system against itself. `final_r2` was re-run on dev once: the run file is byte-identical to the committed one (0.3771; 0.3520 without iota), so Δ = 0 with CI [0, 0]. The rejected candidates were not scored on dev.

### Resume point

Branch `playground3`. **Round 3 is finished** (14:20–16:25). No change was kept; the champion is still `final_r2` (holdout 0.3858, dev 0.3771). Rejected: R3-B (+0.0017), R3-A (+0.0023), R3-D (−0.0053); R3-C skipped. Caches: TongSearch-QR rewrites for train + dev in `cache/playground3/qr/`, mxbai embeddings of the holdout pool and all queries in `cache/playground3/mxbai/`.

### Reproduce (round 3)

```
source .venv-dense/bin/activate && export PYTHONPATH="$PWD/src"
python -m reteco.playground.harness --config configs/final_r2.yaml --name pg3_e0 --parts holdout       # R3-E0
python -m reteco.playground.llm_rewrite --model TongSearch/TongSearch-QR-1.5B --mode qr --splits train dev \
    --cache-dir cache/playground3/qr                                                                   # ~80 min
python -m reteco.playground.harness --config configs/pg3_b.yaml --name pg3_b --parts holdout           # R3-B
python -m reteco.playground.mxbai --bench 500                                                          # throughput
python -m reteco.playground.mxbai --k 50 --only holdout                                                # ~15 min
python -m reteco.playground.harness --config configs/pg3_a.yaml --name pg3_a --parts holdout           # R3-A
python -m reteco.playground.harness --config configs/pg3_d.yaml --name pg3_d --parts holdout           # R3-D
python -m reteco.playground.compare runs/train/pg3_e0.trec runs/train/pg3_b.trec                       # paired CI
```

## Round 4

A fourth loop on branch `playground4` (from `main` at `605ca20`, 2026-11-15 from 20:07, hard limit 4 h), starting from the champion `configs/final_r2.yaml` (holdout 0.3858, 2573 ms/query). Round 3 (branch `playground3`) kept nothing, so `final_r2` is still the champion. Same split and keep rule as before: holdout nDCG@10 ≥ champion + 0.003; the latency cap is 3 × 2573 = 7719 ms. Models are trained on tune_train and checked on tune_val; dev is not touched until the end. Rows `R4-*` in `results/playground.csv`.

**Question:** does a much stronger cross-encoder, BAAI/bge-reranker-v2-m3 (XLM-RoBERTa large, 568M parameters), fine-tuned with LoRA, help as a third stage on top of `final_r2`? The evidence: another RETECO participant fine-tuned v2-m3 on the train queries and gained +0.033 over its zero-shot version. Full fine-tuning of larger models ran out of memory on this 16 GB M4 in round 2, so the adapter is LoRA.

**Design, fixed in advance** (`src/reteco/playground/lora_v2m3.py`):

- **Model:** LoRA (peft) rank 16, alpha 32, dropout 0.1 on every layer's attention query, key, value and attention-output dense; the classification head trained fully; base weights frozen. 4.2M trainable parameters (0.73%).
- **Training data:** the round-1 recipe (`finetune_ce.build_examples`): tune_train queries, positives from qrels_train, 7 hard negatives per positive from the champion's fusion top 200 with near-copies of gold excluded. Queries cleaned like the cross-encoder input and cut to 128 tokens; documents cut to 4000 characters, then truncated so each pair fills 512 tokens. Listwise softmax over 1 positive + 7 negatives. lr 1e-4, 10% warmup then linear decay, 1 epoch, 4 groups per optimizer step (as round-1 E20), seed 13.
- **Memory:** gradient checkpointing, one group (8 pairs) per forward pass with gradient accumulation, the MPS cache released periodically, a resumable state every 200 steps. The run that finished used frozen base weights in bf16 with fp32 LoRA and head (decision 3).
- **Gate (step 2):** LoRA must beat zero-shot v2-m3 on tune_val in the same setup, otherwise no holdout run.
- **Third stage:** v2-m3 rescores the champion's final top K (`runs/<split>/final_r2.trec`). The new score is 0.5 · z(champion score) + 0.5 · z(v2-m3 logit), with per-query z-scores over the top K; documents below K keep the champion's order.

### Experiments

| id | experiment | tune_val | holdout | Δ holdout | holdout w/o iota | ms/query | decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| R4-E0 | baseline: `final_r2` | 0.4224 (in-sample) | 0.3858 | | 0.3541 | 2573 | champion |
| R4-Z | zero-shot v2-m3 third stage (reference) | 0.3480 | not scored | | | 5928 | reference |
| R4-E1 | LoRA v2-m3 third stage (40% of tune_train) | 0.3756 | 0.3765 | −0.0093 | 0.3561 | 5744 | rejected |

### Notes per experiment

- **R4-Z, zero-shot reference (step 1).** Untrained v2-m3 in the third-stage setup on tune_val: **0.3480** vs the champion's 0.4224. The champion's number is in-sample, since its cross-encoder and query encoder were trained on all of tune. On its own, v2-m3 re-ranks the champion's top 30 at only 0.2429. The scores were checked: no NaN, logits from −10.9 to +8.5, a median per-query standard deviation of 2.2. So off the shelf, the 568M multilingual reranker is a much weaker ranker of these StackExchange posts than the 22M MiniLM fine-tuned on them. I also computed one number for diagnosis only, which was not used for any choice: at weight 0.25, zero-shot reaches 0.3783.
- **R4-E1, LoRA v2-m3 (steps 2–3).** Trained on a fixed 40% of tune_train (310 queries, 1,125 groups, 282 steps, 88 min). Loss fell from 2.05 at step 25 to about 1.4, where ln 8 = 2.08 is chance among the 8 documents. On tune_val, **0.3756 vs zero-shot 0.3480 (+0.028)**, close to the other participant's +0.033 over zero-shot. On its own it re-ranks the top 30 at 0.3031 (zero-shot 0.2429). The gate passed, so it was judged on holdout: **0.3765, −0.0093** vs 0.3858 (CI [−0.045, +0.023]), +0.0019 without iota, both under the +0.003 bar. Rejected. Latency 5744 ms per query (2.2×), under the cap.
  - **The per-query picture is better than the macro one:** 94 queries better, 53 worse, 96 unchanged; averaged over queries, **+0.031**. History (112 holdout queries) gains +0.059, economics +0.090, cardano +0.108 and hsm +0.026. The macro loss comes from four queries in small domains: two in quant (−0.64, −0.32; quant −0.192 over its 5 queries), iota's second query (−0.29; iota −0.144) and one in workplace (−0.49; workplace −0.059).
  - The keep rule uses the macro over the 13 domains, as the task metric does, so the decision stands. Stated as a hypothesis for a later round, not a result: the stronger model helps on the large domains and hurts a few small-domain queries.
- **Steps 4 and dev not run.** Nothing was kept, so there is no retrain on all of tune (step 4, for which there was no time anyway) and no dev comparison (the brief scores dev only if something was kept).

### Decisions made

1. **The champion's final score is the score in its run file.** The near-duplicate stage, the pipeline's last step, writes rank scores (100, 99, … 1), so z(champion) over the top K is a linear function of rank. The third stage reads the committed `runs/{train,dev}/final_r2.trec` instead of re-running the pipeline. `runs/train/final_r2.trec` reproduces the holdout score exactly (0.3858). Latency = the champion's measured latency + the v2-m3 time per query.
2. **K = 30.** Measured zero-shot scoring throughput: 9.5 pairs/s (fp16 on MPS, batches of 16, 1,200 pairs from 24 holdout queries). Holdout + dev (762 queries) would take 27 / 40 / 67 min at K 20 / 30 / 50. K 50 is over the ~60 min target and also over the latency cap (2573 + 5274 ms > 7719 ms), so K = 30 (~3.2 s per query, ~5.8 s in total).
3. **Training data: 40% of tune_train, after a stalled 60% run.** The 20-step smoke test ran at 19.6 s per step (4 groups = 32 pairs), with 3–4 GB of MPS memory and 50% of system memory free. The full epoch is 702 steps, about 230 min, so the brief's fallback applied: a fixed random 60% (464 queries, 1,698 groups, ~425 steps, ~139 min). Two speed-ups were tried for 10 steps each without changing any hyperparameter: bf16 autocast (19.5 s per step) and bf16 frozen base weights with fp32 LoRA and head (19.2 s per step). Neither helped, so the 60% run started in fp32 at 20:31. **It appeared to stall:** after 31 min it had not logged step 50 (expected after ~16 min). The process held 6.5 GB, swap grew to nearly full (7.2 of 8 GB) and other applications held several GB. That looks like the memory thrashing that stopped round-2 jobs, but see decision 6 on log delay. I stopped it at 21:03, before its first 200-step state, so nothing was kept. It was restarted at 21:04 with two changes:
   - **The frozen base weights in bf16** (2.2 GB of MPS memory in the smoke test vs 4.1 GB in fp32, at the same speed). The trained weights (LoRA and head) stay fp32 and the forward pass runs under bf16 autocast. The MPS cache is released every 5 steps instead of every 10.
   - **A fixed random 40% of tune_train (seed 13)** instead of 60%. With 34 minutes lost, 60% (~139 min) would have pushed the holdout and dev runs past the 4 h limit; 40% (~92 min) also meets the brief's own target of under 90 minutes of training. No time is left for step 4 (retraining on all of tune).
4. **The LoRA target "attention output dense"** is `attention.output.dense` in each layer (regex `.*\.attention\.(self\.(query|key|value)|output\.dense)$`), not the feed-forward output `output.dense`, nor the classification head's `classifier.dense`. The head is trained fully through `modules_to_save`.
5. **Hard negatives come from the round-1 code unchanged.** `build_examples` fuses the champion's BM25 and dense lists (k 20, w_dense 0.5) but not its two query-rewrite lists. That is the round-1 code the brief asks to reuse, and the top-200 pools differ only slightly.

6. **A false stall alarm on the second run.** At 21:34 its log still ended at step 50, and the process was in uninterruptible wait at ~3% CPU with the GPU at 97%. Per-process GPU time (`ioreg`) also showed the system video decoder (`VTDecoderXPCService`) accumulating GPU time. I wrongly concluded that video playback was starving the job and sent a desktop notification saying so. Steps 75 and 100 then appeared with an unchanged average of 18.4 s per step, so the run had never slowed. Its log lines had only reached the background task's output file late, and low CPU with a busy GPU is normal for this GPU-bound job. A correction notification followed. The job was never touched. **This weakens the diagnosis of the first run** (decision 3): its "no step 50 after 31 min" may also be partly log delay. But that run held 6.5 GB vs 2.2 GB now and swap grew while it ran, so memory thrashing is still the likely cause. The deadline rule set at 21:40, before any result, stays: if training has not finished by 23:20, it is stopped and R4-E1 is logged as not completed within the 4 h limit. If it finishes in time: zero-shot tune_val, then LoRA tune_val, then holdout if the gate passes, then dev only if something was kept and the dev runs fit before 00:07.

7. **Rejected by the macro despite the per-query gain.** R4-E1 improves the query-averaged nDCG@10 by +0.031 with 94 better / 53 worse, but the keep rule, fixed in advance, uses the 13-domain macro, which falls by 0.0093. I applied the rule as written. I did not score dev to "check" the rejected candidate, since the brief scores dev only if something is kept, and nothing was re-weighted after seeing holdout.
8. **Latency bookkeeping.** The script adds the v2-m3 time per query to the champion's latency in `runs/train/final_r2.meta.json` (2604 ms), so R4-E1's 5744 ms is slightly conservative compared with the 2573 ms holdout figure used for the cap (7719 ms). Either way it is under the cap.

### Resume point

Branch `playground4`. **Round 4 is finished.** No change kept; the champion stays `final_r2` (holdout 0.3858, dev 0.3771). Adapter in `models/lora_v2m3/` (gitignored; rebuild with `scripts/build_lora_v2m3.sh`, ~90 min). v2-m3 scores are cached in `cache/playground4/scores/{zeroshot,lora_v2m3}/train.jsonl` (tune_val and holdout queries only).

### Reproduce (round 4)

```
source .venv-dense/bin/activate && export PYTHONPATH="$PWD/src"   # needs peft (pip install peft)
python -m reteco.playground.lora_v2m3 bench --n 24                                   # throughput -> K
python -m reteco.playground.lora_v2m3 score --qset tune_val --k 30                   # R4-Z zero-shot reference
scripts/build_lora_v2m3.sh                                                           # train the adapter (~90 min)
python -m reteco.playground.lora_v2m3 score --qset tune_val --k 30 --adapter models/lora_v2m3
python -m reteco.playground.lora_v2m3 score --qset holdout --k 30 --adapter models/lora_v2m3 --name pg4_lora
python -m reteco.playground.compare runs/train/final_r2.trec runs/train/pg4_lora.trec
```
