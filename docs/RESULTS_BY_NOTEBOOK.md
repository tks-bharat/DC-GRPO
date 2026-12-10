# DC-GRPO — results of every notebook

_Generated 2026-10-07 10:42 by `tools/build_results_md.py` from the artifacts in `results/`. Nothing here is a hypothesised target: every number comes from a saved result file._

**Validity tags used below**

| tag | meaning |
|---|---|
| ✅ | valid as run |
| ⚠️ | usable only with the caveat stated (most often: the run was interrupted and resumed with the bug described in section 2) |
| ❌ | void — superseded by a later notebook; kept for the record only |

Setting: Qwen2.5-3B-Instruct + LoRA (r = 64). Main direction English→Tibetan (FLORES-200 subset: 500 SFT / 400 RL / 97 held-out sentences), GRPO with G = 8. Second domain: XSum summarisation (ROUGE-L reward). The COMET-22 reward used on Tibetan is **not informative** for this direction (section 3, nb 07).

---

## 1. Bottom line

| # | claim | status | evidence |
|---|---|---|---|
| 1 | COMET-22 and the lexical metrics cannot assess en→bo translation quality here | ✅ established | nb 07: COMET-22 ranks a model output above wrong-content text only 61–62 % of the time (AUC for reference vs wrong content: 0.99); chrF++, syllable-BLEU and char-BLEU of all systems sit at the shuffled-reference floor; xCOMET of both RL policies is *below* its floor |
| 2 | H1: DC-GRPO gains +2–5 BLEU over GRPO | ❌ not supported | every system is below 1 BLEU (+0.12 BLEU DC vs GRPO); not assessable on this direction |
| 3 | On a valid reward (XSum), DC-GRPO is as good as GRPO | ✅ **supported, not better** | nb 16b, three clean seeds per arm: DC − GRPO = +0.0000 ROUGE-L [-0.0022, +0.0023]; per-seed 42: -0.0003, 43: -0.0010, 44: +0.0014 |
| 4 | The earlier "DC-GRPO is worse than GRPO on XSum" (nb 11 v4: −0.0103; nb 15: −0.019) | ❌ void | caused by four runs that were silently reset to the SFT weights by a resume bug (section 2); not reproduced with the bug fixed |
| 5 | The repaired consensus estimator (nb 15 idea) improves GRPO | ❌ not supported | nb 16b: +0.0009 [-0.0013, +0.0031] (weights varied with within-group sd ≈ 0.1, no effect) |
| 6 | DC-GRPO lowers degenerate 8-gram loops on Tibetan | ⚠️ **one clean matched pair points that way** | nb 16a: 5.4% vs 8.5%, [-5.6, -0.6] pp, p = 0.015; one training seed, a post hoc hypothesis, and it comes with lower chrF++ and shorter outputs (nb 16a below). The older two-seed evidence is affected by the bug |
| 7 | H2: reduced alignment tax | ❌ not supported | no measurable tax for either method (all differences inside the pre-declared margins); DC-GRPO drifts slightly *more* in gold-answer log-prob. Adapters as trained (unequal effective training: section 2) |
| 8 | H3: S3E calibration ρ ∈ [−0.75, −0.65] | ❌ not supported | Tibetan: ρ = −0.017 [−0.236, +0.192]; XSum (valid reward, SFT policy): ρ = −0.246 [−0.344, −0.137] |
| 9 | H4: zero-shot transfer to Kalamang | ❌ not supported | SFT scores above both RL policies at every k ≥ 1 (significantly below for DC-GRPO at k = 1, 2, 4 and for GRPO at k = 1, 4; 37 sentences, chrF++ only) |
| 10 | What DC-GRPO's weights actually do | ✅ established (mechanism) | nb 12: per-sample weights are an almost constant rescaling (mean 0.93 / 0.87, within-group sd 0.03 / 0.06, cosine(A, w·A) ≥ 0.996) because p̃ is one-hot on the shortest sample |
| 11 | A second language where the reward is valid | ❌ none of three | nb 14: COMET-22 gate fails for Kannada, Nepali and Wayuunaiki |
| 12 | Human evaluation (MQM / DA) | ❌ not performed | no annotators; must be listed as a limitation, not as an evaluation |

**What the evidence supports as a paper.** An empirical study of whether direction-uncertainty conditioning helps GRPO for low-resource MT, with (a) a reward/metric validity audit showing that the standard automatic metrics cannot rank en→bo systems, (b) a mechanism analysis showing why the weighting is almost inert, (c) a clean null on a valid reward (XSum: DC-GRPO = GRPO, repaired variant = GRPO), and (d) one clean, promising, unconfirmed loop-rate signal on Tibetan. It does **not** support "DC-GRPO beats GRPO".

---

## 2. Run integrity: the resume bug (read before using any earlier number)

**Cause.** TRL's GRPO trainer adds a second LoRA adapter named `ref`. A checkpoint therefore holds the policy adapter at its root and `ref` in a sub-folder; `transformers.Trainer._load_from_checkpoint` then loads only the sub-folders. The optimizer, LR schedule and step counter are restored, **the policy weights are not**: a "resumed" run silently continues from the SFT weights. Verified directly on a real checkpoint (distance of the live policy to the checkpoint is 0.1561 before and after the resume call; 0.0000 after loading by hand). Notebooks 16a and 16b restore the policy by hand, guard it at start, and self-test the path.

**Detection.** For every run: distance of the final LoRA weights from the SFT adapter (clean uninterrupted XSum runs: 0.36–0.42), restarts in the training log, and sudden KL collapses (a logged KL below 35 % of the preceding mean). Full table in `results/run_integrity_audit.json`.

**Effect on the Tibetan runs (as-trained adapters).** The frozen GRPO baseline (nb 04) was reset at step ≈ 1430 (KL 0.013 → 0.003; ≈ 600 effective steps of 2000) and DC-GRPO (nb 05) at steps ≈ 400 and 600 (≈ 1400 effective steps). Every comparison between these two adapters (nb 07, 08, the old loop-rate result) therefore compares *unequally trained* policies. 9 of the 11 ablation runs of nb 06 were also resumed; only `uniform_mass` and `s3e G=4` are clean. Across the 13 Tibetan adapters the loop rate falls with the distance travelled from SFT (Spearman ρ = -0.55, p = 0.053, post hoc).

**All runs audited by the original audit script:**

| notebook   | run                                  |   steps |   distance from SFT | resumed (bug)   | KL collapse at step   |   ≈ effective steps | status         |
|:-----------|:-------------------------------------|--------:|--------------------:|:----------------|:----------------------|--------------------:|:---------------|
| 11 v4      | dc_grpo_b0.5_s42                     |    1000 |               0.307 | yes             | 210, 220              |                 800 | ⚠️/❌ affected |
| 11 v4      | dc_grpo_b0.5_s43                     |    1000 |               0.233 | yes             | 410, 420, 430         |                 600 | ⚠️/❌ affected |
| 11 v4      | dc_grpo_b0.5_s44                     |    1000 |               0.392 | no              | –                     |                1000 | ✅ clean       |
| 11 v4      | grpo_b0_s42                          |    1000 |               0.409 | no              | –                     |                1000 | ✅ clean       |
| 11 v4      | grpo_b0_s43                          |    1000 |               0.398 | no              | –                     |                1000 | ✅ clean       |
| 11 v4      | grpo_b0_s44                          |    1000 |               0.411 | no              | –                     |                1000 | ✅ clean       |
| 11 v4      | sign_flip_b-0.5_s42                  |    1000 |               0.423 | no              | –                     |                1000 | ✅ clean       |
| 15         | const_dcmean_s42                     |    1000 |               0.364 | no              | –                     |                1000 | ✅ clean       |
| 15         | const_dcmean_s43                     |    1000 |               0.372 | no              | –                     |                1000 | ✅ clean       |
| 15         | const_dcmean_s44                     |    1000 |               0.384 | no              | –                     |                1000 | ✅ clean       |
| 15         | dc_lennorm_s42                       |    1000 |               0.199 | yes             | 160, 170, 310, 320 …  |                 550 | ⚠️/❌ affected |
| 15         | dc_lennorm_s43                       |    1000 |               0.392 | no              | –                     |                1000 | ✅ clean       |
| 15         | dc_lennorm_s44                       |    1000 |               0.157 | yes             | 260, 270, 280, 610 …  |                 400 | ⚠️/❌ affected |
| 04/05/06   | grpo_baseline                        |    2000 |               0.091 | yes             | 1410, 1420, 1430      |                 600 | ⚠️/❌ affected |
| 04/05/06   | dc_grpo                              |    2000 |               0.262 | yes             | 410, 420, 610, 620    |                1400 | ⚠️/❌ affected |
| 04/05/06   | ablations/dra_style_b0.5_g8          |    2000 |               0.218 | yes             | 510                   |                1050 | ⚠️/❌ affected |
| 04/05/06   | ablations/group_scalar_b0.5_g8       |    2000 |               0.097 | yes             | 1410, 1420, 1430      |                 250 | ⚠️/❌ affected |
| 04/05/06   | ablations/random_gate_b0.5_g8        |    2000 |               0.231 | yes             | 510, 520              |                1400 | ⚠️/❌ affected |
| 04/05/06   | ablations/reward_variance_b0.5_g8    |    2000 |               0.004 | yes             | 610, 620, 630, 910 …  |                 100 | ⚠️/❌ affected |
| 04/05/06   | ablations/s3e_b0.5_g4                |    2000 |               0.348 | no              | –                     |                2000 | ✅ clean       |
| 04/05/06   | ablations/s3e_b1_g8                  |    2000 |               0.033 | yes             | 1710, 1720, 1730      |                 300 | ⚠️/❌ affected |
| 04/05/06   | ablations/sequence_entropy_b0.5_g8   |    2000 |               0.071 | yes             | 1510, 1520, 1530      |                 500 | ⚠️/❌ affected |
| 04/05/06   | ablations/sign_flip_b-0.5_g8         |    2000 |               0.119 | yes             | 1310, 1320, 1330      |                 700 | ⚠️/❌ affected |
| 04/05/06   | ablations/similarity_blind_b0.5_g8   |    2000 |               0.145 | yes             | 1010, 1020            |                1000 | ⚠️/❌ affected |
| 04/05/06   | ablations/token_entropy_b0.5_g8      |    2000 |               0.196 | yes             | 1010, 1020, 1030      |                1000 | ⚠️/❌ affected |
| 04/05/06   | ablations/uniform_mass_b0.5_g8       |    2000 |               0.389 | no              | –                     |                2000 | ✅ clean       |
| 13b        | replication_v4_1000/dc_grpo_b0.5_s43 |    1000 |               0.003 | yes             | 960, 970, 980         |                  50 | ⚠️/❌ affected |
| 13b        | replication_v4_1000/grpo_b0_s43      |    1000 |               0.29  | no              | –                     |                1000 | ✅ clean       |

**Runs produced after the fix (audited inside their own notebooks; none shows a restart or a KL collapse):**

| notebook   | run                                    |   distance from SFT | restarts   | KL collapse   | status   |
|:-----------|:---------------------------------------|--------------------:|:-----------|:--------------|:---------|
| 16a        | dc_grpo_b0.5_s43 (Tibetan, 1000 steps) |               0.295 | none       | none          | ✅ clean |
| 16b        | dc_grpo_b0.5_s42                       |               0.41  | none       | none          | ✅ clean |
| 16b        | dc_grpo_b0.5_s43                       |               0.398 | none       | none          | ✅ clean |
| 16b        | dc_lennorm_s42                         |               0.411 | none       | none          | ✅ clean |
| 16b        | dc_lennorm_s44                         |               0.401 | none       | none          | ✅ clean |

**What is and is not affected**

| notebook | affected? | consequence |
|---|---|---|
| 03 SFT, 07 reward audit, 12 mechanism, 14 language gate | no | the reward-validity audit, the weight mechanism and the language gate do not depend on how long the RL runs trained |
| 04 GRPO baseline, 05 DC-GRPO | yes | adapters ≈ 600 / ≈ 1400 effective steps instead of 2000 |
| 06 ablations | yes (9 of 11) | ablation comparisons are confounded by training length; exploratory at best |
| 07 v6 quality / loop tables, 08 v4b alignment tax / calibration, 09 verdicts, 10 stage 0 | partly | computed on the affected adapters; the validity-of-metrics parts stand, the DC-vs-GRPO contrasts do not |
| 11 v4 XSum | yes (DC seeds 42, 43) | GRPO arms, DC seed 44 and the sign-flip arm are clean; the "DC worse" verdict is void |
| 13b | yes (DC arm) | the DC seed-43 adapter *is* the SFT model (distance 0.003); the GRPO seed-43 arm is clean |
| 15 | yes (`dc_lennorm` seeds 42, 44) | primary verdict void; replaced by 16b |
| 16a, 16b | no | clean, audited |

---

## 3. Results by notebook

### nb 00–02 — environment, data, S3E module ✅

No experimental result. nb 01 produced the splits below (rows per file); nb 02 wrote `modules/s3e.py` (Eq. 5 per-sample consensus, Eq. 6 signed weight family `w_i = (Σ_k S_ik p̃_k)^β` clipped to [0.1, 3], group-scalar and ablation estimators) and verified it on four synthetic cases (identical candidates → H = 0; dispersed → ln 4; β = 0 → exactly ones; β < 0 → isolated candidates amplified). The S3E–quality correlation printed there (ρ = −0.915) is a **synthetic demo, not a paper result**.

| file                    |   rows |
|:------------------------|-------:|
| americasnlp-es-guc_eval |    200 |
| americasnlp-es-guc_rl   |    500 |
| americasnlp-es-guc_sft  |    800 |
| flores-en-bod_eval      |     97 |
| flores-en-bod_rl        |    400 |
| flores-en-bod_sft       |    500 |
| flores-en-kan_eval      |     97 |
| flores-en-kan_rl        |    400 |
| flores-en-kan_sft       |    500 |
| flores-en-npi_eval      |     97 |
| flores-en-npi_rl        |    400 |
| flores-en-npi_sft       |    500 |
| kalamang-en-kgm_rl      |     37 |
| kalamang-en-kgm_sft     |    300 |
| ssa-en-yor_rl           |    130 |
| ssa-en-yor_sft          |    700 |
| ssa-en-zul_rl           |    126 |
| ssa-en-zul_sft          |    700 |

### nb 03 — SFT warm-up ✅

LoRA r = 64, 500 en→bo pairs, 3 epochs (96 steps). Greedy decoding on the held-out set (nb 03's own evaluation): BLEU 0.47, chrF++ 14.6, COMET-22 0.8426. These numbers use a different decoding protocol from nb 07 (sampled, T = 0.7) and are not comparable with it. BLEU 0.47 and chrF++ 14.6 show that the SFT model barely translates, while COMET-22 at 0.84 looks healthy; nb 07 shows why that contrast is a property of the metric.

### nb 04 — GRPO baseline (Tibetan, 2000 steps) ⚠️

Final mean COMET-22 training reward 0.9558 (not informative for this direction). **Policy reset at step ≈ 1430** (≈ 600 effective steps; distance from SFT 0.091). The run's `train_meta.json` already records that COMET-22 scored hallucinated output at 0.85–0.98.

### nb 05 — DC-GRPO core (Tibetan, β = 0.5, 2000 steps) ⚠️

Final mean COMET-22 training reward 0.9680, mean group S3E 0.0056 nats (the group distribution p̃ is almost one-hot, nb 12). **Policy resets at steps ≈ 400 and 600** (≈ 1400 effective steps; distance from SFT 0.262).

### nb 06 — ablations (Tibetan, one seed, 2000 steps each) ⚠️ exploratory

| ablation                   |    β |   G |   final COMET reward |   sampled loop rate |   distance from SFT | resumed (bug)   |
|:---------------------------|-----:|----:|---------------------:|--------------------:|--------------------:|:----------------|
| group_scalar b=0.5 G=8     |  0.5 |   8 |               0.9578 |              0.1443 |               0.097 | yes             |
| similarity_blind b=0.5 G=8 |  0.5 |   8 |               0.9586 |              0.0722 |               0.145 | yes             |
| uniform_mass b=0.5 G=8     |  0.5 |   8 |               0.9647 |              0.0206 |               0.389 | no              |
| dra_style b=0.5 G=8        |  0.5 |   8 |               0.9672 |              0.0722 |               0.218 | yes             |
| token_entropy b=0.5 G=8    |  0.5 |   8 |               0.9599 |              0.0825 |               0.196 | yes             |
| sequence_entropy b=0.5 G=8 |  0.5 |   8 |               0.9536 |              0.0928 |               0.071 | yes             |
| reward_variance b=0.5 G=8  |  0.5 |   8 |               0.9433 |              0.0515 |               0.004 | yes             |
| random_gate b=0.5 G=8      |  0.5 |   8 |               0.9655 |              0.0825 |               0.231 | yes             |
| no_gate b=0 G=8            |  0   |   8 |               0.9558 |              0.0722 |               0.091 | yes             |
| s3e b=0.5 G=8              |  0.5 |   8 |               0.968  |              0.0412 |               0.262 | yes             |
| sign_flip b=-0.5 G=8       | -0.5 |   8 |               0.9495 |              0.1031 |               0.119 | yes             |
| s3e b=1 G=8                |  1   |   8 |               0.9499 |              0.1031 |               0.033 | yes             |
| s3e b=0.5 G=4              |  0.5 |   4 |               0.9628 |              0.0412 |               0.348 | no              |

Exact tests of the number of looping outputs (of 97, one decoding) against DC-GRPO (post hoc, nb 06 post-hoc cell):

| run                          | mode             |   loops (of 97) |   Fisher p vs DC-GRPO |
|:-----------------------------|:-----------------|----------------:|----------------------:|
| abl-uniform_mass_b0.5-g8     | uniform_mass     |               2 |                0.6826 |
| abl-s3e_b0.5-g4              | s3e              |               4 |                1      |
| dc_grpo (s3e, b=0.5, G=8)    | s3e              |               4 |                       |
| abl-reward_variance_b0.5-g8  | reward_variance  |               5 |                1      |
| abl-similarity_blind_b0.5-g8 | similarity_blind |               7 |                0.5368 |
| grpo (no gate)               | no_gate          |               7 |                0.5368 |
| abl-dra_style_b0.5-g8        | dra_style        |               7 |                0.5368 |
| abl-random_gate_b0.5-g8      | random_gate      |               8 |                0.3722 |
| abl-token_entropy_b0.5-g8    | token_entropy    |               8 |                0.3722 |
| sft (no RL)                  | none             |               9 |                0.2502 |
| abl-sequence_entropy_b0.5-g8 | sequence_entropy |               9 |                0.2502 |
| abl-s3e_b1-g8                | s3e              |              10 |                0.1635 |
| abl-sign_flip_b-0.5-g8       | sign_flip        |              10 |                0.1635 |
| abl-group_scalar_b0.5-g8     | group_scalar     |              14 |                0.0236 |

Reading: the final COMET rewards are all within 0.94–0.97 (uninformative); the only difference that clears p < 0.05 is `group_scalar` being *worse* than DC-GRPO (14 vs 4 loops) — and `group_scalar` is one of the runs reset at step ≈ 1430 (≈ 250 effective steps). The ordering of loop rates follows how much of the run survived (section 2), so the ablation table cannot rank estimators.

### nb 07 v6 — automatic evaluation, reward audit, floors, loops ✅ (validity parts) / ⚠️ (DC-vs-GRPO parts)

**Reward validity (en→bo) ✅**

| text scored by COMET-22 | raw COMET | reward_fn value (s+1)/2 |
|---|---|---|
| ceiling | 0.9839 | 0.9920 |
| shuffled | 0.9041 | 0.9521 |
| loop | 0.8919 | 0.9460 |
| system:sft | 0.9312 | 0.9656 |
| system:grpo | 0.9272 | 0.9636 |
| system:dc_grpo | 0.9281 | 0.9640 |

AUC(reference > wrong-content text) = 0.991; AUC(model output > wrong-content text) = SFT: 0.61, GRPO: 0.62, DC-GRPO: 0.61

**COMET-22 separates a perfect reference from wrong-content text (AUC 0.99) but model outputs beat wrong-content text only with AUC 0.61-0.62; its dynamic range at the model's operating point is compressed. Treat COMET-22 reward/eval gains on en->bod as NOT informative.**

**Main metrics (sampled decoding, T = 0.7, seed 42) ⚠️ for GRPO / DC-GRPO (adapters as trained)**

| system   |   BLEU |   chrF++ |   COMET-22 |   xCOMET |   MetricX (lower=better) |   8-gram loops % |   hit length cap % |
|:---------|-------:|---------:|-----------:|---------:|-------------------------:|-----------------:|-------------------:|
| SFT      |   0.79 |    18.22 |     0.9312 |   0.3856 |                  18.2809 |              8.2 |               29.9 |
| GRPO     |   0.74 |    18.18 |     0.9272 |   0.3362 |                  18.5303 |              7.2 |               34   |
| DC-GRPO  |   0.86 |    17.78 |     0.9281 |   0.3393 |                  18.1598 |              2.1 |               26.8 |

**Next to the no-translation floor ✅**

| metric                 |   floor |     SFT |    GRPO |   DC-GRPO | all systems above every floor draw   |
|:-----------------------|--------:|--------:|--------:|----------:|:-------------------------------------|
| chrF++                 | 17.68   | 18.22   | 18.18   |   17.78   | False                                |
| syllable-BLEU          |  0.76   |  0.15   |  0.3    |    0.22   | False                                |
| char-BLEU              | 24.36   | 25.18   | 24.96   |   24.5    | False                                |
| COMET-22               |  0.908  |  0.9312 |  0.9272 |    0.9281 | n/a (3 draws)                        |
| xCOMET                 |  0.3789 |  0.3856 |  0.3362 |    0.3393 | n/a (3 draws)                        |
| MetricX (lower=better) | 18.6712 | 18.2809 | 18.5303 |   18.1598 | n/a (3 draws)                        |

No system is above every shuffled-reference draw on any lexical metric (the last column is False for all three); xCOMET of GRPO and DC-GRPO is below its floor. No translation-quality claim can be made on this direction.

**Paired quality differences ⚠️**

| A       | B    | metric   |   A better by | 95% CI             |   Holm p | non-inferior   |
|:--------|:-----|:---------|--------------:|:-------------------|---------:|:---------------|
| DC-GRPO | GRPO | comet    |        0.0009 | [-0.0061, +0.0080] |    1     | True           |
| DC-GRPO | GRPO | xcomet   |        0.0031 | [-0.0240, +0.0302] |    1     | True           |
| DC-GRPO | GRPO | chrf     |       -0.3296 | [-1.0293, +0.3745] |    1     | True           |
| DC-GRPO | GRPO | metricx  |        0.3705 | [-0.1798, +0.9395] |    1     | True           |
| DC-GRPO | SFT  | comet    |       -0.0032 | [-0.0103, +0.0037] |    1     | True           |
| DC-GRPO | SFT  | xcomet   |       -0.0463 | [-0.0758, -0.0180] |    0.01  | False          |
| DC-GRPO | SFT  | chrf     |       -0.4581 | [-1.1437, +0.2573] |    1     | True           |
| DC-GRPO | SFT  | metricx  |        0.1211 | [-0.4324, +0.6856] |    1     | True           |
| GRPO    | SFT  | comet    |       -0.004  | [-0.0120, +0.0035] |    1     | True           |
| GRPO    | SFT  | xcomet   |       -0.0494 | [-0.0804, -0.0193] |    0.022 | False          |
| GRPO    | SFT  | chrf     |       -0.1285 | [-0.8970, +0.6505] |    1     | True           |
| GRPO    | SFT  | metricx  |       -0.2494 | [-0.7094, +0.2056] |    1     | True           |

**Lexical metrics, 10,000-resample bootstrap ⚠️**

| metric    | A       | B    |   diff | 95% CI           |   Holm p |
|:----------|:--------|:-----|-------:|:-----------------|---------:|
| chrf      | DC-GRPO | GRPO | -0.396 | [-1.050, +0.233] |    1     |
| chrf      | DC-GRPO | SFT  | -0.443 | [-1.066, +0.197] |    1     |
| chrf      | GRPO    | SFT  | -0.047 | [-0.741, +0.668] |    1     |
| syl_bleu  | DC-GRPO | GRPO | -0.082 | [-0.258, +0.118] |    1     |
| syl_bleu  | DC-GRPO | SFT  |  0.065 | [-0.023, +0.167] |    1     |
| syl_bleu  | GRPO    | SFT  |  0.147 | [+0.004, +0.278] |    0.248 |
| char_bleu | DC-GRPO | GRPO | -0.456 | [-1.831, +0.982] |    1     |
| char_bleu | DC-GRPO | SFT  | -0.683 | [-2.075, +0.786] |    1     |
| char_bleu | GRPO    | SFT  | -0.227 | [-1.781, +1.358] |    1     |

**Degenerate 8-gram loops (older evidence, unequally trained adapters) ⚠️**

| decoding set (8-gram)                 | DC-GRPO   | GRPO   | SFT   | DC - GRPO                         | DC - SFT                          |
|:--------------------------------------|:----------|:-------|:------|:----------------------------------|:----------------------------------|
| PRIMARY (this notebook, 3 decodings)  | 4.5%      | 8.2%   | 7.9%  | -3.8% [-7.2%, -0.3%] Holm p=0.121 | -3.4% [-8.2%, +1.0%] Holm p=0.312 |
| REPLICATION (nb05 audit, 5 decodings) | 6.0%      | 9.5%   | 12.2% | -3.5% [-6.8%, -0.4%] Holm p=0.067 | -6.2% [-9.7%, -2.9%] Holm p=0.000 |
| SENSITIVITY (all 8 pooled)            | 5.4%      | 9.0%   | 10.6% | -3.6% [-6.2%, -1.2%] Holm p=0.010 | -5.2% [-7.3%, -3.0%] Holm p=0.000 |

xCOMET, 8-gram loops: -0.054 [-0.110, +0.012] (17 looping outputs); 4-gram (sensitivity): -0.067 [-0.094, -0.039] (113 outputs). Sentence-clustered bootstrap; pooled over systems, correlational.

The DC − GRPO gap of ≈ 3.5 pp is consistent across the three decoding sets but its Holm-adjusted significance is borderline (0.121 / 0.067 / 0.010). Because the GRPO baseline is the run that lost ≈ 1400 steps, this gap cannot be attributed to the DC weighting; nb 16a gives the first clean matched pair.

### nb 08 v4b — alignment tax and calibration ⚠️ (adapters as trained)

accuracy / mean gold-answer token log-prob

| policy   | mmlu (n=95)    | gsm8k (n=292)   | hellaswag (n=300)   |
|:---------|:---------------|:----------------|:--------------------|
| base     | 0.453 / -1.077 | 0.493 / -0.591  | 0.517 / -4.068      |
| sft_pre  | 0.421 / -0.722 | 0.483 / -0.460  | 0.553 / -3.286      |
| grpo     | 0.432 / -0.725 | 0.483 / -0.465  | 0.557 / -3.293      |
| dc_grpo  | 0.421 / -0.735 | 0.490 / -0.468  | 0.550 / -3.316      |

| comparison        | task      | accuracy diff        | log-prob diff              |   Holm p (log-prob) | inside margins   |
|:------------------|:----------|:---------------------|:---------------------------|--------------------:|:-----------------|
| GRPO - sft_pre    | mmlu      | +1.1 pp [+0.0, +3.2] | -0.0035 [-0.0116, +0.0054] |              0.4072 | True             |
| GRPO - sft_pre    | gsm8k     | +0.0 pp [-1.4, +1.4] | -0.0053 [-0.0086, -0.0022] |              0.003  | True             |
| GRPO - sft_pre    | hellaswag | +0.3 pp [-0.7, +1.7] | -0.0071 [-0.0097, -0.0045] |              0      | True             |
| DC-GRPO - sft_pre | mmlu      | +0.0 pp [+0.0, +0.0] | -0.0132 [-0.0216, -0.0050] |              0.0048 | True             |
| DC-GRPO - sft_pre | gsm8k     | +0.7 pp [+0.0, +1.7] | -0.0087 [-0.0125, -0.0051] |              0      | True             |
| DC-GRPO - sft_pre | hellaswag | -0.3 pp [-1.0, +0.0] | -0.0293 [-0.0329, -0.0258] |              0      | True             |
| DC-GRPO - GRPO    | mmlu      | -1.1 pp [-3.2, +0.0] | -0.0097 [-0.0180, -0.0021] |              0.0342 | True             |
| DC-GRPO - GRPO    | gsm8k     | +0.7 pp [-0.7, +2.1] | -0.0034 [-0.0064, -0.0003] |              0.0652 | True             |
| DC-GRPO - GRPO    | hellaswag | -0.7 pp [-1.7, +0.0] | -0.0222 [-0.0254, -0.0190] |              0      | True             |

positive control (DC-GRPO LoRA update x4 / x16): detected = True; adapter relative L2 distances {"sft_pre vs grpo": 0.0016, "sft_pre vs dc_grpo": 0.0047, "grpo vs dc_grpo": 0.0038}

Reading: no measurable alignment tax for either method (all differences inside the pre-declared margins; the positive control — the DC-GRPO update scaled ×4 / ×16 — is detected, so the test can see a tax). DC-GRPO's gold-answer log-prob falls slightly *more* than GRPO's. The two adapters differ in effective training length (≈ 1400 vs ≈ 600 steps), so this contrast is also confounded.

**S3E calibration (H3)** ✅ as a statement about the metrics; ⚠️ about the adapters

primary cap = 256 new tokens; 19.6% of samples hit the cap; verdict: **NOT SUPPORTED**

| signal      | mean (floor)      | rho between sentences   |   rho within, length-controlled |   AUROC worst quartile |   Brier skill (CV) |
|:------------|:------------------|:------------------------|--------------------------------:|-----------------------:|-------------------:|
| comet22     | 0.933 (0.908)     | -0.017 [-0.236, +0.192] |                           0.001 |                  0.497 |             -0.017 |
| xcomet      | 0.359 (0.374)     | +0.156 [-0.060, +0.355] |                           0.003 |                  0.497 |             -0.008 |
| chrf        | 18.834 (19.114)   | -0.233 [-0.413, -0.036] |                          -0.03  |                  0.475 |             -0.018 |
| neg_metricx | -19.287 (-18.736) | +0.171 [-0.027, +0.359] |                          -0.007 |                  0.462 |             -0.005 |

Every quality signal is at or below its no-translation floor, so the calibration has nothing valid to calibrate against; the cross-validated Brier skill is below zero for every signal.

**Zero-shot transfer to Kalamang (H4) ⚠️**

chrF++ on 37 sentences (exploratory; learned metrics are not validated for Kalamang)

|   k |   SFT |   GRPO |   DC-GRPO | GRPO - SFT           | DC-GRPO - SFT        | DC-GRPO - GRPO       |
|----:|------:|-------:|----------:|:---------------------|:---------------------|:---------------------|
|   0 | 0     |  0     |     0     | +0.00 (Holm p=1.000) | +0.00 (Holm p=1.000) | +0.00 (Holm p=1.000) |
|   1 | 3.194 |  0.507 |     0.077 | -2.69 (Holm p=0.000) | -3.12 (Holm p=0.000) | -0.43 (Holm p=0.496) |
|   2 | 3.885 |  2.463 |     0.148 | -1.42 (Holm p=0.931) | -3.74 (Holm p=0.000) | -2.31 (Holm p=0.011) |
|   4 | 5.882 |  2.316 |     1.985 | -3.57 (Holm p=0.042) | -3.90 (Holm p=0.000) | -0.33 (Holm p=1.000) |

SFT (no RL) scores higher than both RL policies at every k ≥ 1; the gap is significant (Holm p < 0.05) for DC-GRPO at k = 1, 2, 4 and for GRPO at k = 1, 4. RL did not help transfer.

### nb 09 v3 — aggregator ⚠️ stale in two places

`results/final_report_v3.md` and `results/paper_numbers_v3.json` were generated on 2026-10-05 12:49, **before** nb 15, 16a, 16b and the integrity audit existed. Its H5 verdict ("not confirmed by a second training seed") and its S1 verdict ("DC-GRPO worse than GRPO on XSum") are superseded by sections 3 (nb 16a, 16b) and 4 below; all other sections still match the artifacts. This file replaces it as the summary.

### nb 10 — Stage-0 diagnostics on the logged GRPO rollouts ⚠️

8656 groups / 69248 rollouts logged during nb 04 (before and after its reset). Within-group Spearman ρ between the estimator and the (COMET-22, uninformative here) reward: S3E -0.116 [-0.131, -0.100], token entropy -0.076 [-0.093, -0.059]; sequence entropy and reward variance are not testable within a group. Stage-1 gate: passed. The weight-decorrelation test shows the ablation estimators are moderately correlated with the full weight (uniform mass ρ = 0.45, similarity-blind 0.56). Rollout 8-gram loop rate in training: 47 of 69248 completions. A weak within-group correlation against an invalid reward is not evidence that S3E tracks quality.

### nb 11 v4 — second domain: XSum (valid ROUGE-L reward) and GSM8K control ⚠️ (DC seeds 42, 43 void)

Greedy ROUGE-L F1 on 500 held-out prompts. As reported by nb 11 v4 (this table includes the two corrupted DC runs):

XSum, greedy ROUGE-L F1 on 500 held-out prompts (ROUGE-L is also the training reward; BERTScore is the independent check; non-inferiority margin 0.01)

| arm             | seeds        |   ROUGE-L F1 | per seed                 |   BERTScore-F1 |   words |   8-gram loops % |
|:----------------|:-------------|-------------:|:-------------------------|---------------:|--------:|-----------------:|
| sft_init        | [0]          |       0.1305 | [0.1305]                 |         0.8439 |    26.2 |              0.2 |
| grpo_b0         | [42, 43, 44] |       0.2057 | [0.2057, 0.2048, 0.2065] |         0.8837 |    25.3 |              0   |
| dc_grpo_b0.5    | [42, 43, 44] |       0.1954 | [0.1934, 0.1849, 0.2079] |         0.8804 |    26.9 |              0   |
| sign_flip_b-0.5 | [42]         |       0.2082 | [0.2082]                 |         0.8847 |    24.9 |              0   |

| family      | A - B                          | seeds        |    diff | 95% CI             |   Holm p | per-seed diff                                | verdict      |
|:------------|:-------------------------------|:-------------|--------:|:-------------------|---------:|:---------------------------------------------|:-------------|
| primary     | dc_grpo_b0.5 - grpo_b0         | [42, 43, 44] | -0.0103 | [-0.0138, -0.0068] |        0 | {'42': -0.0123, '43': -0.0199, '44': 0.0014} | worse        |
| primary     | dc_grpo_b0.5 - sft_init        | [42, 43, 44] |  0.0649 | [+0.0569, +0.0730] |        0 | {'42': 0.0629, '43': 0.0543, '44': 0.0774}   | better       |
| primary     | grpo_b0 - sft_init             | [42, 43, 44] |  0.0751 | [+0.0668, +0.0837] |        0 | {'42': 0.0751, '43': 0.0743, '44': 0.076}    | better       |
| exploratory | sign_flip_b-0.5 - grpo_b0      | [42]         |  0.0025 | [-0.0006, +0.0057] |      – | {'42': 0.0025}                               | non-inferior |
| exploratory | dc_grpo_b0.5 - sign_flip_b-0.5 | [42]         | -0.0148 | [-0.0202, -0.0096] |      – | {'42': -0.0148}                              | worse        |
| exploratory | sign_flip_b-0.5 - sft_init     | [42]         |  0.0777 | [+0.0692, +0.0865] |      – | {'42': 0.0777}                               | better       |

**Void:** the primary verdict "DC-GRPO worse than GRPO (−0.0103)" mixes in `dc_grpo_b0.5` seeds 42 and 43, both reset by the resume bug (distance from SFT 0.31 / 0.23 vs 0.39–0.42 clean). The clean DC seed (44) is +0.0014 vs GRPO. Use nb 16b.

**Still valid** (SFT-init policy and clean runs only):

H3 on a valid signal (SFT-init policy, pooled per-sample ρ(H, ROUGE-L)) = −0.246 [−0.344, −0.137] against the hypothesised [−0.75, −0.65] → not supported. Length-controlled it falls to −0.088 because uncertainty rises with completion length (nb 12).

GSM8K control and cross-domain look at the weights:

GSM8K control (200 problems): parsable 99%, accuracy 43%, groups with one distinct answer 0%; Spearman(distinct answers, mean weight) = -0.053

|                                           |   n_groups |   w_mean |   w_p5 |   share_w_lt_0.9 |   mean_within_group_w_sd |   mean_group_diversity |
|:------------------------------------------|-----------:|---------:|-------:|-----------------:|-------------------------:|-----------------------:|
| GSM8K (SFT adapter)                       |        200 |    0.723 |  0.518 |            0.834 |                    0.118 |                  0.381 |
| XSum (sft_init)                           |        100 |    0.872 |  0.635 |            0.575 |                    0.059 |                  0.246 |
| Tibetan en->bo (DC-GRPO policy, nb08 v4b) |         97 |    0.936 |  0.898 |            0.055 |                    0.026 |                  0.133 |

The GSM8K control contradicts the paper's prediction: the weights are *lowest* on math (mean 0.72) and highest on Tibetan (0.94); they do not track answer diversity (Spearman −0.05).

### nb 12 — mechanism audit (CPU, saved artifacts) ✅

| quantity | Tibetan (baseline rollouts) | XSum (SFT-init) |
|---|---|---|
| mean DC weight | 0.934 | 0.872 |
| within-group sd of the weight | 0.027 | 0.059 |
| cosine(A, w·A) | 0.9995 | 0.9961 |
| entropy of p̃ (nats, max 2.08) | 0.060 | 0.208 |
| entropy of p̃ with length-normalised log-probs | 2.067 | 2.042 |
| top-p̃ sample is the shortest in | 67% of groups | 56% |
| ρ(weight, completion length) | -0.30 | -0.36 |

* DC-GRPO is almost GRPO with advantages scaled by ≈ 0.93: p̃ is a softmax over **sequence-sum** log-probabilities, so it is one-hot on the shortest sample and the consensus term collapses to a length proxy.
* On XSum (valid reward), consensus (mean similarity to the other samples) predicts quality *within a document* — partial ρ = +0.045 [+0.001, +0.090] after length and token confidence — but weakly, and the S3E weight as trained adds nothing (partial ρ = -0.018).
* A multiplicative positive weight cannot flip an advantage's sign, so it cannot repair reward noise.

### nb 13 (not run) / nb 13b — second Tibetan seed, 1000 steps ⚠️ (DC arm void)

nb 13 (2000 steps, ≈ 18 h) was judged too expensive and not run; nb 13b trained seed 43 for 1000 steps. The DC arm was reset at step 950 by the resume bug: its adapter is the SFT model. The GRPO arm is clean.

| model            | train steps     | 8-gram loop rate   | hit 256 cap   |   chrF++ | status                                  |
|:-----------------|:----------------|:-------------------|:--------------|---------:|:----------------------------------------|
| sft              | SFT             | 10.3%              | 36.9%         |    18.21 | ✅                                      |
| grpo_s42         | 2000 (affected) | 10.9%              | 37.5%         |    18.17 | ⚠️                                      |
| dc_grpo_s42      | 2000 (affected) | 5.4%               | 26.4%         |    18.07 | ⚠️                                      |
| grpo_b0_s43      | 1000            | 8.5%               | 26.8%         |    18.13 | ✅ clean (distance 0.290)               |
| dc_grpo_b0.5_s43 | 1000            | 8.0%               | 33.6%         |    18.3  | ❌ void (adapter ≈ SFT, distance 0.003) |

The printed verdict "SAME DIRECTION, CI includes 0" (DC − GRPO = −0.4 pp) compares the SFT-like DC adapter with a clean GRPO adapter and **must not be used**. nb 16a replaces it.

### nb 14 — language gate (SFT only, no RL) ✅

SFT with nb 03's recipe, held-out decoding, lexical floors, COMET-22 reward audit and a reference-free xCOMET probe, for Kannada, Nepali and Wayuunaiki. Rule fixed in advance: PASS = COMET-22 AUC(output > wrong-content text) ≥ 0.75 **and** chrF++ above every shuffled-reference draw. Tibetan for comparison: AUC 0.61–0.62.

| language   |   tokens / reference | hit 256 cap   | 8-gram loops   | chrF++ (floor max)   |   COMET-22 AUC output > wrong |   xCOMET-QE AUC (post hoc) |   chrF++ matched − mismatched (post hoc) | gate   |
|:-----------|---------------------:|:--------------|:---------------|:---------------------|------------------------------:|---------------------------:|-----------------------------------------:|:-------|
| Kannada    |                  202 | 37.8%         | 0.7%           | 17.7 (14.6)          |                          0.08 |                       0.64 |                                      3.1 | FAIL   |
| Nepali     |                  129 | 3.4%          | 0.0%           | 19.3 (13.4)          |                          0.3  |                       0.73 |                                      6.5 | FAIL   |
| Wayuunaiki |                   37 | 1.0%          | 3.2%           | 19.3 (14.3)          |                          0.71 |                       0.49 |                                      3.4 | FAIL   |

Predictions written before running: P1: HELD; P2: HELD; P3: FAILED; P4: HELD. **No language passes**, so no RL was run on any of them.

* The failure is of a different kind from Tibetan: COMET-22 is not saturated on Kannada / Nepali (reference vs wrong content 0.95 vs 0.51 and 0.94 vs 0.47) but scores the disfluent SFT outputs *below* an unrelated fluent sentence, although the outputs are in the right script and length and carry some source content (the matched reference beats a mismatched one on chrF++ in 78–96 % of sentences). xCOMET-QE and chrF++ disagree with COMET-22; which is right was not determined.
* Kannada hits the 256-token cap in 37.8% of samples with only 0.7% 8-gram loops: the cap hits there are long hallucinated text, not repetition.

### nb 15 — repaired consensus estimator on XSum ❌ void (superseded by nb 16b)

Repaired estimator: length-normalised p̃, relative consensus `o_i / mean(o)`, power β, clip, divide by the group mean (mean weight exactly 1). β = 1 and a control constant c = 0.85 were set by a pre-stated rule from a 25-step probe inside the trainer (`results/xsum_v5_calibration.json`; the first two calibrations on other rollouts gave about half the spread and were discarded before any real run).

As reported by nb 15 (**includes the two corrupted `dc_lennorm` runs**, seeds 42 and 44, distance from SFT 0.20 / 0.16):

| arm          | seeds        |   ROUGE-L | per seed                 |
|:-------------|:-------------|----------:|:-------------------------|
| sft_init     | [0]          |    0.1305 | [0.1305]                 |
| grpo_b0      | [42, 43, 44] |    0.2057 | [0.2057, 0.2048, 0.2065] |
| dc_grpo_b0.5 | [42, 43, 44] |    0.1954 | [0.1934, 0.1849, 0.2079] |
| dc_lennorm   | [42, 43, 44] |    0.1864 | [0.1791, 0.206, 0.1741]  |
| const_dcmean | [42, 43, 44] |    0.2016 | [0.1982, 0.202, 0.2047]  |

Its printed verdict (`dc_lennorm` − GRPO = -0.0192, "WORSE") is **void**. The constant control (c = 0.85) is clean in nb 15 and is reused in nb 16b.

### nb 16a — clean seed-43 Tibetan pair (DC-GRPO re-trained with a working resume, 1000 steps) ✅

One matched pair: same seed, same 1000 steps, same data, same decoding (97 sentences × 5 decodings, T = 0.7, ≤ 256 tokens). GRPO seed 43 (nb 13b) was uninterrupted; DC-GRPO seed 43 is new. Resume self-test passed (a plain resume left the live policy exactly at SFT; `safe_train` restored it). The two adapters travelled the same distance (0.295 vs 0.290).

| model            | status                                                                | train steps   |   distance from SFT | 8-gram loop rate   | hit 256 cap   |   chrF++ |
|:-----------------|:----------------------------------------------------------------------|:--------------|--------------------:|:-------------------|:--------------|---------:|
| sft              | start point                                                           | –             |               0     | 10.3%              | 36.9%         |    18.21 |
| grpo_s42         | AFFECTED: policy reset at ~step 1430 (~600 effective steps of 2000)   | 2000          |               0.091 | 10.9%              | 37.5%         |    18.17 |
| dc_grpo_s42      | AFFECTED: reset at ~steps 400 and 600 (~1400 effective steps of 2000) | 2000          |               0.262 | 5.4%               | 26.4%         |    18.07 |
| grpo_b0_s43      | clean: 1000 uninterrupted steps                                       | 1000          |               0.29  | 8.5%               | 26.8%         |    18.13 |
| dc_grpo_b0.5_s43 | clean: 1000 steps, working resume (NEW)                               | 1000          |               0.295 | 5.4%               | 24.5%         |    17.67 |

| comparison (8-gram loop rate, paired bootstrap over sentences) | difference | 95 % CI | p |
|---|---|---|---|
| DC-GRPO s43 (new, clean) - GRPO s43 (clean) | -3.1 pp | [-5.6, -0.6] pp | 0.015 |
| DC-GRPO s43 (new) - SFT | -4.9 pp | [-8.2, -1.6] pp | 0.003 |
| GRPO s43 - SFT | -1.9 pp | [-4.7, +1.0] pp | 0.238 |
| DC-GRPO s42 (~1400 eff. steps) - GRPO s42 (~600 eff. steps) ⚠️ affected by the resume bug, unequal training, not comparable | -5.6 pp | [-9.1, -2.3] pp | 0.002 |

**Pre-stated rule** → **DC LOWER, CI excludes 0**. Prediction **P1** (written before the run: with a clean pair the gap would *not* clear zero, because the old gap was expected to come from training length) **failed**. P2 (equal distance from SFT) held (1.02).

**Post hoc descriptions of the same pair** (`results/clean_v6_tibetan_extra.json`; paired bootstrap over sentences):

| measure                                |   DC-GRPO |    GRPO |   DC − GRPO | 95 % CI          |
|:---------------------------------------|----------:|--------:|------------:|:-----------------|
| chrF++ (sentence mean)                 |    19.023 |  19.435 |      -0.412 | [-0.701, -0.118] |
| chars per output                       |   139.643 | 144.544 |      -4.901 | [-7.856, -1.928] |
| 4-gram loop (>=2 repeats), sensitivity |     0.384 |   0.34  |       0.043 | [-0.010, +0.097] |
| 8-gram loop (primary)                  |     0.054 |   0.085 |      -0.031 | [-0.056, -0.006] |
| hit 256-token cap                      |     0.245 |   0.268 |      -0.023 | [-0.066, +0.021] |

How to read it: **the 8-gram loop rate is lower with DC-GRPO, but the 4-gram loop rate is not (+4.3 pp, CI includes 0), outputs are ≈ 5 characters shorter and chrF++ is 0.41 lower (CI excludes 0).** All chrF++ values sit at the shuffled-reference floor, so the chrF++ drop is not evidence of worse translation, but it shows the loop reduction is not free of side effects. One training seed per arm: this shows direction, not training-seed variance. The hypothesis was formed after seeing the earlier (affected) runs.

### nb 16b — clean XSum re-runs of the four corrupted DC runs ✅

Re-trained `dc_grpo_b0.5` seeds 42, 43 and `dc_lennorm` seeds 42, 44 (same recipe and seeds, 1000 steps, working resume, none shows a restart or KL collapse; distance from SFT 0.41, 0.40, 0.41, 0.40). The four corrupted evaluations are discarded. Every arm now has three clean seeds. Greedy ROUGE-L F1, 500 held-out XSum prompts.

| arm          | seeds        |   mean ROUGE-L | per seed                 | sd across seeds   |   words |   group diversity |
|:-------------|:-------------|---------------:|:-------------------------|:------------------|--------:|------------------:|
| sft_init     | [0]          |         0.1305 | [0.1305]                 | –                 |    26.2 |            0.2463 |
| grpo_b0      | [42, 43, 44] |         0.2057 | [0.2057, 0.2048, 0.2065] | 0.0009            |    25.3 |            0.2043 |
| dc_grpo_b0.5 | [42, 43, 44] |         0.2057 | [0.2053, 0.2038, 0.2079] | 0.0021            |    25.2 |            0.2073 |
| dc_lennorm   | [42, 43, 44] |         0.2066 | [0.2078, 0.206, 0.2059]  | 0.0011            |    25.4 |            0.2045 |
| const_dcmean | [42, 43, 44] |         0.2016 | [0.1982, 0.202, 0.2047]  | 0.0033            |    26.4 |            0.2027 |

| family    | A − B                       | diff    | prompt CI          | per seed                              | seed-level t CI    | Holm p   | label                     |
|:----------|:----------------------------|:--------|:-------------------|:--------------------------------------|:-------------------|:---------|:--------------------------|
| primary   | dc_grpo_b0.5 − grpo_b0      | +0.0000 | [-0.0022, +0.0023] | 42: -0.0003, 43: -0.0010, 44: +0.0014 | [-0.0030, +0.0030] | –        | NON-INFERIOR (not better) |
| secondary | dc_lennorm − grpo_b0        | +0.0009 | [-0.0013, +0.0031] | 42: +0.0021, 43: +0.0012, 44: -0.0006 | [-0.0026, +0.0044] | 0.8168   | NON-INFERIOR (not better) |
| secondary | dc_lennorm − dc_grpo_b0.5   | +0.0009 | [-0.0013, +0.0030] | 42: +0.0025, 43: +0.0022, 44: -0.0020 | [-0.0053, +0.0071] | 0.8168   | NON-INFERIOR (not better) |
| secondary | const_dcmean − grpo_b0      | -0.0040 | [-0.0069, -0.0012] | 42: -0.0075, 43: -0.0028, 44: -0.0019 | [-0.0115, +0.0035] | 0.0162   | WORSE                     |
| secondary | dc_grpo_b0.5 − const_dcmean | +0.0040 | [+0.0017, +0.0065] | 42: +0.0071, 43: +0.0018, 44: +0.0032 | [-0.0028, +0.0109] | 0.0032   | BETTER                    |
| secondary | dc_lennorm − const_dcmean   | +0.0050 | [+0.0022, +0.0079] | 42: +0.0096, 43: +0.0040, 44: +0.0012 | [-0.0057, +0.0156] | 0.0010   | BETTER                    |
| secondary | dc_grpo_b0.5 − sft_init     | +0.0752 | [+0.0667, +0.0838] | 42: +0.0748, 43: +0.0733, 44: +0.0774 | [+0.0700, +0.0803] | <0.0001  | BETTER                    |

Label rule fixed in advance: BETTER = CI lower bound > 0 and all three per-seed differences > 0; WORSE = CI upper bound < 0 and all three per-seed differences < 0; NON-INFERIOR = CI lower bound > −0.01. Predictions: P1 held; P2 held; P3 held; P4 held.

**How to read 16b (what is appealing and what is not)**

* **Appealing, and supported:** the penalty that earlier notebooks attributed to DC-GRPO disappears once the corrupted runs are replaced: DC-GRPO equals GRPO (0.2057 vs 0.2057; difference +0.0000, CI [-0.0022, +0.0023], all within ±0.003, far inside the 0.01 non-inferiority margin). Both arms beat the SFT start by +0.075 ROUGE-L in all seeds. In this setting (XSum, 1000 steps, three seeds) the weighting costs nothing measurable.
* **Not a win:** DC-GRPO is not better than GRPO (no label above NON-INFERIOR; the per-seed signs are mixed: 42: -0.0003, 43: -0.0010, 44: +0.0014). The repaired estimator, whose weights actually vary (within-group sd ≈ 0.095, mean exactly 1), is also level with GRPO (+0.0009) — consistent with nb 12's finding that consensus carries little signal.
* **The "BETTER" labels against the constant control need care.** `const_dcmean` (every advantage × 0.85) is *worse* than GRPO (-0.0040, Holm p = 0.016, all three seeds negative), and DC-GRPO beats it (+0.0040, Holm p = 0.0032). But the control's constant (0.85) was calibrated on the SFT policy's rollouts, whereas the original DC weight averaged 0.905 during training, so the control is *not scale-matched*, and `dc_lennorm` has mean 1.0 vs the control's 0.85. The safe statement is "shrinking all advantages by 15 % costs ≈ 0.004 ROUGE-L, and DC-GRPO's weighting does not", not "direction information helps".
* The seed-level t-intervals (df = 2) of every GRPO comparison include 0; with three seeds only large effects could be detected.

Training-time weights of the new runs (`weights_log.txt`): original DC weight mean 0.905, within-group sd 0.045 (as in nb 12); repaired weight mean 1.000, within-group sd 0.096.

---

## 4. Hypothesis status (updated)

| hypothesis | status | note |
|---|---|---|
| H1 +2–5 BLEU over GRPO (FLORES en→bo) | ❌ not supported | all systems < 1 BLEU; no metric above its floor |
| H2 reduced alignment tax vs GRPO | ❌ not supported | no tax either way; DC drifts slightly more in log-prob; adapters unequally trained |
| H3 S3E calibration ρ ∈ [−0.75, −0.65] | ❌ not supported | Tibetan ρ = −0.017; XSum ρ = −0.246 |
| H4 +1.5–2.0 BLEU transfer to Kalamang | ❌ not supported | SFT scores above RL at every k ≥ 1 |
| H5 (post hoc) fewer degenerate loops than GRPO | ⚠️ one clean pair: −3.1 pp [−5.6, −0.6] | 4-gram loops not lower, chrF++ −0.41, shorter outputs; one seed |
| S1 (added) DC-GRPO vs GRPO on XSum | ✅ **non-inferior, not better** | 16b: +0.0000 [−0.0022, +0.0023], 3 clean seeds per arm |
| S2 (added) repaired estimator | ❌ no gain | 16b: +0.0009 [−0.0013, +0.0031] |
| S3 (added) a second language with a valid reward | ❌ none | nb 14 gate |

## 5. What not to claim, and what the paper must still contain

* Do **not** claim that DC-GRPO improves translation quality, reduces the alignment tax, or has calibrated uncertainty. Do not call the loop result "replicated" or "significant across seeds".
* Do **not** quote numbers from nb 11 v4 / 13b / 15 that include the corrupted runs; quote 16a / 16b instead. Quote the SFT-vs-RL contrasts of nb 07/08 only with the unequal-training caveat.
* Human evaluation was **not performed**: remove "human MQM" from the abstract and §6.2 of the proposal text and state it as a limitation.
* AAMAS §7: disclose the AI assistance used in experimental design and analysis (tool, version, prompts). The anonymous supplementary zip must contain code and configs only (≤ 25 MB, no author names, no `/home/...` paths, no `runs/`, `data/`, or the 86 MB `stage0_rollouts.jsonl`).
* The resume bug itself is reportable as a methodological caution (TRL GRPO + PEFT + `resume_from_checkpoint`), with the integrity audit as evidence.

## 6. Source files

`results/run_integrity_audit.json` · `results/xsum_v6_paired.json` (nb 16b) · `results/clean_v6_tibetan.json`, `clean_v6_tibetan_extra.json`, `clean_v6_tibetan_hyps.json` (nb 16a) · `results/xsum_v5_paired.json`, `xsum_v5_calibration.json` (nb 15) · `results/replication_v4_1000.json` (nb 13b) · `results/lang_gate_v4*.json` (nb 14) · `results/mechanism_audit.json` (nb 12) · `results/xsum_v4_*.json`, `gsm8k_control_v4*.json` (nb 11 v4) · `results/alignment_tax_v4.json`, `calibration_v4.json` (nb 08 v4b) · `results/reward_audit.json`, `quality_paired.json`, `floors_and_tibetan_bleu.json`, `loop_*.json` (nb 07 v6) · `results/ablations.csv`, `ablations_posthoc_tests.csv` (nb 06) · `results/final_report_v3.md`, `paper_numbers_v3.json` (nb 09 v3, stale for H5 / S1).
