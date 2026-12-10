# Claims, boundaries, and provenance

The public page uses the later audited result files. Original proposals, historical reports, and reset-affected runs do not override those files.

This release presents **saved research evidence**. Packaging and website validation are not a new independent reproduction of model training.

## Headline measurements

| Claim or visualization | Source and fields | Boundary |
|---|---|---|
| XSum means and seed dots | [`xsum_v6_paired.json`](../results/xsum_v6_paired.json), `table` → `arm`, `ROUGE-L`, `per seed` | Three training seeds except the zero-RL SFT control. Seed dots are observations, not error bars. |
| DC−GRPO CI and non-inferiority | Same file, `comparisons`, A=`dc_grpo_b0.5`, B=`grpo_b0`: `diff`, `ci95`, `per_seed_diff`, `seed_t_interval`, `label` | CI is paired-bootstrap evidence; a separate t interval describes uncertainty across three training seeds. Non-inferiority margin 0.01. |
| Repaired-estimator tie | Same file, A=`dc_lennorm`, B=`grpo_b0` | One repaired configuration, three clean seeds. Not evidence of improvement. |
| Tibetan 8-gram bars | [`clean_v6_tibetan.json`](../results/clean_v6_tibetan.json), `rates` → `sft`, `grpo_b0_s43`, `dc_grpo_b0.5_s43` | Excludes the file's historical seed-42 entries. One training seed per arm; five decoding seeds. Values displayed as percentages. |
| Tibetan paired difference | Same file, `comparisons` → `DC-GRPO s43 (new, clean) - GRPO s43 (clean)` | Sentence-level paired bootstrap averaging decodings; post-hoc hypothesis. |
| Tibetan side effects | [`clean_v6_tibetan_extra.json`](../results/clean_v6_tibetan_extra.json) | Four-gram repetition, output length, and lexical-score caveats accompany the 8-gram finding. |
| Tibetan COMET-22 AUC | [`reward_audit.json`](../results/reward_audit.json), `auc_system_gt_shuffled` | Specific output-vs-wrong-content discrimination task, not a universal metric-validity theorem. |
| Lexical metric floor | [`floors_and_tibetan_bleu.json`](../results/floors_and_tibetan_bleu.json) | Shuffled-reference floors, not random-text scores. |
| Language-gate bars | [`lang_gate_v4.json`](../results/lang_gate_v4.json), `languages` → each language → `comet22.auc_system_gt_wrong` | Passing additionally needs chrF++ above all shuffled draws. No RL in these three languages. |
| Weight mean, SD, probability entropy, vector cosine | [`mechanism_audit.json`](../results/mechanism_audit.json), `per_source` → `Tibetan, baseline rollouts (nb04 log)` / `XSum, sft_init (no RL)` | Original logged Tibetan rollouts and XSum SFT-policy samples, not all clean v6 training trajectories. |
| Resume audit | [`run_integrity_audit.json`](../results/run_integrity_audit.json), `runs` and `cause` | Historical audit of 28 runs; 16 had been resumed. The defect was verified directly in the tested software configuration. |
| Alignment/capability caveat | [`alignment_tax_v4.json`](../results/alignment_tax_v4.json), plus the historical notebook report | Older adapters, unequal effective training lengths. No measurable tax within stated margins does not establish a reduction. |

## Exact headline values

- XSum DC−GRPO: `0.00002006292293196965`.
- XSum CI: `[-0.002237287637032583, 0.0022747926076568644]`.
- XSum seed t interval: `[-0.0029980900786221163, 0.0030382159244860527]`.
- Tibetan GRPO loop rate: `0.0845360824742268`.
- Tibetan clean DC loop rate: `0.053608247422680416`.
- Tibetan clean DC−GRPO: `-0.030927835051546393`.
- Tibetan CI: `[-0.05567010309278351, -0.006185567010309279]`.
- Tibetan p: `0.0146`.

The page rounds for readability. Percentages multiply rates by 100; percentage-point differences multiply differences by 100. No relative-percent improvement is used as a headline.

## Figure semantics

Each figure is labelled on the page as either **conceptual** (explains the method) or **measured** (drawn from saved results).

**Conceptual**

- The **process path** (prompt → sample → embed → neighbourhood mass → direction-conditioned advantage → update) is an illustrative pipeline. Its glyphs (sample tokens, the 8×8 similarity heatmap, the A vs. wA bars) are generated shapes, not embeddings or rollout data.
- The **β explorer** uses manually chosen neighbourhood masses 0.90, 0.60, and 0.20. Its automatic demonstration cycles through β = 0, +0.5, and −0.5; changing the slider stops the cycle. It computes the real clipping/power formula, but is not a measured result.
- Neighbourhood mass is not guaranteed to identify correctness. Consensus can agree on the wrong answer.

**Measured** (values come from [`assets/research-data.js`](../assets/research-data.js), generated from `results/`)

| Figure | Encoding | Source |
| --- | --- | --- |
| XSum forest plot | paired Δ ROUGE-L F1 per arm; thick bar = paired bootstrap 95% CI, thin capped bar = training-seed t-interval, diamonds = per-seed differences; shaded zone = beyond the −0.01 non-inferiority margin | `results/xsum_v6_paired.json` |
| Tibetan panels | A: repeated 8-gram rate per arm; B: paired DC-GRPO − GRPO differences in percentage points with 95% bootstrap CIs over 97 sources | `results/clean_v6_tibetan.json`, `results/clean_v6_tibetan_extra.json` |
| Reward-validity chart | COMET-22 AUC of true vs. shuffled content, with chance (0.5) and the 0.75 gate; Tibetan audit rows are point estimates, gate rows show 95% bootstrap CIs | `results/reward_audit.json`, `results/lang_gate_v4.json` |
| Mechanism dumbbell | entropy of p̃ across the group under sequence-sum vs. length-normalised log-probabilities, against the uniform ceiling ln 8 | `results/mechanism_audit.json` |
| Run-integrity columns | effective vs. nominal training steps for 28 runs; resumed runs highlighted | `results/run_integrity_audit.json` |

Training-seed markers are not confidence intervals. **Animated reveals** draw saved final measurements (intervals grow outward from the point estimate); they are not training dynamics or newly sampled outcomes, and numeric labels never count up. Reduced motion or the global pause control shows every figure in its final state.

## Notebook wording used on the page

Short excerpts are attributed to the notebook that contains them:

- Notebook 16b, primary comparison output: “NON-INFERIOR (not better)”.
- Notebook 16a, experiment rationale: “one clean matched pair”.
- Notebook 14, motivation: “Before spending GPU-days on another language”.
- Notebook 16b, checkpoint explanation: “the policy adapter at the root is never loaded”.
- Notebook 09 v3, evidence-reporting rule: “ties are reported as ties”.

The last excerpt is a reporting principle, **not adoption of notebook 09's older XSum/loop verdicts**. All numerical headline comparisons still use the later audited v6 results. Researcher attribution identifies Tanmay Kumar Shrivastava as first author and Dr. Rajesh Kumar Mundotiya as PI providing guidance; it does not invent an unconfirmed co-author list.

## Release transformations

Original notebook code and markdown are preserved. Outputs, execution counts, and notebook/cell metadata other than cell IDs, language, and kernel declarations are removed to prevent accidental release of local execution details and reduce repository size.

Result JSON is serialized as strict JSON. Non-finite numeric sentinels, such as a single-seed SD recorded as `NaN`, become `null`; finite measurements are unchanged. The manifest records input and released hashes.

[`assets/research-data.js`](../assets/research-data.js) contains only the finite aggregate values needed by the page. It is bundled as a script so local `file://` previews do not depend on fetch permissions. It is generated, not hand-edited: run `python3 tools/build_research_data.py` to rebuild it from `results/`.

## Explicitly not distributed

Private manuscript and LaTeX; third-party paper PDFs and venue templates; raw benchmark text; generated translation/summary text collections; training checkpoints and optimizer state; full rollout logs; local caches; nested Git histories; credentials; machine-specific run metadata.

The source directory was inventoried, including all 22 notebooks, authored modules, preparation scripts, result artifacts, and run metadata. Large binary checkpoints and third-party PDFs are not treated as public deliverables or reproduced on the website. See [`release-manifest.json`](../release-manifest.json) for the actual packaged files.
