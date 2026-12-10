# Reproducibility and notebook map

## What you can reproduce from this release

1. **Without training:** inspect the source, render the local website, and verify its charts against the bundled aggregate JSON.
2. **With external data/models and GPU compute:** recreate the notebook pipeline, then rerun the later audited experiments.
3. **Not from aggregate JSON alone:** regenerate per-sentence confidence intervals, missing raw rollout diagnostics, or checkpoint distances. Those require the original lower-level artifacts or newly regenerated equivalents.

This is a source-and-aggregate-results release, **not a complete checkpoint archive**. GPU training was not rerun as part of website preparation.

## Environment

The research records Python 3.10 and a shared RTX 6000 Ada with 48 GB memory. The COMET-compatible dependency set is in [`requirements-comet.txt`](../requirements-comet.txt). It includes TRL 1.13.0, PEFT 0.21.0, PyTorch 2.11.0, transformers 4.56.2, and COMET 2.2.7 as archived pins.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-comet.txt
python -m jupyter lab .
```

Choose a CUDA-compatible PyTorch wheel using the official PyTorch installation instructions. The pins are the saved environment specification; this release does not claim that all pins were freshly installed and certified on every operating system.

The plain [`requirements.txt`](../requirements.txt) is an alternative plumbing environment, **not an additional constraints file to stack on top** of the COMET set. COMET and its transformers/numpy restrictions make the COMET set the relevant choice for MT training/evaluation. The archived notebook 00 installs broader dependencies before the COMET set; when following that notebook, ensure the final environment satisfies `requirements-comet.txt` and inspect `pip check`.

### Portability notes

- **Launch kernels with the repository root as the working directory.** Notebook paths such as `runs/…`, `results/…`, and `modules/…` are relative to that root.
- Some original notebooks contain an optional, machine-specific `libnvJitLink` preload path. It is a historical local workaround, not a portable installation requirement. Inspect these cells and adapt/remove the local preload for your CUDA installation before executing them.
- Some older markdown references filenames without their current `_fixed` / `_new_tests` suffixes. Use the actual files listed below; do not assume those old links are present.
- Model/data access may require Hugging Face authentication. Use an interactive login or environment/secret mechanism; never commit a token.
- MetricX evaluation imports the upstream `metricx` source. The evaluation notebook can clone it. If needed, clone `https://github.com/google-research/metricx` into `metricx/` and follow its license and dependencies.
- No benchmark text is bundled. Obtain data from original providers and respect their access and redistribution conditions.

## A safe reading order

| Stage | Actual notebook | Prerequisite / caution |
|---|---|---|
| Setup | [00](../00_environment_setup.ipynb) | Inspect archived dependency installation steps first. |
| Data | [01](../01_data_download_and_prep.ipynb) | Downloads and splits benchmarks; check current upstream availability. |
| Estimator | [02](../02_s3e_uncertainty_module.ipynb) | Builds the reusable module; calibration demonstration is synthetic and not a result. |
| SFT | [03](../03_sft_warmup.ipynb) | Needs prepared data; creates SFT adapter. |
| Original GRPO | [04 fixed v3](../04_grpo_baseline_fixed_v3.ipynb) | Historical resume defect; uninterrupted reproduction or reviewed safe restore required. |
| Original DC-GRPO | [05](../05_dc_grpo_core.ipynb) | Historical resume defect; see 16a/16b before resuming. |
| Stage-0 diagnostics | [10 fixed v2](../10_stage0_diagnostics_fixed_v2%20%281%29.ipynb) | Requires the full rollout log from 04, not bundled. Run before interpreting ablation skips. |
| Ablations | [06 fixed v3](../06_ablations_fixed_v3.ipynb) | Many original runs are affected; not a clean confirmatory sweep. |
| Metric validity | [07 v6](../07_evaluation_automatic_v6_new_tests.ipynb) | Requires generated hypotheses/adapters; supplies floors and validity tests. |
| Capability / calibration | [08 v4b](../08_alignment_tax_and_calibration_v4b_new_tests.ipynb) | Original adapters have unequal effective training lengths. |
| Historical aggregation | [09 v3](../09_final_results_and_report_v3_new_tests.ipynb) | Can contain superseded loop/XSum verdicts; does not override v6. |
| XSum / GSM8K | [11 v4](../11_second_domain_xsum_gsm8k_v4_new_tests.ipynb) | Creates baseline and comparison runs; affected DC arms replaced by 16b. |
| Mechanism | [12](../12_mechanism_audit_new_tests.ipynb) | Requires logged rollouts / per-sample data; aggregates are bundled. |
| Tibetan direction check | [13b](../13b_seed_direction_check_tibetan_1000steps_new.ipynb) | GRPO seed 43 clean; original DC arm invalid. |
| Language gate | [14](../14_language_gate_new.ipynb) | SFT only; no RL in the three failed languages. |
| Estimator repair | [15](../15_repaired_estimator_xsum_new.ipynb) | Two original repaired-estimator DC arms replaced by 16b. |
| Clean Tibetan | [16a](../16a_clean_tibetan_dc_grpo_s43_new.ipynb) | Needs SFT and the clean seed-43 GRPO from 13b. Includes explicit safe restore. |
| Clean XSum | [16b](../16b_clean_xsum_dc_reruns_new.ipynb) | Reuses valid 11/15 arms plus four new DC runs. Includes explicit safe restore. |

Older duplicate variants are retained as source history, not recommended entry points. The manifest lists all 22 notebooks.

## Fresh training is not “run 16b first”

Later notebooks reuse earlier datasets, SFT checkpoints, baseline adapters, calibration choices, and saved evaluations. The aggregate files let you inspect the conclusion without training, but do not supply those prerequisites.

For a fresh experiment:

1. Review dataset splits, generation settings, dependency pins, and hardware budget.
2. Generate data and the SFT warm start.
3. Inspect the resume defect and the explicit restore/guard/self-test in 16a/16b **before launching any resumable RL job**.
4. Generate the clean baseline/control prerequisites needed by the selected later notebook.
5. Run clean comparisons with matching budgets and fixed seeds.
6. Re-audit adapter restoration, log restarts, KL behavior, and final distance from SFT.
7. Recompute evaluation, floors, paired tests, and across-seed summaries.

Do not silently resume an older trainer and assume the result is valid. The older source is intentionally not rewritten here, because doing so would change the historical experiment record.

## Statistical protocol

- **XSum:** greedy ROUGE-L F1, 500 held-out prompts, seeds 42/43/44; paired bootstrap with 10,000 resamples plus per-seed differences and a seed-level t interval.
- **Non-inferiority:** CI lower bound exceeds −0.01 ROUGE-L. “Better” additionally requires the CI above zero and a positive difference for every seed.
- **Tibetan:** 97 sentences, sampled decoding, temperature 0.7, max 256 tokens; five decoding seeds averaged within sentence before paired bootstrap.
- **Loop definition:** an 8-gram of Tibetan syllables appears at least twice. This is a behavioral detector, not a translation-quality metric.
- **Reward gate:** COMET-22 system-vs-wrong-content AUC ≥ 0.75 and chrF++ above every shuffled-reference draw.
- **Alignment probes:** saved MMLU abstract-algebra (n=95), four-option GSM8K (n=292), HellaSwag (n=300), accuracy and gold-answer log-probability, margins ±5 pp and ±0.05 nats. These are limited probes with the older-adapter caveat.

The DC exponent `BETA_DC` / `gate_beta` is **not** TRL's `GRPOConfig.beta`, which is the KL coefficient.

## Data/model entry points

- [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
- [FLORES-200](https://github.com/facebookresearch/flores): the recorded split is 500/400/97 from dev, not the hidden test set.
- [AmericasNLP 2025](https://github.com/americasnlp/americasnlp2025)
- [XSum](https://huggingface.co/datasets/EdinburghNLP/xsum)
- [LaBSE](https://huggingface.co/sentence-transformers/LaBSE)
- [COMET-22](https://huggingface.co/Unbabel/wmt22-comet-da)
- [MetricX](https://github.com/google-research/metricx)

No human evaluation data is included because no human evaluation was performed.

## Interpreting the bundled files

JSON artifacts are strict JSON, with non-finite sentinels replaced by `null`. Numeric measurements are otherwise unchanged. The release manifest records source and released checksums, and indicates cleared notebook outputs.

Do not execute the website or publication packaging as though it were a new training replication. Website validation establishes working interactions and faithful presentation of the saved evidence, not an independent scientific replication.
