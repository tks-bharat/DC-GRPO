<div align="center">

### A research project from MATRA Lab · IIT Bhilai

# DC-GRPO
## Learning which directions to trust.

**Conditioning Group-Relative Advantages on Direction Uncertainty  
in Low-Resource Machine Translation**

[![Status: paper in preparation](https://img.shields.io/badge/paper-in_preparation-657b46?style=flat-square)](#publication-status)
[![Method: per-sample conditioning](https://img.shields.io/badge/method-per--sample_conditioning-657b46?style=flat-square)](#the-method)
[![Evidence: audited runs](https://img.shields.io/badge/evidence-audited_runs-657b46?style=flat-square)](#what-the-evidence-supports)

**Tanmay Kumar Shrivastava** ([Google Scholar](https://scholar.google.com/citations?user=jYGL-EoAAAAJ&hl=en)) — First Author · Student Researcher  
Under the guidance of **PI Dr. Rajesh Kumar Mundotiya** ([Google Scholar](https://scholar.google.com/citations?user=jp3MgBAAAAAJ&hl=en))

**MATRA Lab** — Multimodal & Multilingual AI for Translational Research and Applications Lab  
Department of Computer Science and Engineering  
**Indian Institute of Technology (IIT), Bhilai**

[Interactive project page](index.html) · [Research summary](docs/RESEARCH_SUMMARY.md) · [Method code](modules/s3e.py) · [Evidence & provenance](docs/EVIDENCE.md) · [Reproduce](docs/REPRODUCIBILITY.md)

![DC-GRPO method: sample outputs, measure semantic support, condition advantages, and audit the result](assets/method.svg)

</div>

> **The short version:** DC-GRPO scales each sampled output's GRPO advantage by its semantic support within the group. Audited experiments find **XSum parity**, **a one-training-seed lead for less Tibetan repetition**, and important limits on evaluation validity. **They do not establish better translation quality or superiority over GRPO.**

## Publication status

**Paper in preparation.** The manuscript is intentionally not part of this public release. There is no public PDF, DOI, accepted-paper link, or submission claim.

The presentation emphasizes algorithmic understanding, sound empirical checks, mechanism analysis, and reproducibility—research themes relevant to TMLR's scope. **This is an independent project, not a TMLR publication, endorsement, or claim of submission.** Historical notebook text may refer to an earlier venue or proposal; those references do not describe the current publication status.

## The research question

In translation, several outputs can express a source sentence correctly. In low-resource settings, the reward model may also be unreliable. Standard GRPO centers each output's reward against the same group baseline. Should semantically isolated outputs receive updates of the same relative size as well-supported ones?

DC-GRPO asks whether **semantic consensus within a sampled group** is a useful conditioning signal. The work studies not only whether it helps, but **when the experiment can answer that question at all**.

### Contributions

1. **A per-sample, signed-exponent conditioning rule** that contains GRPO as an exact special case.
2. **Reward and metric validity audits:** wrong-content AUC, shuffled-reference floors, and a pre-RL language gate.
3. **A learning-mechanism analysis:** probability collapse, length coupling, and nearly constant advantage weights.
4. **Audited comparisons and a repaired estimator:** clean reruns separate a null finding from an artifact of checkpoint resumption.
5. **A practical run-integrity lesson:** restoring training progress is not sufficient evidence that the policy weights were restored.

## The method

For a prompt, sample a group of outputs, obtain rewards, and compute ordinary GRPO advantages:

$$
\hat A_i=\frac{R_i-\bar R}{\operatorname{std}(R)}.
$$

Let $\ell_i$ be a sequence log-probability, $\tilde p=\operatorname{softmax}(\ell)$ the probability mass over that group, and $S_{ik}\in[0,1]$ the clamped cosine similarity between mean-pooled LaBSE embeddings:

$$
o_i=\sum_{k=1}^{G}S_{ik}\tilde p_k,\qquad
H_i=-\log o_i,\qquad
H_{\mathrm{S3E}}=\sum_i\tilde p_iH_i.
$$

The neighborhood mass $o_i$ measures how much semantic company output $i$ has. DC-GRPO conditions its advantage:

$$
w_i=\operatorname{clip}(o_i^\beta,0.1,3),
\qquad
\hat A_i^{\mathrm{DC}}=w_i\hat A_i.
$$

| Operator | What it does |
|---|---|
| `softmax` | Converts group log-probabilities into nonnegative masses summing to one. |
| $\sum_k S_{ik}\tilde p_k$ | Measures support from all group members, weighted by their probability mass. |
| $-\log(o_i)$ | Converts low support into high direction uncertainty. |
| $o_i^\beta$ | Uses one signed exponent to set how strongly support matters. |
| `clip(…, 0.1, 3)` | Keeps weights positive and bounded. |
| $w_i\hat A_i$ | Changes update size, never its sign. The KL penalty is unchanged. |

- **$\beta>0$:** attenuate isolated outputs; trust convergent directions.
- **$\beta=0$:** all weights equal 1; recover GRPO exactly.
- **$\beta<0$:** amplify isolated outputs, subject to clipping.

**Important:** this rule cannot repair an incorrect reward. An output with an incorrectly positive advantage still has a positive advantage after weighting.

See [the module](modules/s3e.py), [the original trainer](05_dc_grpo_core.ipynb), and [the interactive explorer](index.html#method). The explorer is explicitly illustrative, not experimental data.

## What the evidence supports

![Saved audited results: XSum parity and a limited Tibetan repetition finding](assets/results.svg)

| Question | Audited observation | Interpretation and boundary |
|---|---|---|
| Does it improve a valid-reward task? | XSum ROUGE-L: **0.2057 vs. 0.2057**; DC−GRPO ≈ **+0.0000**, 95% CI **[−0.0022, +0.0023]** | Non-inferior by the −0.01 margin, **not better**. Three clean training seeds, 500 prompts. |
| Does it reduce Tibetan repetition? | Repeated 8-gram rate: **5.4% vs. 8.5%**; **−3.1 pp**, 95% CI **[−5.6, −0.6]**, p = 0.015 | **One clean matched training-seed pair**, 97 sentences, five decoding seeds. Post-hoc hypothesis; not a replicated general result. |
| Can we claim better Tibetan translation? | System-vs-wrong-content COMET-22 AUC ≈ **0.61–0.62**; lexical metrics near shuffled-reference floors | **No supported translation-quality improvement** in this setup. |
| Why is the effect modest? | Tibetan weight mean **0.93**, within-group SD **0.027**, cosine(A, wA) **0.9995** | The original weights barely change the advantage direction. Sequence-sum probabilities nearly collapse onto one output. |
| Does repairing the estimator help? | Repaired−GRPO: **+0.0009**, CI **[−0.0013, +0.0031]** | The repaired estimator also ties GRPO on XSum. |
| Does it reduce alignment tax? | No measurable tax in saved capability probes within declared margins | **No reduction established.** Older adapters had unequal effective training lengths. |

Sources: [clean XSum](results/xsum_v6_paired.json), [clean Tibetan](results/clean_v6_tibetan.json), [reward audit](results/reward_audit.json), [mechanism audit](results/mechanism_audit.json). Full qualifications and source fields: [evidence ledger](docs/EVIDENCE.md).

### Negative results are part of the result

- The original hypotheses of +2–5 BLEU, reduced alignment tax, strong uncertainty calibration, and improved zero-shot transfer are **not supported**.
- No human MQM/DA evaluation was performed.
- Kannada, Nepali, and Wayuunaiki all failed the tested COMET-22 reward gate; **no RL was trained there**.
- Four-gram repetition is not lower in the clean Tibetan comparison. Outputs are shorter; chrF++ is lower, but at the measurement floor.
- The constant-weight control is not scale-matched to DC-GRPO, so it does not isolate a causal benefit of weight variation.

## Run integrity: read before using older results

The tested TRL/PEFT checkpoint path could restore optimizer state, schedule, and step counters **without restoring the learned root policy adapter** when a `ref` sub-adapter was present. A historical audit covered 28 runs, 16 of which had been resumed.

This confounded several early comparisons. An earlier apparent XSum deficit **did not survive audited reruns**. Use [notebook 16a](16a_clean_tibetan_dc_grpo_s43_new.ipynb), [notebook 16b](16b_clean_xsum_dc_reruns_new.ipynb), and their v6 result artifacts for the reported comparisons. These notebooks explicitly restore the policy, guard the restore, and test the resume path.

The original notebooks remain available for transparency. **They are a research record, not a claim that every historical run is valid or every resume path is safe.** The saved [run-integrity audit](results/run_integrity_audit.json) and [notebook evidence report](docs/RESULTS_BY_NOTEBOOK.md) document exclusions.

## Code tour

| Start here | Purpose | Status |
|---|---|---|
| [02 — uncertainty module](02_s3e_uncertainty_module.ipynb) | S3E, neighborhood mass, signed weights, estimator tests | Method implementation |
| [05 — DC-GRPO core](05_dc_grpo_core.ipynb) | Original trainer integration | Historical; affected resume path |
| [12 — mechanism audit](12_mechanism_audit_new_tests.ipynb) | Probability concentration, length coupling, weight behavior | Diagnostics |
| [14 — language gate](14_language_gate_new.ipynb) | Test reward validity before RL | Three failed reward gates |
| [15 — repaired estimator](15_repaired_estimator_xsum_new.ipynb) | Length normalization and constant-weight control | Original DC runs partly superseded |
| [16a — clean Tibetan](16a_clean_tibetan_dc_grpo_s43_new.ipynb) | Safe restore and clean matched-pair experiment | Current comparison |
| [16b — clean XSum](16b_clean_xsum_dc_reruns_new.ipynb) | Audited reruns and three-seed comparisons | Current comparison |
| [modules/s3e.py](modules/s3e.py) | Reusable weighting and uncertainty helpers | Original source |
| [modules/frozen_eval.py](modules/frozen_eval.py) | Loop detector, paired bootstrap, reward/floor checks | Original source |

All **22 source notebooks** are included with outputs and execution counts cleared. Filenames are preserved because the research history uses notebook numbers and paths. Full inventory and source hashes: [release manifest](release-manifest.json).

## Reproducibility

Read [the full guide](docs/REPRODUCIBILITY.md) before launching training.

```bash
# Run from this repository's root. Python 3.10 is the recorded target.
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-comet.txt
python -m jupyter lab .
```

These are **archived environment pins**, not a claim that installation was re-certified on every current platform. Choose a matching CUDA/PyTorch build for your machine. COMET is required for Tibetan reward/evaluation; no proxy metric should silently replace it.

- **Primary setting:** Qwen2.5-3B-Instruct, LoRA rank 64, G = 8, learning rate 2×10⁻⁶, KL coefficient 0.04, DC exponent 0.5.
- **Tibetan:** 500 SFT pairs, 400 RL prompts, 97 held-out sentences; 1,000 steps for the clean pair; max completion length 256.
- **XSum:** 1,000 RL prompts, 500 evaluation prompts, 1,000 steps; max completion length 128; seeds 42/43/44.
- **Recorded hardware:** shared RTX 6000 Ada, 48 GB. Clean 1,000-step runs took about 3 h on XSum and 5 h on Tibetan; wall-clock figures are not controlled benchmarks.
- **Not bundled:** model weights, training checkpoints, raw benchmark text, full rollout logs, third-party reference PDFs, or private manuscript.
- **Notebooks are not a one-click clean rerun.** Later notebooks reuse artifacts from earlier ones. The guide explains prerequisites and the checkpoint defect.

## View or deploy the animated page

Open [index.html](index.html) locally; the page's data is bundled, so no build or network request is needed. Alternatively:

```bash
python3 -m http.server 8000 --bind 127.0.0.1
# Open http://127.0.0.1:8000
```

For GitHub Pages, push the contents of this folder to a repository and enable **Settings → Pages → Source → GitHub Actions**. The included [deployment workflow](.github/workflows/pages.yml) publishes the public release. See [deployment instructions](docs/DEPLOYMENT.md).

**Page features:** centered paper title and large researcher names; light/dark modes with a saved preference; a single continuous, auto-advancing process path through the method (prompt → sample → embed → neighbourhood mass → conditioned advantage → update); an automatic β demonstration with a manual slider; individually animated, notebook-grounded findings drawn as publication-style figures (XSum non-inferiority forest plot, Tibetan rate and paired-difference panels, reward-validity AUC chart, entropy dumbbell, run-integrity columns); each figure labelled conceptual or measured; responsive layout; reduced-motion support; a global pause control; self-hosted Mona Sans, Inter, Plus Jakarta Sans, and Monaspace fonts (OFL); no analytics or external requests. Chart data is regenerated from `results/` with `python3 tools/build_research_data.py`.

The website deliberately has **no code section, source-download links, or code blocks** for now. Source notebooks and modules remain in this repository/package, as requested. This is a presentation choice, not access control: the deployment still serves the public package.

## Cite or discuss

The manuscript is not public yet. If needed, use the explicitly provisional [BibTeX entry](docs/CITATION.bib) or [CITATION.cff](CITATION.cff); do not cite it as a published or accepted paper. For questions or reproducibility reports, use this repository's Issues once hosted. No email address or repository URL has been guessed.

## Rights and third-party material

A distribution license has **not** been chosen for the authors. Public availability alone does not grant an open-source reuse license. Select an appropriate code license and a separate content license, if desired, before advertising this release as open source. Dataset/model licenses and access conditions still apply. See [third-party notices](THIRD_PARTY_NOTICES.md).
