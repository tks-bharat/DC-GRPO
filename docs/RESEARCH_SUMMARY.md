# DC-GRPO: a public research summary

**Conditioning Group-Relative Advantages on Direction Uncertainty in Low-Resource Machine Translation**

**Status:** paper in preparation. This summary is not the private manuscript, a peer-reviewed article, or a submission announcement.

**First author:** Tanmay Kumar Shrivastava, Student Researcher.  
**Guidance:** PI Dr. Rajesh Kumar Mundotiya.  
**Research home:** MATRA Lab (Multimodal & Multilingual AI for Translational Research and Applications Lab), Department of Computer Science and Engineering, Indian Institute of Technology (IIT), Bhilai.

## The problem

Group Relative Policy Optimization (GRPO) trains a policy using rewards relative to a group of sampled answers. Translation makes this interesting: several answers may be valid, and low-resource rewards may not reliably identify them.

The question is not simply “can we increase a metric?” It is: **can semantic support within a sampled group improve credit assignment, and can the evaluation actually distinguish a useful change?**

## The idea

For each sampled output, compute its similarity to every output in the group. Weight those similarities by the group's probability distribution. The resulting neighborhood mass, $o_i$, measures semantic support.

Multiply the ordinary GRPO advantage by a positive, bounded power of this support:

$$
o_i=\sum_kS_{ik}\tilde p_k,\quad
\tilde p=\operatorname{softmax}(\ell),\quad
\hat A_i^{DC}=\operatorname{clip}(o_i^\beta,0.1,3)\hat A_i.
$$

Here $S$ is clamped cosine similarity of mean-pooled LaBSE embeddings. The original implementation uses sequence-sum log-probabilities for $\ell$.

Positive β attenuates isolated outputs. Zero β is exactly GRPO. Negative β amplifies isolated outputs. The weights never change the sign of the advantage, so the method does not correct a wrong reward. The clipped policy objective uses weighted advantages; the KL penalty stays unchanged.

## The study

The main setting is deliberately data-scarce English→Tibetan translation: a 3B Qwen2.5-Instruct policy, LoRA rank 64, 500 supervised pairs, 400 RL prompts, and 97 held-out sentences. The clean matched comparison uses 1,000 RL steps and one training seed per arm.

XSum summarization is a control with a meaningful reward, ROUGE-L F1: 1,000 RL prompts, 500 evaluation prompts, 1,000 steps, and three training seeds per arm.

The study includes validity checks, mechanism diagnostics, capability probes, estimator controls, and a checkpoint audit—not just a final-score table.

## Findings

### 1. Quality claims require a valid measuring instrument

In the tested Tibetan setting, COMET-22 ranks system outputs above wrong-content text only about 61–62% of the time. Lexical scores lie near shuffled-reference floors. Those measurements cannot support a Tibetan translation-quality improvement claim.

A separate pre-RL gate also fails for Kannada, Nepali, and Wayuunaiki under the tested COMET-22 criterion. No RL was trained in those three languages.

### 2. A clean valid-reward test gives a null

XSum reaches ROUGE-L 0.2057 for both DC-GRPO and GRPO after rounding. DC−GRPO is approximately +0.0000, with a paired-bootstrap 95% CI [−0.0022, +0.0023]. The seed-level t interval is [−0.0030, +0.0030].

The declared non-inferiority margin is −0.01. The evidence supports **non-inferiority, not superiority or exact equivalence**.

### 3. A behavioral signal deserves replication, not promotion

In one clean matched Tibetan training-seed pair, repeated 8-gram rate falls from 8.5% to 5.4%: −3.1 percentage points, 95% CI [−5.6, −0.6], p ≈ 0.015.

This is a post-hoc hypothesis. Five decoding seeds do not replace independent training seeds. Four-gram repetition is not lower; outputs are shorter and chrF++ is lower but remains at the floor. No human evaluation was performed. The result is a directional lead, not a general quality claim.

### 4. Mechanism analysis explains the small change

The original group probabilities nearly collapse onto one sample. That sample is the shortest in 67% of Tibetan groups. Weights average about 0.93 with within-group SD 0.027; cosine similarity between the original and weighted advantage vectors is 0.9995.

The method is therefore close to a mild rescaling in this setting. A repaired estimator using length-normalized probabilities, relative consensus, and group-mean normalization produces more varied weights but still ties GRPO on XSum: +0.0009, CI [−0.0013, +0.0031].

A constant-0.85 control is somewhat worse, but is not scale-matched to DC-GRPO, so the causal explanation is unresolved.

### 5. Training integrity changed the conclusion

The tested checkpoint loader restored training progress without restoring the learned policy adapter when a second `ref` adapter was present. A historical audit found 16 resumed runs among 28 examined.

The later notebooks explicitly load the policy adapter, check it against the checkpoint, and test resumption. Clean reruns eliminated the earlier apparent XSum deficit. Only the later audited comparisons support the headline findings.

## What was not demonstrated

- Better Tibetan translation quality or a +2–5 BLEU gain.
- Reduced alignment tax. Saved probes show no measurable tax within their margins, but use older adapters with unequal effective training lengths.
- The originally targeted strong uncertainty-quality calibration.
- Improved zero-shot Kalamang transfer.
- Human-judged improvements, broader model-size generality, or a replicated Tibetan training-seed effect.

## Why this work matters

The useful outcome is not a claimed state-of-the-art score. It is an empirical account of how a semantic conditioning rule behaves, why it is nearly inert in one configuration, and how measurement and checkpoint defects can alter a research conclusion.

The broader lessons are practical:

1. Validate the reward before paying for RL.
2. Inspect what a weighting rule actually does to the update.
3. Verify model weights after resume, not just step counters.
4. Keep null results, failed hypotheses, and post-hoc findings visibly separate.

## Next decisive experiments

Independent multi-seed Tibetan replication; human MQM judgments with at least two Tibetan annotators; a language that passes the reward gate; and multiple-reference tasks with trustworthy rewards.

## Public materials

[Method source](../modules/s3e.py) · [Clean Tibetan](../results/clean_v6_tibetan.json) · [Clean XSum](../results/xsum_v6_paired.json) · [Evidence ledger](EVIDENCE.md) · [Reproducibility](REPRODUCIBILITY.md)
