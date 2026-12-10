# Rights and third-party notices

## This release

The authors have not selected a distribution license in this package. The absence of a license does not grant permission to reuse, modify, or redistribute the authors' code or text beyond applicable law and platform terms. Choose a code license and, if appropriate, a separate content license before describing the repository as open source.

Authorship and institutional attribution follow the supplied project information. The PI is identified as providing guidance; no unconfirmed co-authorship, detailed contribution split, funding, or institutional endorsement is asserted.

## Dependencies and research inputs

The notebooks refer to external software, models, and datasets, including:

- PyTorch, Hugging Face Transformers, TRL, PEFT, Datasets, and bitsandbytes.
- Qwen2.5-3B-Instruct and LaBSE.
- COMET / xCOMET and MetricX.
- FLORES-200, AmericasNLP, XSum, SSA-MTE, Kalamang/MTOB, and capability benchmarks.
- NumPy, SciPy, scikit-learn, pandas, matplotlib, sacreBLEU, and ROUGE.

Each dependency remains subject to its own license, model card, dataset terms, and access conditions. Mention here is not a redistribution license or endorsement. See the notebook source and upstream providers for exact terms.

No raw datasets, training/model weights, upstream MetricX checkout, third-party research PDFs, or venue templates are redistributed in this release. The website uses local CSS/JavaScript/SVG assets and embeds no third-party runtime libraries.

## Bundled fonts

The page self-hosts these unmodified variable WOFF2 fonts in `assets/fonts/`, each under the SIL Open Font License 1.1 (license text alongside each font):

| Font | Copyright holder | License file |
| --- | --- | --- |
| Inter | The Inter Project Authors | `assets/fonts/LICENSE-Inter.txt` |
| Mona Sans | GitHub | `assets/fonts/LICENSE-MonaSans.txt` |
| Plus Jakarta Sans | The Plus Jakarta Sans Project Authors | `assets/fonts/LICENSE-PlusJakartaSans.txt` |
| Monaspace Neon | GitHub | `assets/fonts/LICENSE-Monaspace.txt` |

## Conceptual attribution

GRPO builds on DeepSeekMath; similarity-sensitive entropy draws on S3E and similarity-sensitive diversity/entropy work. LaBSE supplies the semantic embedding approach in the recorded experiments. The DC-GRPO rule and empirical study are presented alongside, not as replacements for, these foundations. The private manuscript contains the full scholarly bibliography; this release does not redistribute reference-paper text.
