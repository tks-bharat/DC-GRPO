"""Post-hoc analysis helpers for the FROZEN DC-GRPO runs (nbs 04-06 are never re-run).

Everything here reads artifacts already written to results/ and runs/ (hypotheses,
per-sentence scores, rollout logs, train_meta.json). No policy is trained or sampled;
the only optional GPU use is scoring saved text with COMET-22 in `reward_audit`.

Integrity rules: no number is invented, every comparison is paired, every CI is
reported with its p-value, and a family of comparisons gets a Holm correction.
"""
import json
import re
from pathlib import Path

import numpy as np

RESULTS = Path("results")

_SHAD = {"\u0f0d", "\u0f0e"}


def _syllables(text):
    return [s for s in re.split(r"[\u0f0b\s]+", text) if s and s not in _SHAD]


def has_repeated_ngram(text, n=8, min_repeats=2):
    """Same tsheg/whitespace-aware detector as nb 07 (primary: n=8, >=2 repeats)."""
    syls = _syllables(text)
    seen = {}
    for i in range(len(syls) - n + 1):
        gram = tuple(syls[i:i + n])
        seen[gram] = seen.get(gram, 0) + 1
        if seen[gram] >= min_repeats:
            return True
    return False


def loop_flags(texts, n=8):
    return np.array([float(bool(t and t.strip()) and has_repeated_ngram(t, n)) for t in texts])


def load_eval(bench="flores-en-bod", n=None):
    p = Path(f"data/{bench}_eval.jsonl")
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    rows = rows[:n] if n else rows
    return [r["src"] for r in rows], [r["tgt"] for r in rows]


def paired_bootstrap(a, b, n_boot=10000, seed=0):
    """Paired bootstrap of mean(a) - mean(b) over sentences (same resamples for every call)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = np.random.default_rng(seed).integers(0, len(a), size=(n_boot, len(a)))
    d = (a[idx] - b[idx]).mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return {"diff": float(a.mean() - b.mean()), "ci95": [float(lo), float(hi)], "p": float(p)}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def mcnemar_exact(a_flags, b_flags):
    """Exact two-sided McNemar on paired binary outcomes (discordant-pair binomial test)."""
    from scipy.stats import binomtest
    a, b = np.asarray(a_flags) > 0, np.asarray(b_flags) > 0
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    k = only_a + only_b
    p = 1.0 if k == 0 else float(binomtest(only_a, k, 0.5).pvalue)
    return {"only_first": only_a, "only_second": only_b, "p": p}


def _texts(path):
    d = json.loads(Path(path).read_text())
    return d["texts"] if isinstance(d, dict) else d


def pooled_loop_table(runs=("SFT_only", "GRPO_baseline", "DC-GRPO"), n=8, seeds=(1, 2, 3, 4),
                      n_boot=10000, seed=0):
    """Loop rate pooled over every saved sampled decoding (seed 42 file + extra seeds).

    Bootstrap resamples SENTENCES (the unit of the paired design) and averages the
    per-sentence loop fraction over decoding seeds, so seeds are not treated as
    independent test sentences.
    """
    d = RESULTS / "rep_texts"
    per_sentence = {}
    for r in runs:
        files = [d / f"{r}_sampled.json"] + [d / f"{r}_sampled_seed{s}.json" for s in seeds]
        mats = [loop_flags(_texts(f), n) for f in files if f.exists()]
        per_sentence[r] = np.mean(mats, axis=0)
        per_sentence[r + "|n_decodings"] = len(mats)
    out = {"n_gram": n, "rates": {}, "diffs": {}}
    for r in runs:
        out["rates"][r] = {"rate": float(per_sentence[r].mean()),
                           "n_decodings": per_sentence[r + "|n_decodings"]}
    pairs = [("DC-GRPO", "GRPO_baseline"), ("DC-GRPO", "SFT_only"), ("GRPO_baseline", "SFT_only")]
    keys, ps = [], []
    for a, b in pairs:
        if a in per_sentence and b in per_sentence:
            res = paired_bootstrap(per_sentence[a], per_sentence[b], n_boot, seed)
            out["diffs"][f"{a} - {b}"] = res
            keys.append(f"{a} - {b}")
            ps.append(res["p"])
    for k, adj in zip(keys, holm(ps)):
        out["diffs"][k]["p_holm"] = adj
    return out


def comet_scores(model, srcs, hyps, refs, batch_size=8, gpus=1):
    data = [{"src": s, "mt": h, "ref": r} for s, h, r in zip(srcs, hyps, refs)]
    return np.asarray(model.predict(data, batch_size=batch_size, gpus=gpus)["scores"], float)


def auc_greater(pos, neg):
    """P(pos > neg) over all pairs (ties count 1/2) - a rank-based discrimination score."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def loop_control(ref, n_copies=4):
    """Synthetic degenerate output: the first clause of the reference repeated.

    Used ONLY as a labelled control for the reward audit (never as a result)."""
    clause = re.split(r"[\u0f0d\u0f0e]", ref)[0].strip() or ref
    return (clause + "\u0f0d ") * n_copies


def reward_audit(comet, srcs, refs, hyps_by_system, seed=0, gpus=1):
    """Real-pair validity check of COMET-22 as a reward for en->bod.

    Controls (all use REAL source/reference pairs from the held-out eval file):
      ceiling    mt = its own reference                     (should score high)
      shuffled   mt = a DIFFERENT sentence's reference      (wrong content; should score low)
      loop       mt = first reference clause repeated 4x    (degenerate; should score low)
      systems    mt = each model's sampled translation
    Reports raw COMET and the squashed value (s+1)/2 that reward_fn used in training.
    """
    rng = np.random.default_rng(seed)
    n = len(refs)
    perm = rng.permutation(n)
    while (perm == np.arange(n)).any():          # derangement: no sentence maps to itself
        perm = rng.permutation(n)
    texts = {
        "ceiling": list(refs),
        "shuffled": [refs[j] for j in perm],
        "loop": [loop_control(r) for r in refs],
        **{f"system:{k}": v for k, v in hyps_by_system.items()},
    }
    raw = {k: comet_scores(comet, srcs, v, refs, gpus=gpus) for k, v in texts.items()}
    out = {"n": n, "raw_mean": {k: float(v.mean()) for k, v in raw.items()},
           "squashed_mean": {k: float(np.clip((v + 1) / 2, 0, 1).mean()) for k, v in raw.items()}}
    out["auc_ceiling_gt_shuffled"] = auc_greater(raw["ceiling"], raw["shuffled"])
    out["auc_ceiling_gt_loop"] = auc_greater(raw["ceiling"], raw["loop"])
    out["auc_system_gt_shuffled"] = {k[7:]: auc_greater(v, raw["shuffled"])
                                     for k, v in raw.items() if k.startswith("system:")}
    out["auc_system_gt_loop"] = {k[7:]: auc_greater(v, raw["loop"])
                                 for k, v in raw.items() if k.startswith("system:")}
    return out, raw


# ---------------------------------------------------------------------------------------------
# Tibetan-aware lexical metrics, shuffled-reference floors and fast corpus-level bootstrap
# ---------------------------------------------------------------------------------------------
def syllable_text(text):
    """Tsheg/whitespace-split syllables rejoined with spaces, so word-level BLEU sees Tibetan syllables."""
    return " ".join(_syllables(text))


def derangement(n, rng):
    perm = rng.permutation(n)
    while (perm == np.arange(n)).any():
        perm = rng.permutation(n)
    return perm


def make_metrics():
    """chrF++ (word_order=2), syllable-level BLEU and character-level BLEU, all via sacrebleu."""
    from sacrebleu.metrics import BLEU, CHRF
    return {"chrf": (CHRF(word_order=2), lambda t: t),
            "syl_bleu": (BLEU(tokenize="none"), syllable_text),
            "char_bleu": (BLEU(tokenize="char"), lambda t: t)}


def _segment_stats(metric, prep, hyps, refs):
    return np.asarray(metric._extract_corpus_statistics([prep(h) for h in hyps], [[prep(r) for r in refs]]), float)


def corpus_score(name, hyps, refs):
    metric, prep = make_metrics()[name]
    return float(metric.corpus_score([prep(h) for h in hyps], [[prep(r) for r in refs]]).score)


def corpus_bootstrap(name, hyp_sets, refs, n_boot=10000, seed=0):
    """Bootstrap corpus-level scores of several systems over the SAME resampled sentences.

    Uses per-segment sufficient statistics (sum over resampled segments, then the metric's own
    corpus formula), so 10,000 resamples take seconds instead of tens of minutes.
    hyp_sets: {system: [hyp,...]}. Returns {system: np.ndarray(n_boot)} and the point scores.
    """
    metric, prep = make_metrics()[name]
    n = len(refs)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    boots, points = {}, {}
    for k, hyps in hyp_sets.items():
        st = _segment_stats(metric, prep, hyps, refs)                    # (n_segments, n_stats)
        points[k] = float(metric._compute_score_from_stats(list(st.sum(0))).score)
        boots[k] = np.array([metric._compute_score_from_stats(list(st[ix].sum(0))).score for ix in idx])
    return boots, points


def shuffled_floor(name, refs, n_perm=50, seed=0):
    """Score of 'translating' with another sentence's reference: the no-translation floor."""
    rng = np.random.default_rng(seed)
    vals = [corpus_score(name, [refs[j] for j in derangement(len(refs), rng)], refs) for _ in range(n_perm)]
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)),
            "n_perm": n_perm}


def sentence_cluster_diff(values, flags, n_boot=10000, seed=0):
    """Mean(value | flag=1) - mean(value | flag=0), resampling SENTENCES (all systems for a sentence move together).

    values, flags: arrays (n_systems, n_sentences). Resamples with zero flagged outputs are dropped.
    """
    V, F = np.asarray(values, float), np.asarray(flags, float)
    n = V.shape[1]
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    yes_n, yes_d = (V * F)[:, idx].sum((0, 2)), F[:, idx].sum((0, 2))
    no_n, no_d = (V * (1 - F))[:, idx].sum((0, 2)), (1 - F)[:, idx].sum((0, 2))
    ok = (yes_d > 0) & (no_d > 0)
    d = yes_n[ok] / yes_d[ok] - no_n[ok] / no_d[ok]
    point = float((V * F).sum() / F.sum() - (V * (1 - F)).sum() / (1 - F).sum())
    return {"n_loop": int(F.sum()), "n_clean": int((1 - F).sum()), "loop_mean": float((V * F).sum() / F.sum()),
            "clean_mean": float((V * (1 - F)).sum() / (1 - F).sum()), "diff": point,
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "n_valid_boot": int(ok.sum())}
