"""S3E direction-uncertainty module (DC-GRPO, paper Eqs. 4-6 + ablations).

Signed-beta family (paper Sec. 4.3):
    w_i(beta) = ( sum_k S(y_i, y_k) * p~_k )^beta,  beta in R
    beta > 0  -> DC-GRPO (trust convergent directions, attenuate isolated ones)
    beta = 0  -> GRPO (all weights 1)
    beta < 0  -> diversity bonus (DRA/MMR-style), weights clipped to [W_MIN, W_MAX]

All weights are PER-SAMPLE (Eq. 5-6): the group-scalar form exp(-beta*H) is kept
only as `gate()` for the `group_scalar` ablation (Table 6, "Isn't this SEED-GRPO?").
"""
import math
import torch
import torch.nn.functional as F

# Clip range for the signed family (paper Sec. 4.3: weights clipped to
# [w_min, w_max] for stability when beta < 0; also guards degenerate tiny mass).
W_MIN = 0.1
W_MAX = 3.0


@torch.no_grad()
def embed_translations(translations, tokenizer, encoder, device=None, batch_size=16):
    device = device or (next(encoder.parameters()).device if hasattr(encoder, "parameters") else "cpu")
    encoder.eval()
    embs = []
    for i in range(0, len(translations), batch_size):
        batch = translations[i:i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=256,
                        return_tensors="pt").to(device)
        out = encoder(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1)
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        embs.append(pooled)
    emb = torch.cat(embs, dim=0)
    return F.normalize(emb, p=2, dim=-1)


def similarity_matrix(emb):
    return (emb @ emb.T).clamp(min=0.0, max=1.0)


def _softmax(x):
    z = (x - x.max()).exp()
    return z / z.sum().clamp(min=1e-10)


def _as_tensor_like(logprobs, ref):
    """Coerce a list/ndarray/scalar-tensor of group logprobs onto ref's device & dtype."""
    if not torch.is_tensor(logprobs):
        logprobs = torch.as_tensor(logprobs, dtype=torch.float32)
    return logprobs.to(device=ref.device, dtype=ref.dtype)


def s3e(logprobs, sim):
    """Group-level S3E (Eq. 4 restricted to the group, mass form - Eq. 5 aggregate)."""
    logprobs = _as_tensor_like(logprobs, sim)
    p = _softmax(logprobs)
    denom = (sim @ p).clamp(min=1e-10)
    return -(p * torch.log(denom)).sum()


def sample_ordinariness(logprobs, sim, uniform_mass=False):
    """Per-sample neighbourhood mass o_i = sum_k S[i,k] * p~_k (Eq. 5 inner sum).

    uniform_mass=True replaces the policy probabilities with 1/G — exactly the
    'uniform mass' ablation of Table 6 (DRA-style unweighted similarity sum).
    """
    logprobs = _as_tensor_like(logprobs, sim)
    if uniform_mass:
        p = torch.full((sim.size(0),), 1.0 / sim.size(0), dtype=sim.dtype, device=sim.device)
    else:
        p = _softmax(logprobs)
    return (sim @ p).clamp(min=1e-10)


def dc_weights(logprobs, sim, beta, w_min=W_MIN, w_max=W_MAX, uniform_mass=False):
    """Per-sample DC weights (Eq. 6): w_i = o_i**beta, clipped to [w_min, w_max].

    Returns (weights, H_group). beta=0 gives exactly ones (baseline GRPO).
    beta<0 amplifies isolated rollouts (diversity bonus); clipping keeps the
    gradient signal bounded (paper Sec. 11, 'gradient-signal collapse').
    """
    logprobs = _as_tensor_like(logprobs, sim)
    o = sample_ordinariness(logprobs, sim, uniform_mass=uniform_mass)
    w = o.pow(float(beta))
    w = w.clamp(min=w_min, max=w_max)
    H = -( _softmax(logprobs) * torch.log(sample_ordinariness(logprobs, sim)) ).sum()
    return w, H


def gate(logprobs, sim, beta):
    """GROUP-scalar form exp(-beta * H_S3E): one weight for the whole group.

    Kept for the `group_scalar` ablation (Table 6, "Isn't this SEED-GRPO?").
    The main method (Eq. 6) is per-sample: use dc_weights().
    """
    H = s3e(logprobs, sim)
    return torch.exp(-beta * H), H.item()


def token_entropy_eq8(token_lp_sums, token_counts):
    """Eq. 8 (Malinin & Gales 2021) Monte-Carlo estimate, pooled over a group.

        H_token ~= E_pi[-log p(y_t | y_<t, x)]
                 = -( sum_s sum_t log p(s_t | ...) ) / ( sum_s T_s )

    TRL 1.x exposes only the log-probability of the token actually SAMPLED at
    each position (no full-vocab distribution), so the entropy is estimated the
    standard way: under ancestral sampling (temperature 1) the -log p of a
    sampled token is an unbiased draw from the per-position entropy, and the
    pooled mean over all tokens of all G rollouts estimates Eq. 8 without
    vocabulary access. For greedy rollouts this equals the usual confidence
    proxy (lower confidence -> higher value); the distinction is documented, not
    hidden.

    token_lp_sums : iterable of floats - per completion, the SUM of the sampled
                    tokens' log-probs (natural log, negative).
    token_counts  : iterable of ints  - the matching token counts.
    Returns a float (nats, >= 0 for valid inputs).
    """
    s = float(sum(float(x) for x in token_lp_sums))
    n = int(sum(int(c) for c in token_counts))
    return -s / max(1, n)


def token_entropy(token_logprobs):
    """Eq. 8 proxy on sequence log-probs (per completion)."""
    return -token_logprobs.mean().item()


def sequence_entropy_from_group(logprobs):
    """Eq. 9 (group-level)."""
    p = _softmax(logprobs)
    return -(p * torch.log(p.clamp(min=1e-10))).sum().item()


def reward_variance(rewards):
    """Eq. 10 (group-level)."""
    r = torch.as_tensor(rewards, dtype=torch.float32)
    return ((r - r.mean()) ** 2).mean().item()


def random_gate(g):
    """Table 6 control: f(H) = random(0,1)."""
    return float(torch.rand(1).item())
