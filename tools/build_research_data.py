"""Regenerate assets/research-data.js from the released result JSON files.

Run from anywhere: python3 tools/build_research_data.py
"""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
R = lambda name: json.loads((root / 'results' / name).read_text())

xs = R('xsum_v6_paired.json')
tib = R('clean_v6_tibetan.json')
tibx = R('clean_v6_tibetan_extra.json')
gate = R('lang_gate_v4.json')
reward = R('reward_audit.json')
mech = R('mechanism_audit.json')
integ = R('run_integrity_audit.json')


def comp(a, b):
    for c in xs['comparisons']:
        if c['A'] == a and c['B'] == b:
            return c
    raise KeyError((a, b))


def effect(label, a, b, role, note):
    c = comp(a, b)
    return {
        'label': label, 'role': role, 'note': note,
        'diff': c['diff'], 'ci': c['ci95'], 'seedInterval': c['seed_t_interval'],
        'seedDiffs': [c['per_seed_diff'][s] for s in ('42', '43', '44')],
        'p': c['p'], 'pHolm': c['p_holm'], 'verdict': c['label'],
    }


xsum = {
    'source': 'results/xsum_v6_paired.json',
    'margin': -xs['non_inferiority_margin'],
    'nPrompts': xs['n_prompts'],
    'effects': [
        effect('DC-GRPO − GRPO', 'dc_grpo_b0.5', 'grpo_b0', 'primary', 'Original estimator, β = 0.5'),
        effect('Repaired − GRPO', 'dc_lennorm', 'grpo_b0', 'secondary', 'Length-normalised estimator'),
        effect('Constant 0.85 − GRPO', 'const_dcmean', 'grpo_b0', 'control', 'Uniform down-scaling, not scale-matched'),
    ],
}

pair = 'DC-GRPO s43 (new, clean) - GRPO s43 (clean)'
tc = tib['comparisons']
pp = lambda v: v * 100
tibetan = {
    'source': 'results/clean_v6_tibetan.json + clean_v6_tibetan_extra.json',
    'rates': [
        {'label': 'SFT start', 'value': pp(tib['rates']['sft'])},
        {'label': 'GRPO', 'value': pp(tib['rates']['grpo_b0_s43'])},
        {'label': 'DC-GRPO', 'value': pp(tib['rates']['dc_grpo_b0.5_s43'])},
    ],
    'effects': [
        {'label': '8-gram loop rate', 'role': 'primary', 'note': 'Declared after observation (post hoc)',
         'diff': pp(tc[pair]['diff']), 'ci': [pp(v) for v in tc[pair]['ci95']], 'p': tc[pair]['p']},
        {'label': '4-gram loop rate', 'role': 'sensitivity', 'note': 'Shorter-loop sensitivity check',
         'diff': pp(tibx['comparisons']['4-gram loop (>=2 repeats), sensitivity']['diff']),
         'ci': [pp(v) for v in tibx['comparisons']['4-gram loop (>=2 repeats), sensitivity']['ci95']]},
        {'label': 'Hit 256-token cap', 'role': 'sensitivity', 'note': 'Truncation at the generation limit',
         'diff': pp(tibx['comparisons']['hit 256-token cap']['diff']),
         'ci': [pp(v) for v in tibx['comparisons']['hit 256-token cap']['ci95']]},
    ],
}

langs = gate['languages']
validity = {
    'source': 'results/reward_audit.json + results/lang_gate_v4.json',
    'threshold': gate['rules']['G1_auc'],
    'rows': [
        {'group': 'Tibetan', 'label': 'Reference vs wrong content', 'value': reward['auc_ceiling_gt_shuffled'], 'kind': 'ceiling'},
        {'group': 'Tibetan', 'label': 'SFT output vs wrong content', 'value': reward['auc_system_gt_shuffled']['sft'], 'kind': 'system'},
        {'group': 'Tibetan', 'label': 'GRPO output vs wrong content', 'value': reward['auc_system_gt_shuffled']['grpo'], 'kind': 'system'},
        {'group': 'Tibetan', 'label': 'DC-GRPO output vs wrong content', 'value': reward['auc_system_gt_shuffled']['dc_grpo'], 'kind': 'system'},
    ] + [
        {'group': 'Gate', 'label': langs[k]['name'], 'value': langs[k]['comet22']['auc_system_gt_wrong'],
         'ci': langs[k]['comet22']['auc_ci95'], 'kind': 'gate', 'verdict': langs[k]['gate']['verdict']}
        for k in ('kan', 'npi', 'guc')
    ],
}

ps = mech['per_source']
names = [
    ('Tibetan, baseline rollouts (nb04 log)', 'Tibetan · baseline rollouts'),
    ('Tibetan, DC-GRPO policy samples (nb08 v4b)', 'Tibetan · DC-GRPO samples'),
    ('XSum, sft_init (no RL)', 'XSum · SFT start'),
    ('XSum, GRPO (3 seeds)', 'XSum · GRPO'),
    ('XSum, DC-GRPO (3 seeds)', 'XSum · DC-GRPO'),
]
mechanism = {
    'source': 'results/mechanism_audit.json',
    'maxEntropy': __import__('math').log(8),
    'rows': [{'label': short, 'sequence': ps[k]['ent_p'], 'normalised': ps[k]['ent_p_meanlp'],
              'topAbove099': ps[k]['top_p_gt_099'], 'topShortest': ps[k]['top_is_shortest'],
              'weightSD': ps[k]['w_sd'], 'cosine': ps[k].get('cos_A_wA')} for k, short in names],
}

groups = {'xsum_v4': 'XSum v4', 'xsum_v5': 'XSum v5', 'tibetan': 'Tibetan', 'tibetan_13b': 'Tibetan replication'}
integrity = {
    'source': 'results/run_integrity_audit.json',
    'runs': [{'group': groups[r['group']], 'run': r['run'], 'nominal': r['total_steps'],
              'effective': r['effective_steps_after_last_reset_approx'], 'resumed': r['resumed']}
             for r in integ['runs']],
}

out = {'xsum': xsum, 'tibetan': tibetan, 'validity': validity, 'mechanism': mechanism, 'integrity': integrity}
text = ('"use strict";\n\n// Generated from the saved aggregate result files named in each "source" field.\n'
        '// See docs/EVIDENCE.md for field paths. Do not hand-edit values.\n'
        'globalThis.DC_GRPO_DATA = ' + json.dumps(out, indent=2, ensure_ascii=False) + ';\n')
(root / 'assets' / 'research-data.js').write_text(text)
print(len(integrity['runs']), sum(r['resumed'] for r in integrity['runs']))
for e in xsum['effects'] + tibetan['effects']:
    print(e['label'], round(e['diff'], 5), [round(v, 5) for v in e['ci']])
