"use strict";

// Generated from the saved aggregate result files named in each "source" field.
// See docs/EVIDENCE.md for field paths. Do not hand-edit values.
globalThis.DC_GRPO_DATA = {
  "xsum": {
    "source": "results/xsum_v6_paired.json",
    "margin": -0.01,
    "nPrompts": 500,
    "effects": [
      {
        "label": "DC-GRPO − GRPO",
        "role": "primary",
        "note": "Original estimator, β = 0.5",
        "diff": 2.006292293196965e-05,
        "ci": [
          -0.002237287637032583,
          0.0022747926076568644
        ],
        "seedInterval": [
          -0.0029980900786221163,
          0.0030382159244860527
        ],
        "seedDiffs": [
          -0.0003486858635936563,
          -0.0009678128924551777,
          0.0013766875248447386
        ],
        "p": 0.9842,
        "pHolm": null,
        "verdict": "NON-INFERIOR (not better)"
      },
      {
        "label": "Repaired − GRPO",
        "role": "secondary",
        "note": "Length-normalised estimator",
        "diff": 0.0009237534222113597,
        "ci": [
          -0.00127904335654203,
          0.003144915075569057
        ],
        "seedInterval": [
          -0.0025708236481650285,
          0.004418330492587726
        ],
        "seedDiffs": [
          0.0021418302542334233,
          0.0012454032985247387,
          -0.0006159732861241163
        ],
        "p": 0.4138,
        "pHolm": 0.8168,
        "verdict": "NON-INFERIOR (not better)"
      },
      {
        "label": "Constant 0.85 − GRPO",
        "role": "control",
        "note": "Uniform down-scaling, not scale-matched",
        "diff": -0.004026265607591945,
        "ci": [
          -0.006866370409212087,
          -0.0012040704742864237
        ],
        "seedInterval": [
          -0.01152449888188855,
          0.0034719676667046675
        ],
        "seedDiffs": [
          -0.0074730943720542065,
          -0.0027506674283951926,
          -0.0018550350223264234
        ],
        "p": 0.0054,
        "pHolm": 0.0162,
        "verdict": "WORSE"
      }
    ]
  },
  "tibetan": {
    "source": "results/clean_v6_tibetan.json + clean_v6_tibetan_extra.json",
    "rates": [
      {
        "label": "SFT start",
        "value": 10.309278350515463
      },
      {
        "label": "GRPO",
        "value": 8.453608247422679
      },
      {
        "label": "DC-GRPO",
        "value": 5.360824742268042
      }
    ],
    "effects": [
      {
        "label": "8-gram loop rate",
        "role": "primary",
        "note": "Declared after observation (post hoc)",
        "diff": -3.0927835051546393,
        "ci": [
          -5.567010309278351,
          -0.6185567010309279
        ],
        "p": 0.0146
      },
      {
        "label": "4-gram loop rate",
        "role": "sensitivity",
        "note": "Shorter-loop sensitivity check",
        "diff": 4.329896907216494,
        "ci": [
          -1.030927835051547,
          9.690721649484537
        ]
      },
      {
        "label": "Hit 256-token cap",
        "role": "sensitivity",
        "note": "Truncation at the generation limit",
        "diff": -2.2680412371134016,
        "ci": [
          -6.5979381443298974,
          2.0618556701030926
        ]
      }
    ]
  },
  "validity": {
    "source": "results/reward_audit.json + results/lang_gate_v4.json",
    "threshold": 0.75,
    "rows": [
      {
        "group": "Tibetan",
        "label": "Reference vs wrong content",
        "value": 0.9914975023913275,
        "kind": "ceiling"
      },
      {
        "group": "Tibetan",
        "label": "SFT output vs wrong content",
        "value": 0.6147305771070252,
        "kind": "system"
      },
      {
        "group": "Tibetan",
        "label": "GRPO output vs wrong content",
        "value": 0.624083324476565,
        "kind": "system"
      },
      {
        "group": "Tibetan",
        "label": "DC-GRPO output vs wrong content",
        "value": 0.6084599851206292,
        "kind": "system"
      },
      {
        "group": "Gate",
        "label": "Kannada",
        "value": 0.07971091508130514,
        "ci": [
          0.047010840684451057,
          0.11599266659581249
        ],
        "kind": "gate",
        "verdict": "FAIL"
      },
      {
        "group": "Gate",
        "label": "Nepali",
        "value": 0.2995004782654905,
        "ci": [
          0.2355191837602296,
          0.3607299748467779
        ],
        "kind": "gate",
        "verdict": "FAIL"
      },
      {
        "group": "Gate",
        "label": "Wayuunaiki",
        "value": 0.7097166666666667,
        "ci": [
          0.6745787500000001,
          0.7441670833333333
        ],
        "kind": "gate",
        "verdict": "FAIL"
      }
    ]
  },
  "mechanism": {
    "source": "results/mechanism_audit.json",
    "maxEntropy": 2.0794415416798357,
    "rows": [
      {
        "label": "Tibetan · baseline rollouts",
        "sequence": 0.05995647083446348,
        "normalised": 2.066836961132908,
        "topAbove099": 0.8278650646950092,
        "topShortest": 0.6665896487985212,
        "weightSD": 0.027205784113864824,
        "cosine": 0.9995111335922534
      },
      {
        "label": "Tibetan · DC-GRPO samples",
        "sequence": 0.049212913732586606,
        "normalised": 2.043435947036456,
        "topAbove099": 0.8556701030927835,
        "topShortest": 0.6804123711340206,
        "weightSD": 0.025723156315114862,
        "cosine": null
      },
      {
        "label": "XSum · SFT start",
        "sequence": 0.20804987617628684,
        "normalised": 2.0418506904953024,
        "topAbove099": 0.54,
        "topShortest": 0.56,
        "weightSD": 0.05917260126948909,
        "cosine": 0.9960528189348247
      },
      {
        "label": "XSum · GRPO",
        "sequence": 0.377608829416248,
        "normalised": 2.057955060880766,
        "topAbove099": 0.25333333333333335,
        "topShortest": 0.37,
        "weightSD": 0.04217766147982218,
        "cosine": 0.9988648601967188
      },
      {
        "label": "XSum · DC-GRPO",
        "sequence": 0.345041161637278,
        "normalised": 2.056820089449364,
        "topAbove099": 0.31,
        "topShortest": 0.42,
        "weightSD": 0.042394922405145044,
        "cosine": 0.9988385130732709
      }
    ]
  },
  "integrity": {
    "source": "results/run_integrity_audit.json",
    "runs": [
      {
        "group": "XSum v4",
        "run": "dc_grpo_b0.5_s42",
        "nominal": 1000,
        "effective": 800,
        "resumed": true
      },
      {
        "group": "XSum v4",
        "run": "dc_grpo_b0.5_s43",
        "nominal": 1000,
        "effective": 600,
        "resumed": true
      },
      {
        "group": "XSum v4",
        "run": "dc_grpo_b0.5_s44",
        "nominal": 1000,
        "effective": 1000,
        "resumed": false
      },
      {
        "group": "XSum v4",
        "run": "grpo_b0_s42",
        "nominal": 1000,
        "effective": 1000,
        "resumed": false
      },
      {
        "group": "XSum v4",
        "run": "grpo_b0_s43",
        "nominal": 1000,
        "effective": 1000,
        "resumed": false
      },
      {
        "group": "XSum v4",
        "run": "grpo_b0_s44",
        "nominal": 1000,
        "effective": 1000,
        "resumed": false
      },
      {
        "group": "XSum v4",
        "run": "sign_flip_b-0.5_s42",
        "nominal": 1000,
        "effective": 1000,
        "resumed": false
      },
      {
        "group": "XSum v5",
        "run": "const_dcmean_s42",
        "nominal": 1000,
        "effective": 1000,
        "resumed": false
      },
      {
        "group": "XSum v5",
        "run": "const_dcmean_s43",
        "nominal": 1000,
        "effective": 1000,
        "resumed": false
      },
      {
        "group": "XSum v5",
        "run": "const_dcmean_s44",
        "nominal": 1000,
        "effective": 1000,
        "resumed": false
      },
      {
        "group": "XSum v5",
        "run": "dc_lennorm_s42",
        "nominal": 1000,
        "effective": 550,
        "resumed": true
      },
      {
        "group": "XSum v5",
        "run": "dc_lennorm_s43",
        "nominal": 1000,
        "effective": 1000,
        "resumed": false
      },
      {
        "group": "XSum v5",
        "run": "dc_lennorm_s44",
        "nominal": 1000,
        "effective": 400,
        "resumed": true
      },
      {
        "group": "Tibetan",
        "run": "grpo_baseline",
        "nominal": 2000,
        "effective": 600,
        "resumed": true
      },
      {
        "group": "Tibetan",
        "run": "dc_grpo",
        "nominal": 2000,
        "effective": 1400,
        "resumed": true
      },
      {
        "group": "Tibetan",
        "run": "ablations/dra_style_b0.5_g8",
        "nominal": 2000,
        "effective": 1050,
        "resumed": true
      },
      {
        "group": "Tibetan",
        "run": "ablations/group_scalar_b0.5_g8",
        "nominal": 2000,
        "effective": 250,
        "resumed": true
      },
      {
        "group": "Tibetan",
        "run": "ablations/random_gate_b0.5_g8",
        "nominal": 2000,
        "effective": 1400,
        "resumed": true
      },
      {
        "group": "Tibetan",
        "run": "ablations/reward_variance_b0.5_g8",
        "nominal": 2000,
        "effective": 100,
        "resumed": true
      },
      {
        "group": "Tibetan",
        "run": "ablations/s3e_b0.5_g4",
        "nominal": 2000,
        "effective": 2000,
        "resumed": false
      },
      {
        "group": "Tibetan",
        "run": "ablations/s3e_b1_g8",
        "nominal": 2000,
        "effective": 300,
        "resumed": true
      },
      {
        "group": "Tibetan",
        "run": "ablations/sequence_entropy_b0.5_g8",
        "nominal": 2000,
        "effective": 500,
        "resumed": true
      },
      {
        "group": "Tibetan",
        "run": "ablations/sign_flip_b-0.5_g8",
        "nominal": 2000,
        "effective": 700,
        "resumed": true
      },
      {
        "group": "Tibetan",
        "run": "ablations/similarity_blind_b0.5_g8",
        "nominal": 2000,
        "effective": 1000,
        "resumed": true
      },
      {
        "group": "Tibetan",
        "run": "ablations/token_entropy_b0.5_g8",
        "nominal": 2000,
        "effective": 1000,
        "resumed": true
      },
      {
        "group": "Tibetan",
        "run": "ablations/uniform_mass_b0.5_g8",
        "nominal": 2000,
        "effective": 2000,
        "resumed": false
      },
      {
        "group": "Tibetan replication",
        "run": "replication_v4_1000/dc_grpo_b0.5_s43",
        "nominal": 1000,
        "effective": 50,
        "resumed": true
      },
      {
        "group": "Tibetan replication",
        "run": "replication_v4_1000/grpo_b0_s43",
        "nominal": 1000,
        "effective": 1000,
        "resumed": false
      }
    ]
  }
};
