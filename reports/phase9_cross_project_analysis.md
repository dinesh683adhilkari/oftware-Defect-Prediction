# Phase 9 — Cross-Project Evaluation: Results and Inference

**Research question:** RQ5 — how well do models trained on one software project
generalise to another?

**Status:** complete. 60/60 source cells, **3,360 fits** (exactly the frozen
budget), **1.60 h** wall time, 240 transfer evaluations, zero failures. Every
number below comes from the artefacts in §9; no model was refitted to write this
report.

**The test set was never unsealed.** Phase 9 reads no sealed test partition;
`evaluate_on_test` still has zero call sites. Selection remains Phase 11, and
the protocol permits exactly one test evaluation, for the selected model.

---

## 1. What was measured

For each source project A, model and duplicate policy: tune by 5-fold inner CV
**on A's training partition alone**, refit once on all of A's training
partition, then score each of the four other projects' **training partitions**
with that one fitted pipeline.

The estimand is the **transfer penalty**:

> ΔAP = AP(A→B) − AP(within-B)

paired on identical target training observations, against the Phase 7
within-project out-of-fold artefacts.

| | |
|---|---:|
| Ordered pairs (A ≠ B) | 20 |
| × 6 confirmatory models × 2 duplicate policies | **240 transfer evaluations** |
| Source models fitted | **60** |
| Fits | **3,360** (61/61/41/51/61/61 per source × policy = 336; × 5 × 2) |
| Fits during target scoring | **0** in all 60 cells |
| Wall time | 1.60 h |

Each source pipeline was fitted **once** and reused for all four of its targets.
This was counted at runtime, not assumed: the runner aborts if any cell's fit
count deviates from the frozen formula or if a single fit occurs while scoring.
Both checks passed in all 60 cells.

---

## 2. Headline result

| | |
|---|---:|
| Contrasts | **240** (10 families × 24) |
| Mean ΔAP | **−0.0786** |
| Median ΔAP | **−0.0845** |
| Transfer better than within-project | **41 / 240** |
| Raw *p* < 0.05 (cluster) | 151 |
| **Holm-adjusted *p* < 0.05** | **112** |
| — favouring within-project | **108** |
| — favouring transfer | **4** |
| Cluster interval excludes zero | 151 |
| Module interval excludes zero | 153 (6 disagreements) |

**This is by far the largest and most consistently detectable effect in the
study.** Phase 6 produced 6 Holm survivors from 250 contrasts, Phase 7 four from
60, Phase 8 nine from 120. Phase 9 produces **112 from 240**. Training on a
different project costs roughly **0.08 AP on average**, and that loss is
resolvable on most dataset–model combinations rather than only on the largest
datasets.

**But transfer is not worthless.** In **0 of 240** cases did the transferred
model fall below its target's no-skill baseline. Mean AP-lift is **2.07×** for
transfer against **2.65×** within-project. A model trained on a foreign project
still ranks modules usefully — it simply ranks them measurably worse than one
trained locally.

*Figures:* `phase9_transfer_vs_within.png`, `phase9_delta_ap_intervals.png`

---

## 3. By target project

| Target | Track | Prevalence | AP within | AP transfer | mean ΔAP | transfer better | Holm |
|---|---|---:|---:|---:|---:|---:|---:|
| CM1 | primary | 0.0941 | 0.2257 | 0.2234 | **−0.0023** | 12/24 | 1 |
| CM1 | sensitivity | 0.1044 | 0.1998 | 0.2351 | **+0.0353** | 16/24 | 0 |
| KC2 | sensitivity | 0.2800 | 0.5789 | 0.5429 | −0.0361 | 8/24 | 4 |
| JM1 | sensitivity | 0.2251 | 0.4067 | 0.3255 | −0.0812 | 0/24 | **24** |
| PC1 | sensitivity | 0.0734 | 0.2806 | 0.1934 | −0.0871 | 1/24 | 4 |
| KC1 | sensitivity | 0.2601 | 0.4985 | 0.3901 | −0.1083 | 0/24 | 21 |
| JM1 | primary | 0.1935 | 0.4173 | 0.3067 | −0.1107 | 0/24 | **24** |
| KC2 | primary | 0.2038 | 0.6387 | 0.5120 | −0.1267 | 4/24 | 10 |
| KC1 | primary | 0.1547 | 0.4352 | 0.3050 | −0.1302 | 0/24 | 20 |
| PC1 | primary | 0.0699 | 0.3119 | 0.1731 | **−0.1388** | 0/24 | 4 |

**JM1 is the hardest target to transfer into**: all 24 contrasts are
Holm-significant in **both** tracks, and not one transfer beats the local model.
KC1 is close behind (41 of 48 across the two tracks).

**CM1 is the exception, and for an interpretable reason.** It has the weakest
within-project performance in the study (AP 0.20–0.23), so there is little for
transfer to lose — in the sensitivity track transfer is descriptively *better*
(+0.0353, 16/24), though **no CM1 sensitivity contrast survives Holm**, so this
is a descriptive observation and not a finding.

**PC1 suffers the largest relative loss** (−0.42 relative, ΔAP-lift −1.99) while
having the lowest prevalence (6.99%). Raw ΔAP understates the damage where the
base rate is low, which is why AP-lift is reported alongside it.

*Figure:* `phase9_delta_ap_by_target.png`

---

## 4. By model — an inversion worth noting

| Model | mean ΔAP | median | AP transfer | AP within | relative | transfer better | Holm |
|---|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | **−0.0503** | −0.0566 | 0.3613 | 0.4116 | −13.4% | 7/40 | 16 |
| `svm` | −0.0653 | −0.0595 | 0.2845 | 0.3498 | −13.3% | 7/40 | 16 |
| `hist_gradient_boosting` | −0.0791 | −0.0902 | 0.3177 | 0.3969 | −17.2% | 9/40 | 20 |
| `gradient_boosting` | −0.0877 | −0.1036 | 0.3128 | 0.4005 | −19.1% | 7/40 | 20 |
| `random_forest` | −0.0899 | −0.0947 | 0.3389 | 0.4288 | −20.5% | 4/40 | 20 |
| `xgboost` | **−0.0994** | −0.1123 | 0.3090 | 0.4084 | −21.7% | 7/40 | 20 |

**The ordering is close to the reverse of Phase 7's.** `xgboost` was the model
that gained most from tuning (+0.0227 mean ΔAP, 8/10 cells, 2 Holm survivors)
and is the model that loses most in transfer (−0.0994, −21.7% relative).
`logistic_regression` gained essentially nothing from tuning (+0.0022) and
transfers best (−0.0503, −13.4%).

The natural reading is that capacity which pays off within a project — fitting
that project's particular relationship between metrics and defects — is exactly
what fails to carry to a different codebase. **This is a descriptive pattern
across six models, not a tested hypothesis**, and Phase 9 was not designed to
test it. It is stated as an observation with a plausible mechanism, not a
conclusion.

*Figure:* `phase9_model_effects.png`

---

## 5. The four contrasts that favour transfer

| Source | Target | Track | Model | ΔAP | AP transfer | AP within | 95% cluster CI | Holm *p* |
|---|---|---|---|---:|---:|---:|---|---:|
| JM1 | KC2 | sensitivity | `hist_gradient_boosting` | **+0.1530** | 0.6812 | 0.5282 | [+0.0794, +0.2196] | < 0.001 |
| JM1 | KC2 | sensitivity | `gradient_boosting` | +0.1105 | 0.6763 | 0.5657 | [+0.0502, +0.1680] | 0.023 |
| JM1 | KC2 | sensitivity | `xgboost` | +0.0990 | 0.6849 | 0.5859 | [+0.0398, +0.1582] | 0.023 |
| JM1 | KC2 | sensitivity | `logistic_regression` | +0.0816 | 0.6660 | 0.5843 | [+0.0298, +0.1293] | 0.023 |

**All four are the same ordered pair: JM1 → KC2 in the sensitivity track**, four
of that pair's six models.

The most likely explanation is **training-set size, not project similarity**.
JM1's sensitivity training partition holds **7,129** modules; KC2's holds
**300**. The transferred model is fitted on roughly 24× more data than the local
model it beats. On a target this small, a model trained on a large foreign
project can out-rank one trained on the tiny local sample — which is a statement
about how little data KC2 provides, not about JM1 and KC2 being alike.

Two observations support that reading over a similarity explanation:

- The reverse direction does not hold. KC2 → JM1 is strongly negative.
- **Shared naming does not predict transferability.** KC1 ↔ KC2, the only pair
  from a common project family, transfers *worse* than average in the primary
  track (mean ΔAP −0.1379 against −0.0977 for all other pairs), and KC1 → KC2
  contains the single worst contrast in the study.

---

## 6. Best and worst pairs

| | Pair | Track | mean ΔAP | Holm |
|---|---|---|---:|---:|
| Best | PC1 → CM1 | sensitivity | **+0.1034** | 0 |
| | JM1 → KC2 | sensitivity | +0.0738 | 4 |
| | PC1 → CM1 | primary | +0.0381 | 0 |
| Worst | PC1 → KC1 | primary | **−0.2132** | 6 |
| | KC1 → KC2 | primary | −0.2066 | 4 |
| | KC1 → PC1 | primary | −0.1841 | 4 |

The single worst contrast is **KC1 → KC2 / primary / `xgboost`**: ΔAP −0.2967
(0.3414 against 0.6381 within-project), CI [−0.4007, −0.1835].

Note the asymmetry: PC1 → CM1 is among the best, while PC1 → KC1 is the worst
pair in the study. **Transfer quality is a property of the ordered pair, not of
either project alone.**

*Figure:* `phase9_transfer_matrix.png`

---

## 7. Duplicate-policy sensitivity

| Track | mean ΔAP | median | transfer better | Holm survivors |
|---|---:|---:|---:|---:|
| `primary_all_rows` | **−0.1017** | −0.1039 | 16/120 | 59 |
| `sensitivity_exact_dedup` | **−0.0555** | −0.0749 | 25/120 | 53 |

The transfer penalty is **roughly 45% smaller** once exact duplicates are
removed. The within-project arm benefits more from duplication than the transfer
arm does: duplicated modules inflate a model's apparent performance on its own
project — a model can memorise a repeated row — but confer no such advantage on
a model that never saw them. Removing duplicates therefore narrows the gap.

**The direction of the conclusion is unchanged in both tracks**: negative mean,
negative median, and a large majority of Holm survivors favouring the local
model. Unlike Phases 6–8, where cell-level effects reversed sign across tracks
in 35–43% of cases, the Phase 9 effect is robust to the duplicate policy.

---

## 8. Interpretation and limitations

### What Phase 9 establishes

1. **Cross-project transfer carries a real and measurable cost.** 108 of 240
   contrasts show a Holm-significant loss; 4 show a gain; mean ΔAP −0.0786.
2. **The cost is not catastrophic.** No transferred model fell below its
   target's no-skill baseline; mean lift 2.07× against 2.65× within-project.
3. **It is a property of the ordered pair.** PC1 → CM1 gains; PC1 → KC1 loses
   most in the study.
4. **Small targets can be better served by a large foreign source** (JM1 → KC2
   sensitivity, 4 Holm survivors) — a statement about local sample size.
5. **Shared project naming does not imply transferability** (KC1 ↔ KC2 is worse
   than average).
6. **The robustness to duplicate policy is unusual for this study** and
   strengthens the finding relative to Phases 6–8.

### Limitations

1. **Descriptive, not causal.** Phase 9 measures *that* transfer costs accuracy,
   not *why*. Distributional distance between projects was not modelled.
2. **The model-ordering inversion in §4 is an observation**, not a tested
   hypothesis. No contrast tested "high-capacity models transfer worse".
3. **No domain adaptation.** Preprocessing is source-fitted by design, so the
   measured penalty includes scaler miscalibration. A study that recalibrated on
   the target would measure something else — and would answer a question this
   one did not ask.
4. **Evaluation is on the target's training partition**, which informed shared
   methodology decisions in Phases 3–8. The estimate inherits the same mild
   methodological optimism as every within-project CV number here. Using the
   sealed partitions would have removed it at the cost of Phase 11's single
   permitted evaluation, and would have made the paired estimand impossible.
5. **Twenty pairs from five NASA/PROMISE datasets** is not a sample of software
   projects in general.
6. **Holm with m = 24** is strict and was frozen before the run; the four
   CM1-target and PC1-target families with few survivors should be read as
   "not detectable here", not "no effect".
7. **No test-set evidence.** Phase 11 has not occurred, and no model is selected.

### What Phase 9 does not establish

It does not rank models for deployment, does not identify a "best source
project", and does not licence quoting any transfer AP as an expected
out-of-sample figure. Selection is Phase 11.

---

## 9. Artefacts

| File | Contents |
|---|---|
| `experiments/results/phase9_results.csv` | 1,200 rows (240 evaluations × 5 threshold policies) |
| `experiments/results/phase9_source_models.csv` | 60 rows: selected configuration, inner AP, fit counts, thresholds |
| `experiments/results/phase9_manifest.json` | Per-cell timings, fits, design fingerprint |
| `experiments/oof_cross_project/*.csv` | 240 transfer score files |
| `reports/tables/phase9_statistical_comparisons.csv` | 240 contrasts with intervals and Holm-adjusted *p* |
| `reports/tables/phase9_transfer_summary.csv` | Per target × policy |
| `reports/tables/phase9_pair_summary.csv` | Per ordered pair × policy (40 rows) |
| `reports/tables/phase9_model_summary.csv` | Per model |
| `reports/figures/phase9_*.png` | 5 figures |

## 10. Reproducibility

| Item | Value |
|---|---|
| Seed | 42 throughout |
| Inner CV | `StratifiedKFold(5, shuffle=True, random_state=43)` on the source training partition |
| Search spaces | Frozen Phase 7, fingerprint `00f3574d994d40ea` |
| Phase 9 design fingerprint | `ce7990e78788c37f` |
| Bootstrap | 2,000 resamples, 95% percentile, seed 42; cluster primary (target-side), module secondary |
| Holm | Target × duplicate_policy, 10 families, m = 24 |
| Fits | 3,360 measured, 3,360 expected |
| Models trained during analysis | 0 |
| Test-set evaluations | **0** |
| Phase 4–8 artefacts | 340 / 70 / 120, unchanged |

```bash
python scripts/09_run_cross_project.py --dry-run     # plan and budget
python scripts/09_run_cross_project.py --preflight   # one source cell, persists nothing
python scripts/09_run_cross_project.py               # the grid (1.6 h)
python scripts/09_statistical_analysis.py            # 240 contrasts, tables, figures
python scripts/09_statistical_analysis.py --figures-only
```

**Next: Phase 10 (explainability, RQ4), then Phase 11 (final model selection and
the single sealed-test evaluation).**
