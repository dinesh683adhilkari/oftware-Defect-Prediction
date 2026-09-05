# Predicting Software Defects Using Machine Learning and Repository-Based Software Metrics: A Cross-Dataset Empirical Study

**Status: SKELETON ONLY (created in Phase 1).**

This document is a structural outline. Every section below is empty by design.
Content is added only after the corresponding phase has been *executed*, and any
quantitative statement must be traceable to a row in
`experiments/results/model_results.csv` and to a run log in `reports/logs/`.

**No results, metrics, citations or findings are to be written into this file
speculatively.** If a section is unwritten, it is because the experiment has not
been run.

---

## 1. Introduction

*Not yet written.*

## 2. Problem Statement

*Not yet written.*

## 3. Research Objectives

*Not yet written.*

## 4. Research Questions

RQ1 — How accurately can machine-learning models predict whether a software module is defective?
RQ2 — Which machine-learning algorithm performs best across the selected datasets?
RQ3 — How does class imbalance affect software-defect prediction performance?
RQ4 — Which software metrics are most influential in predicting defects?
RQ5 — How well do models trained on one software project generalise to another project?
RQ6 — Does feature selection improve predictive performance and/or reduce model complexity?

## 5. Literature Review

*Not yet written. To be populated only with sources that have been retrieved and
read; no citation is to be inserted from memory.*

## 6. Dataset and Data Description

*Not yet written — Phase 2.*

## 7. Methodology

*Narrative not yet written — Phase 4 onwards.* The methodological decisions
themselves are **frozen** and must be reproduced faithfully in this section when
it is written: see [`eda/phase3_methodology_freeze.md`](eda/phase3_methodology_freeze.md)
(prose), `src/sdp/policy.py` (code) and `tests/test_policy.py` (enforcement).

The study runs a **dual-track duplicate policy** (Decision 1): a primary track on
the unmodified datasets and a pre-declared sensitivity track with exact duplicates
removed. The difference between the tracks is the study's estimate of duplication
bias, not an afterthought.

## 8. Data Preprocessing

*Not yet written — Phase 4.* Constraints already fixed by the freeze: every
parameter-learning transformation is fitted inside training folds only;
conflicting-label groups, near-duplicates, statistical outliers, JM1's five
incomplete rows and PC1's 48 `loc = 0` rows are all retained; no dataset-wide
transformation is applied.

## 9. Machine Learning Models

*Not yet written — Phase 5.*

## 10. Experimental Design

*Not yet written.*

## 11. Results

*EMPTY. No experiment has been executed.*

## 12. Model Comparison

*Not yet written — Phases 5–7.*

## 13. Explainability

*Not yet written — Phase 10.*

## 14. Cross-Project Evaluation

*Not yet written — Phase 9.*

## 15. Discussion

*Not yet written.*

## 16. Limitations

*Not yet written. Known limitations to be addressed here include: the age and
provenance of the NASA MDP data; documented data-quality problems in these
datasets; the module-level granularity of the labels; the absence of process
metrics; and the fact that all conclusions are correlational, not causal.*

## 17. Conclusion

*Not yet written.*

## 18. Future Work

*Not yet written.*

## 19. References

*Empty. References are added only when the source has been verified.*

---

## Appendix A — Reproducibility record

| Item | Location |
|---|---|
| Environment manifest | `reports/environment.json` |
| Pinned dependencies | `requirements.lock.txt` |
| Protocol constants | `src/sdp/config.py` |
| Experiment results table | `experiments/results/model_results.csv` |
| Run logs | `reports/logs/` |
| Dataset checksums | `data/raw/MANIFEST.sha256` |
| Derived-data checksums | `data/interim/sensitivity_dedup/MANIFEST.sha256` |
| Derived-data provenance | `data/interim/sensitivity_dedup/PROVENANCE.json` |
| **Methodology freeze** | `reports/eda/phase3_methodology_freeze.md` |
| Exploratory analysis | `reports/eda/phase3_eda_report.md` |
