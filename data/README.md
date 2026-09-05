# Data directory

**Status: Phases 2-3 complete; methodology frozen 2026-09-05.** `data/raw/` is
populated and frozen. Every number below was produced by the scripts named beside
it from the checksummed files; nothing here is quoted from the literature or from
memory.

Regenerate with:

```bash
python scripts/01_download_datasets.py                 # fetch + checksum
python scripts/01_download_datasets.py --verify-only
python scripts/02_inspect_datasets.py                  # inspection tables
python scripts/03_build_derived_datasets.py            # sensitivity track
```

---

## 1. Directory contract

| Directory | Contents | Version-controlled? |
|---|---|---|
| `raw/` | Source files exactly as downloaded, plus `MANIFEST.sha256`. **Never modified.** | Yes |
| `interim/` | Derived data produced from `raw/` by a documented, deterministic transformation. | No — regenerable |
| `processed/` | Model-ready tables from the preprocessing stage. | No — regenerable |

`sdp.datasets.load_dataset()` is a pure read: `tests/test_datasets.py` asserts
that the file checksum is unchanged after loading.

### 1.1 `interim/sensitivity_dedup/` — the Decision 1 sensitivity track

Produced by `scripts/03_build_derived_datasets.py` under the frozen methodology
([`reports/eda/phase3_methodology_freeze.md`](../reports/eda/phase3_methodology_freeze.md)).

| Dataset | Rows before → after | Removed | Defect % before → after | Conflict groups |
|---|---|---:|---|---:|
| CM1 | 505 → 456 | 49 (9.70 %) | 9.50 → 10.31 | 1 → 1 |
| JM1 | 10,885 → 8,912 | 1,973 (18.13 %) | 19.35 → 22.52 | 88 → 88 |
| KC1 | 2,109 → 1,212 | 897 (42.53 %) | 15.46 → 25.99 | 20 → 20 |
| KC2 | 522 → 375 | 147 (28.16 %) | 20.50 → 28.00 | 6 → 6 |
| PC1 | 1,109 → 954 | 155 (13.98 %) | 6.94 → 7.34 | 6 → 6 |

**Transformation:** `pandas.DataFrame.drop_duplicates(keep="first")` over all 21
canonical features **and** the target. A row is removed only if an earlier row is
identical in every one of them. No randomness, so the output is deterministic and
checksummed in `MANIFEST.sha256`; full provenance, including the exact removed row
indices, is in `PROVENANCE.json`.

**What is *not* removed**, by Decisions 1, 2, 4, 5 and 6: near-duplicates,
conflicting-label groups (their count is unchanged in every dataset — the arithmetic
check that the decision was honoured), statistical outliers, JM1's five incomplete
rows, and PC1's 48 `loc = 0` rows.

**The primary track is not materialised here.** It is the unmodified data in
`raw/`, loaded through `sdp.datasets.load_dataset`. A second copy could drift from
the source it claims to be.

Rebuild and verify:

```bash
python scripts/03_build_derived_datasets.py
python scripts/03_build_derived_datasets.py --verify-only
```

## 2. Provenance

Both original hosts for these datasets are offline (`promise.site.uottawa.ca`,
`openscience.us/repo`), so everything is sourced from mirrors, each pinned to an
immutable address.

| Dataset | Source | Pinned address | Licence |
|---|---|---|---|
| CM1 | `klainfo/NASADefectDataset`, `OriginalData/MDP/CM1.arff` | commit `9a25ad697a4f3177ea541392e9ed21005d5f7aa1` | see §7 |
| JM1 | OpenML dataset `1053` (jm1 v1) | file id `53936` | `Public` |
| KC1 | OpenML dataset `1067` (kc1 v1) | file id `53950` | `Public` |
| KC2 | OpenML dataset `1063` (kc2 v1) | file id `53946` | `Public` |
| PC1 | OpenML dataset `1068` (pc1 v1) | file id `53951` | `Public` |
| CM1/JM1/KC1/PC1 `_D2` | `klainfo/…`, `CleanedData/MDP/D''/…` | same commit | see §7 |

GitHub URLs are pinned to a **commit SHA rather than `master`**, so a future
push to that repository cannot silently change the study's inputs. SHA-256
checksums are recorded in `raw/MANIFEST.sha256` and in the `DatasetSpec`
entries in `src/sdp/datasets.py`; a mismatch raises `SchemaError` on load.

### 2.1 Why the sources are mixed

CM1 is **not on OpenML**. IDs 1040–1075 — the entire PROMISE upload batch — were
enumerated; `cm1` is absent. `cm1_req` (id 1055) is a *different* dataset
(requirements metrics, 89 rows) and is not a substitute.

The two lineages were verified to agree before being combined. Restricting both
to the 21 shared metrics and comparing **distinct** rows:

| Dataset | MDP distinct | OpenML distinct | in both | only in MDP |
|---|---|---|---|---|
| KC1 | 1210 | 1212 | 1210 | **0** |
| JM1 | 8905 | 8912 | 8905 | **0** |
| PC1 | 952 | 954 | 952 | **0** |

The MDP rows are a strict subset of the PROMISE rows, so sourcing CM1 from the
MDP mirror and the rest from OpenML yields one coherent schema. KC2 exists only
in the PROMISE lineage — it was never part of the NASA MDP release, which is
also why it has no cleaned variant.

## 3. Schema

All five datasets are loaded onto one canonical 21-metric schema (McCabe +
Halstead module metrics) plus the target `defective ∈ {0, 1}`. In the MDP files
these metrics appear under different names; the 1:1 correspondence
(`loc`↔`LOC_TOTAL`, `v(g)`↔`CYCLOMATIC_COMPLEXITY`, …) is declared in
`MDP_TO_CANONICAL` and asserted to be a bijection by the test suite.

### 3.1 Two hazards in the raw files

1. **PC1's column order differs from every other file.** Others ship
   `… lOCode lOComment lOBlank locCodeAndComment uniq_Op …`; PC1 ships
   `… lOCode lOComment locCodeAndComment lOBlank uniq_Op …`. **Aligning these
   files positionally would silently transpose two features for PC1 alone**, and
   would corrupt every cross-project result involving it. All mapping is by
   normalised name, and `test_pc1_columns_are_mapped_by_name_not_position`
   guards it — including an assertion that the hazard still exists, so the test
   cannot quietly become vacuous.
2. **Inconsistent naming across files**: `locCodeAndComment` (JM1/KC1/PC1) vs
   `lOCodeAndComment` (KC2); `iv(g)` vs `iv(G)`; lower- vs upper-case Halstead
   columns in PC1.

### 3.2 Target encodings (raw values preserved)

| Dataset | Raw column | Raw values | Mapping applied |
|---|---|---|---|
| CM1 | `Defective` | `Y` / `N` | `Y→1`, `N→0` |
| JM1, KC1, PC1 | `defects` | `true` / `false` | `true→1`, `false→0` |
| KC2 | `problems` | `yes` / `no` | `yes→1`, `no→0` |
| `_D2` variants | `Defective` or `label` | `Y` / `N` | `Y→1`, `N→0` |

`1 = defective` throughout. An unrecognised label value raises `SchemaError`
rather than being coerced — the loader refuses to guess.

## 4. Dataset characteristics (measured)

Primary analysis set:

| Dataset | Rows | Defective | Defect rate | Imbalance (neg:pos) | Majority-class accuracy |
|---|---|---|---|---|---|
| CM1 | 505 | 48 | 9.50 % | 9.52 : 1 | 90.50 % |
| JM1 | 10 885 | 2 106 | 19.35 % | 4.17 : 1 | 80.65 % |
| KC1 | 2 109 | 326 | 15.46 % | 5.47 : 1 | 84.54 % |
| KC2 | 522 | 107 | 20.50 % | 3.88 : 1 | 79.50 % |
| PC1 | 1 109 | 77 | 6.94 % | 13.40 : 1 | 93.06 % |

The last column is why accuracy is not the study's selection metric: on PC1, a
classifier that predicts "non-defective" for every module and never identifies a
single defect scores **93.06 % accuracy**.

Sensitivity set (Shepperd et al. cleaned `D''` variants, four of five):

| Dataset | Rows | Defective | Defect rate |
|---|---|---|---|
| CM1_D2 | 327 | 42 | 12.84 % |
| JM1_D2 | 7 720 | 1 612 | 20.88 % |
| KC1_D2 | 1 162 | 294 | 25.30 % |
| PC1_D2 | 679 | 55 | 8.10 % |

## 5. Data-quality findings

### 5.1 Duplicates and contradictory labels

| Dataset | Duplicate rows | % | Feature-identical groups with conflicting labels | Rows involved |
|---|---|---|---|---|
| CM1 | 49 | 9.70 % | 1 | 2 |
| JM1 | 1 973 | 18.13 % | 88 | 889 |
| KC1 | **897** | **42.53 %** | 20 | 253 |
| KC2 | 147 | 28.16 % | 6 | 118 |
| PC1 | 155 | 13.98 % | 6 | 13 |
| all `_D2` | 0 | 0 % | 0 | 0 |

Two consequences, both material:

- **Duplicates interact badly with random splitting.** An exact duplicate can
  land in train and test simultaneously, so the model is scored partly on rows
  it memorised. With 42.53 % duplicates, KC1 is the most exposed.
- **Contradictory rows are unlearnable.** Identical feature vectors with
  opposite labels place a ceiling on achievable accuracy no deterministic
  classifier can exceed.

The `_D2` columns show what the published cleaning procedure removes — all
duplicates and all conflicts, at the cost of 45 % of KC1's rows and a shifted
class balance (15.46 % → 25.30 % defective).

**How to handle this is deferred to Phase 3/4 by decision, not by oversight.**
Nothing has been removed. Note that de-duplication is not obviously correct
either: two genuinely distinct small modules can legitimately share identical
metric values, so dropping them changes the population being modelled.

### 5.2 Missing values

Only JM1: 25 cells, being **5 rows** each missing the same 5 columns
(`uniq_Op`, `uniq_Opnd`, `total_Op`, `total_Opnd`, `branchCount`) — 0.046 % of
rows. No other dataset has any. No infinite values anywhere. No constant
features in any primary dataset. Left as `NaN`; imputation is a Phase 4
decision, to be fitted on training folds only.

### 5.3 Definition-based integrity checks

Checks derived from how the metrics are defined (see the docstring of
`integrity_checks` in `scripts/02_inspect_datasets.py`). Violations are counted,
never removed:

| Dataset | Check | Violations | % of rows |
|---|---|---|---|
| JM1 | `n ≠ total_Op + total_Opnd` | 141 | 1.30 % |
| KC2 | `n ≠ total_Op + total_Opnd` | 35 | 6.70 % |
| PC1 | `n ≠ total_Op + total_Opnd` | 2 | 0.18 % |
| KC1 | `n ≠ total_Op + total_Opnd` | 2 | 0.09 % |
| PC1 | `loc = 0` | 48 | 4.33 % |

Zero violations across all nine files for: cyclomatic complexity < 1, negative
metric values, unique operators exceeding total operators, and unique operands
exceeding total operands. CM1 (MDP lineage) passes every check.

## 6. Generated inspection artefacts

| File | Contents |
|---|---|
| `reports/dataset_inspection.json` | complete machine-readable inspection |
| `reports/tables/dataset_overview.csv` | one row per dataset |
| `reports/tables/class_distribution.csv` | raw and mapped label counts |
| `reports/tables/missing_values.csv` | per dataset × feature |
| `reports/tables/integrity_checks.csv` | all checks, including passes |
| `reports/tables/schema_comparison.csv` | raw column names and positions |
| `reports/tables/feature_summary_<NAME>.csv` | per-feature descriptive statistics |

## 7. Citation and licensing

OpenML records these four datasets with `licence: "Public"`, creator
**Mike Chapman**, collection date 2004, and the citation:

> Sayyad Shirabad, J. and Menzies, T.J. (2005) *The PROMISE Repository of
> Software Engineering Databases.* School of Information Technology and
> Engineering, University of Ottawa, Canada.

The OpenML platform itself:

> Vanschoren, van Rijn, Bischl & Torgo (2013). OpenML: networked science in
> machine learning. *SIGKDD Explorations* 15(2), 49–60.

The GitHub mirror used for CM1 and the `_D2` variants describes itself as a
backup of the NASA defect datasets published by Shepperd et al. **Its README
carries no licence file and states no redistribution terms**, so no licence is
asserted here for those four files; they are used for academic study of publicly
released NASA data. The underlying `D'`/`D''` cleaning procedure is attributed to
Shepperd et al. by that repository. The primary publication describing that
cleaning has **not yet been retrieved and read**, so it is deliberately not
cited by title or year — under this project's rule against unverified
references, that citation will be added in the literature-review phase or not at
all.
