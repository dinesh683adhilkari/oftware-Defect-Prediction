# Data directory

## Status

**Empty — Phase 2 has not been run.** No dataset has been downloaded, and no
provenance can yet be asserted.

## Directory contract

| Directory | Contents | Version-controlled? |
|---|---|---|
| `raw/` | Source dataset files exactly as obtained, plus `MANIFEST.sha256`. **Never modified after ingestion.** | Yes — the PROMISE/NASA hosting sites are offline and public mirrors differ, so committing the exact bytes is what makes this study verifiable. |
| `interim/` | Scratch artefacts passed between pipeline stages. | No — regenerable. |
| `processed/` | Model-ready tables produced by the preprocessing stage. | No — regenerable; committing it risks silent drift from the code that produces it. |

## Planned datasets (Phase 2)

CM1, JM1, KC1, KC2, PC1 — NASA Metrics Data Program, distributed via the PROMISE
repository. For each dataset, Phase 2 will record here:

- the exact URL the file was retrieved from, and the retrieval date;
- the SHA-256 checksum of the downloaded file;
- the file format and how it was parsed;
- row and column counts;
- column names, dtypes and units;
- missing values, duplicate rows, infinite values;
- the raw target column name, its raw label values, and the mapping applied to
  `{0 = non-defective, 1 = defective}`;
- the class distribution and imbalance ratio;
- schema differences between datasets (this determines which cross-project pairs
  in RQ5 are legitimate);
- licensing / redistribution terms.

## Known issue to be addressed in Phase 2

Multiple published analyses report data-quality problems in the NASA MDP
datasets (duplicate and inconsistent records, and metric values that are
impossible given their definitions), and "cleaned" variants of these datasets
circulate alongside the originals. Different mirrors therefore do **not** all
contain the same data, and results in the literature are not always comparable.

Which variant this study uses is a decision with material consequences for every
reported number. It will be presented as an explicit choice, with the
alternatives stated, before any data is committed — not resolved silently.
