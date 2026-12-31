# MDRAMP

[English](README.md) | [简体中文](README-Zh.md)

Antimicrobial peptide modeling with public-data pretraining, iterative calibration, MIC prediction and candidate generation.

## Installation

Install [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Conda, then run from the repository root:

```bash
conda env create -f environment.yml
conda activate mdramp
python main.py --help
```

There is no default model. Each call to `calibrate`, `predict` or `generate` requires `--model` to point to a compatible local `.json` or `.pt` file. Calibration results are not registered automatically.

## Retrospective analysis of archived outcomes

`analyze retrospective` covers the independent binary observations in Supplementary Methods §24.1–24.3. It reads a frozen UTF-8 CSV without loading model weights. Run each evaluation split separately and choose a new output file for each report.

```bash
python main.py analyze retrospective --mode fixed --input heldout.csv --output fixed.json
python main.py analyze retrospective --mode roundwise --input rounds.csv --output rounds.json --trend-endpoint event
```

This synthetic example uses roundwise mode. For a fixed split, keep only `unit_id,endpoint,outcome` and any optional scores or probabilities.

```csv
unit_id,endpoint,round,outcome,score_a,score_b,probability,fit_through
u1,event,R0,0,0.3,0.4,,
u2,event,R1,1,0.6,0.5,0.7,R0
u3,event,R1,0,0.2,0.5,0.2,R0
u4,event,R2,0,0.1,0.2,0.3,R1
u5,event,R3,1,0.7,0.6,0.8,R2
```

- Supply one pseudonymous `unit_id` per independent unit per `endpoint`. Determine eligibility before export and keep splits separate. Technical replicates, members of a shared cluster and training seeds cannot be counted as independent observations.
- Use 0 or 1 for `outcome`. Blank outcomes are counted separately and excluded from denominators. Reports show hit rates and Wilson 95% intervals by endpoint and round. The optional `--trend-endpoint` requires valid observations in all four rounds for that endpoint. It requests a two-sided Cochran–Armitage trend test and a secondary two-sided Fisher exact test of R0 versus R3 with an unadjusted p-value.
- Optional `score_a,score_b` must appear together. Higher scores indicate the positive class. Paired AUROC gives half credit to ties and uses shared class-stratified draws with replacement for percentile 95% intervals on both estimates and A−B. Defaults are `--replicates 10000 --seed 11`. AUROC is marked unavailable for single-class groups.
- Optional `probability` holds frozen probabilities. In roundwise mode include `fit_through`, leave both fields blank for R0 and name the preceding round as the cumulative fitting cutoff for R1–R3. The program checks this declaration only. It cannot verify prior fitting or label release times. Metrics are equal-width ECE (default `--bins 10`), Brier score and NLL (clipping at 1e-7). Complete all requested metrics' fields on every applicable labelled row.

The JSON contains aggregate results, settings and the input SHA-256 digest. Separate `score_semantics` fields in release prediction and generation `run.json` files and the research batch prediction manifest explain the scores and actual row order. `R_t` is a priority score and should never be interpreted as a calibrated probability. The release calibration manifest records the input scope and validation status.

## Predicted protein interaction coverage

For each peptide and each protein in [DEG162](data/protein_panel/README.md), take the arithmetic mean of the five members’ sigmoid outputs. Count each protein once when that mean is ≥ 0.5. The count is `N_int` and the predicted fraction is **`S_int = C_int = N_int / 162`** (Supplementary Methods §2.2 and §6.3). The teacher thresholds 0.20 and 0.80 apply only during training. Coverage describes predicted breadth within this panel. It cannot establish experimental binding or quantify affinity.

Recalculate coverage from the `--pair-output` of `score interaction` without loading model weights. Use a new output file.

```bash
python main.py analyze coverage --input init_pairs.csv --output coverage.csv
```

- Supply `peptide_id,target_id,member_0,member_1,member_2,member_3,member_4` in the CSV. Each peptide needs exactly one row per panel protein. The program recomputes each mean from the five probabilities. A lone `s_aff_pair`, the best target or a legacy summary is insufficient.
- By default, `target_id` refers to the workbook’s `Panel accession`. For local IDs, add `--target-embedding-metadata targets.csv` with `record_id,sequence` to verify all 162 full-length sequences.
- The `score interaction` option `--interaction-mode` and the release and prospective config key `interaction_mode` default to `auto`. Matching DEG162 adds coverage. Other panels retain the original local summary. Use `coverage` to require a match, or `legacy` to retain the original algorithm. The historical frozen scorer defaults to `legacy`. Set `"interaction_mode": "coverage"` in a separate config for reanalysis.
- `score experts` and `score cached` read the `--aggregate-output` summary. When it includes coverage, the gate uses `S_int` directly and subtracts the sample standard deviation only for the prior and membrane experts (§7). The original local `S_int_mean` and `S_int_std` correspond to `mu_int` and `sigma_int` in detailed scores. MIC regression still receives the three original expert means (§8.2).

Use `--details` for release exports. `score_semantics.panel_coverage_reported` is true only when coverage is exported. R0–R3 rankings used a distinct interaction score. A legacy `S_int` column or the earlier filename `init_coverage.csv` alone cannot establish that an export contains coverage.

## Command reference

These options apply to `calibrate`, `predict` and `generate`.

| Option | Default | Description |
|---|---|---|
| `--model FILE` | Required | Local model configuration (`.json`) or checkpoint (`.pt`). |
| `--output-dir DIR` | New timestamped directory in `runs/` | Save results; the directory must not already exist. |
| `--device {cpu,cuda}` | `cpu` | Compute device; CUDA requires an NVIDIA driver and CUDA-enabled PyTorch. |
| `--threads N` | `2` | CPU thread count. |
| `--seed N` | `11` | Random seed. |
| `--help` | — | Show command-specific help. |

### Iterative calibration: `calibrate`

Update the MIC head from experimental observations, retaining the frozen encoder and experts.

**Input:** CSV or TSV, with one observation per row. Headers are case-sensitive. The columns are defined below:

| Column | Required | Description |
|---|---|---|
| `sequence` | Yes | Amino acid sequence. |
| `mic` | Yes | Original-scale MIC in μg/mL, e.g. `8` or `>128`. |
| `id` | No | Peptide identifier. |
| `strain` | No | Experimental strain, for traceability. |
| `round` | No | Experimental round. |

See [`demo/experiments.csv`](demo/experiments.csv) for an example input.

| Option | Default | Description |
|---|---|---|
| `--input FILE` | Required | Experimental table. |
| `--epochs N` | `100` | Calibration epochs. |
| `--batch-size N` | `32` | Calibration batch size. |
| `--learning-rate X` | `0.0001` | Calibration learning rate. |

### Activity prediction: `predict`

Use the trained model to predict one MIC per peptide.

**Input:** FASTA, CSV or TSV. Tables must include a `sequence` column.

```csv
id,sequence
Test1,FLRRLVKWLKKM
```

| Option | Default | Description |
|---|---|---|
| `--input FILE` | Required | Sequence file. |
| `--details` | Off | Also save expert scores in `details.csv`. |

**Output:** `predictions.csv` with `id`, `sequence` and `predicted_mic` (μg/mL). Example inputs are in [`demo/`](demo/).

### Candidate generation: `generate`

Sample the pretrained generator, filter and deduplicate sequences, optionally exclude supplied previously tested sequences with `--exclude FILE`, then rank candidates by predicted MIC, lowest first.

Candidates are exactly 13 residues long by default. Set both inclusive bounds to choose another length or range (10–50 residues).

Only candidates with predicted MIC **at or below 64 μg/mL** enter the ranking. Use `--max-mic` to change the cutoff. If too few pass, generation continues up to `--max-proposals`; the cutoff is never relaxed.

| Option | Default | Principle and role | Accepted values | Effect of adjustment |
|---|---|---|---|---|
| `--count N` | `100` | Returns the N lowest predicted MICs in ascending order. Exact ties are ordered by sequence. | Integer, `N ≥ 1` and `N ≤ max-proposals`. | Higher values return more candidates and proportionally enlarge the target pool, usually increasing runtime; they do not imply higher mean activity. |
| `--pool-multiplier N` | `3` | Sets the target eligible pool to `count × N` before selecting `count` candidates. | Integer, `N ≥ 1`, subject to `max-proposals`. | Higher values broaden the selection pool and usually increase computation; scores need not improve monotonically. Sampling stops at the target, with possible batch overshoot. |
| `--max-proposals N` | `20000` | Caps the number of sequences sampled before filtering and deduplication. | Integer, `N ≥ count`. | Higher values allow more attempts when duplicates or rejected sequences are common, potentially increasing runtime. The full budget is not used once the target pool is reached. |
| `--temperature X` | `1.0` | Divides next-token logits by X before converting them to probabilities. | Finite real number, `X > 0`. | Higher values flatten probabilities, usually increasing diversity and randomness but potentially rejection rates. Lower values favor high-probability residues and can increase repetition. `1` retains the original logit scale. |
| `--top-p X` | `0.95` | Retains the smallest descending-probability token set whose cumulative probability reaches X, then samples from it. | Real number, `0 < X ≤ 1`. | Higher values admit more low-probability choices and usually increase diversity. Lower values concentrate sampling and can increase repetition. `1` disables probability-tail truncation; length and token constraints still apply. |
| `--exclude FILE` | Unset | Excludes exact sequences listed in the input file. | FASTA, CSV, TSV or XLSX; tables require `sequence`. | More exclusions reduce the eligible pool and may require a larger sampling budget; similar sequences are not automatically excluded. |
| `--details` | Off | Saves expert scores and `R_t` to a separate `details.csv`. | Flag; no value required. | Adds output fields without changing sampling, MIC predictions or ranks. |

For example, `--count 100 --pool-multiplier 3` targets 300 eligible unique sequences and returns the 100 lowest predicted MICs. If the proposal limit is reached with 100–299 eligible sequences, the best 100 are still returned; fewer than 100 causes an error.

Temperature is applied before top-p truncation. Both control sampling diversity; greater diversity does not establish greater antimicrobial activity, which still requires scoring and experimental confirmation.

**Outputs:** `candidates.csv` (`rank`, `id`, `sequence`, `predicted_mic` in μg/mL, `R_t`), `candidates.fasta` and `run.json`. Increase `--max-proposals` if too few candidates pass the filters.

For NVIDIA GPUs, install a driver-compatible CUDA build in the Conda environment using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).
