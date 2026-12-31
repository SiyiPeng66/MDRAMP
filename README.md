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
