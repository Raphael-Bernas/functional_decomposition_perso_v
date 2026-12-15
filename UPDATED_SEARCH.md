# Updated interaction searches on the two deletion panels

This run adds the author's parent-potential and VIN-inspired searches to the existing paper comparison for Qwen3.5-2B, Llama-3.2-1B-Instruct and Gemma-4-E2B base. Both searches read the original CUDA predictions and seed designs saved on DEEL. Replaying a fit requires CPU and access to the original results directory.

## Download the three-model replication

From the Mac checkout of this repository, run

```bash
./download_deletion_results.sh deel14 replication
```

The download checks the remote clock, verifies the compressed archive and prints the counts. It saves the report and scientific metadata in the sibling directory `token_decomposition_study_results/imports/`. For a running study, `./download_deletion_results.sh deel14 replication-snapshot` saves the latest published table to a separate file. The replication refreshes its table roughly every six hours at a block boundary. To see the current worker and counts from model completion records, run this from your local checkout:

```bash
ssh deel14 'python3 -' < replication_health.py
```

The check reads the shared results directory, samples the heartbeat twice and looks up the recorded process on the worker host. A time-limited run can stop between table updates. The previous replication checkout's `replication_study.py --report` rebuilds its final report from saved fits.

## Launch while the replication runs

From the Mac checkout, run

```bash
./start_updated_search.sh deel13
```

This opens the remote tmux session `deletion-updated-search` and runs the Git revision of your local checkout using two CPU workers. Detach with **Ctrl-b**, then **d**. The second optional argument sets CPU workers. The replay processes the original panel and every available passage for each model in the new panel. When the source writes a completion record for a model and passage, both seed designs, probabilities and baseline fits have been saved. Those are sufficient to run the two new methods. Another model can finish the same passage later. Both DEEL hosts must be able to read the same results directory.

A coordinator checks for new work while the producer runs. It sleeps between checks when caught up. It writes interim comparisons and a final table once the producer finishes and the available replays are complete. A failed producer or stale heartbeat leaves the completed work available; the same launcher resumes after the upstream issue is resolved. Each seed has its own resumable file.

```bash
ssh deel13 'cat ~/VSC/token_decomposition_study_results/runs/deletion-updated-search-v1/progress.json'
./download_deletion_results.sh deel13 updated-snapshot
./download_deletion_results.sh deel13 updated
```

Use `updated-snapshot` to take the most recently published interim tables and `updated` to download the final comparison. The filenames keep snapshots distinct from final results. For a one-time pass over available data from the DEEL checkout, use `python updated_search_study.py --snapshot --work-dir /path/to/results`. The `--cohort` option can select the original or replication panel separately. Cohort-specific runs write their own report folders and share seed checkpoints with the combined run.

## Which rows can share a table

The original panel has 118 jointly scored passages. The replication requested up to 900 independent new passages. Its `report/counts.json` gives the frozen count in `planned` and the eligible count in `fully_scored_three_models`. A passage must have both historical seed results for all three models. The updated search uses this same denominator even when the replication stopped early. Coverage records show excluded or unfinished passages.

For each eligible passage we reuse the same 8, 9 or 10 editable positions, all model probability vectors on the finite deletion grid (intact top 128 token IDs plus OTHER), the mapping from edits to physical token sequences, and seeds 0 and 1. Each seed has the same eight anchors and 128 validation draws as the historical methods. The launcher checks the model revisions, original passage sets and saved designs. Each budget equals 4, 6, 8, 10, 12, 14, 15 or 16 sixteenths of the logical deletion grid. Primary reconstruction uses the original independent 0.80 token-retention weights.

A fit is charged once per distinct physical token sequence needed for a standalone search and its validation. Each candidate that VIN evaluates counts, including candidates the search ultimately discards. Identical sequences and repeated validation lookups cost one query within that fit. On each budget the best affordable checkpoint is chosen on validation and charged for all affordable alternatives examined. The full grid provides an independent calculation of each predictor's reconstruction score. The CPU replay time and the number of charged model evaluations measure different costs.

The old rows come from the archived InterQAt, KernelSHAP-IQ, SVARM-IQ, Faithful Shapley, signed Sobol–ANOVA and first-order ProxySHAP fits. Each of the two new searches produces both historical readouts. The **centered** readout adds terms to the intact prediction as tokens are deleted. The **original** readout adds terms to the fully deleted baseline as tokens are retained. The two readouts share the same search and evaluation history. Terms count nonzero non-intercept coefficients in each predictor's native basis.

The search port corresponds to `get_components_adaptive_new` (parent potential, candidate quota 100) and `get_components_adaptive_vin` (VIN-inspired). The parent port includes a valid donor even when its only eligible index is zero. This corrects the upstream sum-of-indices check and matches the corrected Qwen pilot. Priorities and losses sum squared differences across the 129 coordinates. The budget analysis records the path down to relative anchor loss of 1e-12 or frontier exhaustion. A separate table reports the first native stops at 0.10, 0.05 and 0.01. [Author's reference implementation](https://github.com/gablabc/Interaction_Quantification/blob/d39f6765b741fdd293c675a035c01f3e743cd55b/src/interaction/decompositions.py)

## Files to use

| File in the updated report | What it contains |
|---|---|
| `paper.csv` | All 11 method/readout rows by cohort, model and budget, plus the cheapest observed fit reaching local R² of 0.90. |
| `original/paper.csv`, `replication/paper.csv` | The corresponding panel-specific tables. |
| `paired.csv` | Paired comparisons, including strict wins, eligibility counts and denominators. |
| `native.csv` | Fit-only costs and reconstruction at each search's own anchor stopping point. |
| `coverage.csv`, `counts.json` | Historical eligibility and replay completion for each panel. |
| Each cohort's compressed seed and passage tables | Fixed-budget seed metrics and passage-level values for reproducing the summaries. |

The 0.90 target row selects the cheapest measured budget reaching that audit score per seed in hindsight, and requires success on both seeds. At a fixed budget all methods share the same passages. At the target, consult the hit counts and use the paired table for head-to-head costs. Terms per evaluation is calculated per seed before averaging the two seeds within each passage. The tables report the mean, sample standard deviation and median across passages.
