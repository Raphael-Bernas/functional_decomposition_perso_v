# Three-model replication of local token deletion

The original matched panel comprised 118 passages. This replication asks whether the intact-centered lattice reaches local reconstruction of 0.90 with fewer evaluations and fewer interaction terms than KernelSHAP-IQ on new passages. Faithful Shapley, signed Sobol–ANOVA, SVARM-IQ, first-order ProxySHAP and the original lattice readout are included at the same budgets. Keep the two cohorts separate when reporting the replication.

## What stays fixed

For each natural multiple-choice prompt, freeze its intact top 128 next-token IDs plus the remaining probability mass. Delete subsets of 8, 9 or 10 native tokens in the question or passage and close the gaps. Instructions, choices and text outside the editable span remain fixed. Independently keeping each editable token with probability 0.80 defines the primary evaluation weights. The exact model output on every deletion pattern is available to the auditor. Charge each method for the distinct physical inputs its fitting and model selection require under standalone use.

All three models use the same edited texts, duplicate-input patterns, two seeds and eight budget fractions. Each model retains its own vocabulary coordinates. Checkpoints, precision, inference batching and estimator settings are inherited from the earlier matched study. See the [earlier protocol](EXTENDED_DELETION.md) for the fitting procedure.

## Which passages enter

The driver selects from ARC Easy, ARC Challenge, CommonsenseQA, HellaSwag and ERASER MultiRC, before computing model predictions. It excludes previously studied passages, deduplicates normalized spans and selects at most one example per parent document. It alternates dimensions and balances tasks and whole-span versus window examples where candidates permit. It checks every deletion pattern under all three tokenizers. The manifest records exclusions, coverage and any shortfall. In particular, MultiRC has a small pool of independent source documents. Estimates apply to the observed mixture of eligible English tasks and spans.

## What the tables test

* **Target fidelity.** For each model, passage, method and seed, take the cheapest of eight observed fits attaining local R² ≥ 0.90. Both seeds must reach the target. Compute terms/evaluation per seed, average the two seeds within passage, then report means, sample SDs and medians across passages. Report how many reach the target alongside every conditional cost. This is a retrospective cost comparison across the budget grid.
* **Absolute savings.** Count paired passages on which the centered lattice uses strictly fewer distinct inputs, fewer native non-intercept terms, or both. Native terms depend on the basis. A separate table counts terms required to meet the target after conversion to each of two shared bases.
* **Locality.** At the prespecified 87.5% grid budget, keep each fitted predictor fixed and score it at retention 0.50, 0.65, 0.80 and 0.90. Report the paired centered-lattice minus KernelSHAP-IQ difference and a passage bootstrap interval stratified by task and dimension. This measures sensitivity to the size of the edits. All fits use the primary selection weights.
* **Coverage.** Report the whole frozen panel, partially completed passages and undefined scores. The main table uses passages scored on all three models. Within these, show each method's own target-hit count as well as the denominator of each paired comparison. Report both the original and the centered lattice readouts.

The primary local R² covers the entire weighted deletion grid, including edits that a method purchased. The seed table also records R² on physical inputs unused by every method, their number of deletion patterns and their probability mass. This last score is undefined when the union of purchases covers the grid.

## Launch and follow

From the local checkout with the published commit, run

```bash
./start_deletion_replication.sh deel16 0
```

The last argument chooses the physical GPU. This creates or reattaches to the remote tmux session `deletion-replication-48h`. Detach with Ctrl-b, then d. The driver uses one GPU, rotating Qwen3.5-2B, Llama-3.2-1B-Instruct and Gemma-4-E2B base through matched blocks of up to 30. It reuses the remote environments, historical timing files and model assets from the earlier deletion runs. Rerunning the same command resumes saved work.

```bash
ssh deel16 'cat ~/VSC/token_decomposition_study_results/runs/deletion-replication-v1/progress.json'
```

Prior measured times allow a request of up to **900 new passages**. At a balanced mix of dimensions this is **34.38 hours** of passage processing, or **47.97 hours** after multiplying that time by 1.25 and adding five hours for setup and reporting. The watchdog limits cumulative active study time across all three models and retries to 48 hours. Runtime and tokenizer eligibility determine the final count. The driver checkpoints each grid and seed, updates its time estimates without inspecting fidelity, and reserves time to publish a final report.

Results live under `runs/deletion-replication-v1/` in the external results directory. Read `design/panel.json` for texts and screening, `report/counts.json` and `report/coverage.csv` for denominators, `report/paper.csv` for the table and `report/paired.csv` for paired differences. Files for individual tasks, dimensions and span types sit alongside the pooled table. `report/common_basis_targets.csv` and `report/variance_by_order.csv` support the separate interpretation and interaction-order checks.
