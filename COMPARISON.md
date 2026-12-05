# Comparing token interaction methods

For one pretrained model and one question, can an interaction explanation recover the change in its next-token distribution under token replacements? The benchmark compares the same output, recipients, donors, token groups and scoring coalitions for every eligible method. It fits each order independently. All outputs live under the external results directory.

## Running one model

In the study checkout and its activated virtual environment, install the comparison dependencies. The parser and model access requirements are the same as for the original study.

```bash
python -m pip install -r requirements-compare.txt
python compare.py qwen --device cuda --profile smoke
python compare.py qwen --device cuda --profile pilot
```

Each of the following commands starts one **separate** full study. Use the model assigned to the GPU. The pilot runs one prompt per benchmark with all four laws and the position, syntax and calibrated groupings.

```bash
python compare.py qwen --device cuda
python compare.py llama --device cuda
python compare.py gemma --device cuda
```

For an SSH run with GPU 1, for example, execute this from the checkout on the allocated machine. The tmux session inherits the working directory. Repeating the Python command resumes completed conditions.

```bash
tmux new-session -d -s compare-llama 'CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u compare.py llama --device cuda'
python compare.py llama --status
```

The foreground CLI has no wall-time cap. A scheduler can interrupt it, or use a command such as `timeout 7h .venv/bin/python -u compare.py llama --device cuda` on Linux. Every completed method/order fit is checkpointed atomically. An interrupted group rebuilds its scoring reference and resumes its remaining fits. Use the same options and run directory on resume. A lock excludes concurrent writers. Set `--work-dir` to reuse an external asset store, `--model-dir` for an existing pinned snapshot, and `--lexicon-dir` for an existing WordNet cache. The smoke, pilot and full profiles have different output directories under `runs/interaction-comparison-v2/`. The five-method runs remain readable with `python compare_report.py OLD_RUN_DIR`.

## Matched design

- **Models.** The original pinned Qwen3.5-0.8B, Llama-3.2-1B-Instruct and Gemma-4-E2B-it checkpoints. Use the same GPU model and batch size across runs for a cross-model timing comparison.
- **Questions.** 36 predetermined original items, nine per dataset from ARC-Easy, ARC-Challenge, HellaSwag and CommonsenseQA. Every method sees the same questions. Tokenizers can give the three models different eligible positions.
- **Output.** The 128 highest-probability token IDs on the intact prompt are frozen. OTHER contains all remaining probability mass. Every fit uses all 129 coordinates. Winner agreement ranks the 128 named token IDs. OTHER can contain many tokens.
- **Swapping.** Placeholder IDs, uniform vocabulary IDs, WikiText-frequency-weighted IDs and context-filtered lexical edits. The four laws share edit locations within a model and prompt. All edits preserve the sequence length. The answer choices and answer cue are fixed.
- **Grouping.** All 16 original variants are crossed with each law: position, word, word type, token ID, syntax, frequent-token block, frequent fixed, frequent only, syntax fixed, function only, AGREED-inspired, potential-guided, adjacent, semantic, size-matched random and adaptive rebuild. Fixed-out positions keep their native IDs in all banks. Calibrated arms use eight independent rows and the model's answer-choice probabilities. Adaptive rebuild uses the top-128 position search as its probe. Its cost is measured. When a restriction leaves zero groups, the condition records that outcome.
- **Banks.** Up to six editable token positions, selected from the question or context before looking at model scores. Every selected position admits a length-preserving lexical edit so that the four donor laws can share positions. The selection spreads pairs of nearby eligible positions through the text. Conclusions apply to this editable subset. Eight anchors include the intact prompt. Four separately drawn edited recipients and the intact prompt receive local explanations. At six positions, edited donor rows replace five. This is a dense stress test designed to expose order five. The original, sparser study sampled a different neighborhood. Fewer than five groups make some orders inapplicable.
- **Size.** Up to 2,304 prompt × law × grouping conditions per model, with independent fits at each feasible order 1 through 5. The same condition paired across methods is the comparison unit. Prompts are the appropriate resampling units for uncertainty across questions.

### Testing whether the ranking changes with scale

The default exact reference enumerates at most 64 coalitions. A useful follow-up before making a scaling claim is to run the same pilot at six and eight candidate positions, first with dense edits and then with the sparser donor distribution of the earlier study. At eight positions the exact reference can require 256 coalitions per recipient. Hold the density fixed when interpreting the effect of dimension, and hold dimension fixed when interpreting density. Use a distinct run directory for each variant, for example:

```bash
python compare.py llama --device cuda --profile pilot --max-positions 8 --edit-fraction 0.25 --run-dir ../token_decomposition_study_results/runs/interaction-comparison-v2/llama/pilot-8-sparse
```

## What is reconstructed?

For recipient token row x, fixed donor bank A, and group subset S, define the 129-vector game

$$
v_x^A(S)=|A|^{-1}\sum_{z\in A} f(x_S,z_{-S}).
$$

Each complete group is copied from x or from a single donor z. Correlations among donor tokens are preserved inside each hybrid. At the full coalition, the target equals the real model output on x. At the empty coalition, the target is the mean model output over the donor bank.

| Method | Implementation and meaning of order |
|---|---|
| Adaptive lattice | Run the study's potential-guided search on the anchors using its usual stopping tolerance of 0.05 and reference cutoff. Cap expansion at the requested order. Reuse its selected support on each recipient and evaluate the anchored terms with fresh hybrid queries. |
| Faithful Shapley interactions (FSII) | Exact degree-k Shapley-weighted polynomial approximation. Use shapiq 1.4.1's Möbius conversion weights and apply the same linear map across output coordinates and recipients. |
| k-Shapley interaction index (k-SII) | Exact shapiq k-SII allocations through order k. For interior-coalition scoring, sum the allocations whose features are present. This specifies a decoder for an index normally used to allocate the grand-coalition payoff. |
| Sampled FSII | Use shapiq RegressionFSII's actual sampled design and reference scalar fit and solve the remaining outputs jointly. Start at half the cube, increasing the budget to allow the degree-k polynomial to be identified. At six groups the budgets for orders 1–5 are 32, 36, 58, 61 and 63 of 64. Mark rank failures explicitly. At k=d a sampled fit needs the entire grid, which is covered by the exact fit. |
| KernelSHAP-IQ | The published order-by-order weighted regression estimator for k-SII. Each sampled coalition is evaluated once for all output columns and recipients; the official estimator supplies the first scalar result. Unidentifiable sampled regressions are recorded explicitly. |
| SVARM-IQ | A stratified Monte Carlo estimator for the same k-SII. It reuses coalitions across interactions using intersection and coalition-size strata. Sampling draws and the output basis follow the pinned shapiq implementation. |
| Sobol functional ANOVA | Compute the exact Walsh expansion of the small Boolean game with independent, equally likely group selectors. Keep orders up to k. The squared coefficient norms give pure Sobol variance shares, and the signed local terms reconstruct the output. This is a finite-game implementation. Interpreto's Sobol API exposes first and total feature sensitivity. |

In the exact Shapley arms the timings describe this vectorized implementation using shapiq conversion weights. Running a separate scalar explainer 129 times would measure another implementation. Sobol minimizes squared error under uniform selector bits on the fit cube. FSII uses Shapley-kernel weights and endpoint constraints. The evaluation reports both weighting choices. For references, see the [shapiq paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/eb3a9313405e2d4175a5a3cfcd49999b-Paper-Datasets_and_Benchmarks_Track.pdf), [pinned shapiq implementation](https://github.com/mmschlk/shapiq/tree/v1.4.1), [Interpreto Sobol documentation](https://for-sight-ai.github.io/interpreto/api/attributions/methods/sobol/) and [multivariate Sobol indices](https://arxiv.org/abs/1303.3574).

The practical Shapley comparison includes three estimators and two exact index references. Exact coefficients also let us measure each estimator's native focus-token coefficient RMSE/MAE against its own index at each requested order. KernelSHAP-IQ and SVARM-IQ target k-SII; RegressionFSII targets FSII. The subset-sum decoder for evaluating k-SII on intermediate coalitions is a study design choice. Strong benchmark results depend on game structure, budget and metric. [KernelSHAP-IQ paper](https://proceedings.mlr.press/v235/fumagalli24a.html) · [SVARM-IQ paper](https://proceedings.mlr.press/v238/kolpaczki24a.html).

Every sampled method has the same requested coalition allowance within a condition and order. The default allowance grows at high orders, with additional coalitions for the boundary and interior rows needed by KernelSHAP-IQ regression. This is a design heuristic. The actual rank is checked on every draw. To vary order at a fixed budget, use `--coalition-budget 32` and a distinct `--run-dir`. When d=6, the FSII polynomial has 42 coefficients at order 3 and cannot be identified from 32 evaluations. Actual ranks, skip reasons, and observed usable conditions matter for comparing estimators. With `--timing shared` the runner reuses outputs throughout a condition as a faster fidelity-only check. Its elapsed times do not enter method speed comparisons.

### Interpreto sensitivity comparison

The runner stages the SHA-256-verified Interpreto 0.5.2 release and calls its original PyTorch `SobolAggregator` for first and total sensitivities. The sampler uses a seeded version of its binary pick-freeze design with 32 and 128 base pairs. We apply the aggregator to the complete **fresh-donor game for the native winning token**, saving the original token replacements and groups for all four donor laws. The figure `report/interpreto_sobol.png` shows error by sample size and group-level first/total sensitivities for a predetermined example. Look at `report/interpreto_sobol.csv` for each group's estimated and exact first/total indices and `interpreto_sobol_summary.csv` for the index MAE and top-group agreement. First order measures the variance attributable to a group alone. Total order includes all interactions involving that group. These indices have no signed predictor to score with reconstruction R² and no selectable intermediate degree. The standard Sobol-ANOVA reconstruction above supplies that comparison.

The package is loaded from its verified official wheel with the two upstream aggregation modules and their typing dependencies. The modelling stack and token-swap code stay those of this benchmark. To stage the wheel on an internet-connected machine in advance, run `python -c "from compare_interpreto import prepare_interpreto; prepare_interpreto()"`; `INTERPRETO_WHEEL` can point to an existing official wheel on an offline node. Interpreto's reported time covers mask design and aggregation on stored probabilities. This number is separate from the end-to-end reconstruction times. [Interpreto API](https://for-sight-ai.github.io/interpreto/api/attributions/methods/sobol/)

## Evaluating quality and runtime

For each condition, score up to 24 fixed, uniformly sampled proper nonempty coalitions on all four edited recipients. Report the full coalition separately. With one group only endpoints exist. The exact methods are allowed to see the entire fit-bank game. Local Shapley and Sobol recompute recipient-specific coefficients. Lattice transfers its selected support and queries hybrids for each recipient. Scoring a new recipient therefore involves additional model access.

1. **Approximation.** Compare predictions with the same finite-bank game and with an independently redrawn eight-anchor game B on the same masks and recipient rows. The fresh-bank measure includes finite-donor variability. Score the exact fit-bank mean against the fresh bank to show the size of that variability. Both banks include the native anchor by design. Include vector R², total variation, RMSE, MAE, winner agreement, divergence and the Shapley-kernel-weighted interior RMSE. TV projects the reconstructed vector onto the simplex. R² and signed local contributions use raw values. Held-out recipients enter local fits, so same-bank interior fidelity describes approximation on the realized game.
   For pooled R², each score row is a recipient and a coalition. Center each output coordinate across those rows, then sum squared errors and total sums of squares over all 129 coordinates. The within-recipient variant centers each coordinate separately within each recipient's evaluated coalitions. An R² of zero matches the corresponding mean predictor, negative is worse, and zero reference variance makes the score undefined. The endpoint R² on the four edited rows measures recovery of their actual LM outputs. Shapley efficiency makes that endpoint particularly easy for some estimators.
2. **Runtime.** In the full study eight prompts (two per benchmark), selected by a seeded hash within benchmark before inspecting model outputs, run every eligible method/order with an empty model-output cache, on an already loaded GPU model. The same call may be reused within one fit. Method/order execution is shuffled deterministically within each condition. Wall time includes coefficient fitting on all five recipients and decoding the probes. Model seconds, physical rows, batch counts and unique token sequences are recorded. Native-model/asset setup, independent truth scoring and report generation sit outside this timer. Group setup is recorded separately and added to the standalone totals in the report. The remaining 28 prompts reuse model outputs between methods/orders to reduce actual execution time. Only standalone observations enter timing comparisons. Use `--timing-per-task N` to time N of the nine prompts per benchmark (default 2), or `--timing all` for all 36. Choose a separate `--run-dir` when changing the plan. With just two independently timed prompts per task, intervals are exploratory and apply to the measured hardware. The status shows a run-time estimate once conditions in both timing modes have finished.
3. **Compactness and interpretability.** Count represented terms and record their signed contributions to the intact winner's probability. As a sensitivity check, remove the strongest nonempty term's groups together using fresh donors, and compare the absolute probability change with the average over all same-size removals. Group removal measures a joint intervention, which includes lower-order effects. For the strongest nonzero term U, a second diagnostic tests interaction more directly. Fix every group outside U at its recipient value. Across the subsets T of U, compute the alternating sum of the fresh-bank focus probabilities, divided by 2 to the power |U|. For a pair this is (p11 − p10 − p01 + p00)/4. Compare the same contrast of the reconstruction to that benchmark and record magnitude error and sign agreement. The sign needs both absolute contrasts to exceed 1e-10. This distinction matters when two individually important words produce a large joint removal but have nearly additive effects. The gallery shows specific tokens and multi-group terms on the same sentence for each method. A reader can inspect grammatical or semantic coherence independently of numerical fidelity.

## Results and interpretation

The report runs automatically after a completed model. Regenerate it, or inspect completed conditions during an ongoing run, with `python compare.py llama --report`. The external run directory contains native predictions and correctness, exact fit/calibration/held-out/audit token rows, group partitions, sampled probe masks, method-level costs, errors, signed contributions, and eligibility status. Each completed condition is reusable after interruption.

Under `report/`, start with `r2_all_methods.png` or the first page of `report.pdf`: the two panels show fitting- and fresh-donor reconstruction R² for the same method cohort within each order and give its size. The following pages cover errors, runtime and donor-by-grouping comparisons. Use `comparisons.csv` for numerical matched differences, time ratios and sample sizes. Its all-seven panel compares all reconstructors under the same eligible conditions. The k-SII panel compares the two sampled estimators with their own exact reference. `reconstruction_by_order.csv` presents fitting-bank and fresh-bank R² alongside the exact game evaluated against fresh donors. `runtime_r2_targets.csv` records timing alongside the fraction meeting fresh R² thresholds of 0.80, 0.90 and 0.95. `coverage.csv` gives the planned and observed denominators, including orders lost to grouping, saturated grids, and rank failures. The gallery in `examples.pdf` shows up to 36 distinct questions with a deterministic selection of conditions independent of their scores. All conditions retain the native signed terms, so the gallery can be re-plotted. The gallery prioritizes coverage of the available methods and proximity to order three. `runtime_targets.csv` gives the fraction of timed conditions meeting 1%, 2% and 5% fresh-donor TV error beside the median setup-inclusive seconds for the same conditions. `uncertainty.csv` pools matched method contrasts within each prompt and bootstraps prompts within benchmark. An interval needs at least two observed prompts in each contributing benchmark.

To obtain a blinded comparison on the same sentences, run the following command and provide reviewers only the anonymized PDF and blank rating sheet. Codes are reassigned for every prompt. Rate phrase coherence and decision relevance separately, 0 to 2 each. Keep `blind_key.csv` until scoring is complete. Repeat with multiple independent readers if reporting human judgments.

```bash
python compare_report.py ../token_decomposition_study_results/runs/interaction-comparison-v2/llama/study --blind
```

Compare runtime and error jointly. Report which methods are dominated at a given order and intervention domain and which save time at a cost in fidelity. A position-level condition and a fixed-token condition define different editable domains. A bright-looking explanation or a perfect intact endpoint alone does not establish accurate interior-coalition reconstruction.
