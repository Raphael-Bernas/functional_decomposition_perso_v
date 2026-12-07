# Token length, grouping and interaction order

Run this profile on one allocated CUDA GPU per model. The same saved passages and experiment plan must be available to all three machines in the external work directory. The default is the sibling directory `token_decomposition_study_results`. Each command resumes the corresponding profile. For an SSH session, launch it inside tmux. Choose the visible GPU according to the machine's allocation.

```bash
python -m pip install -r requirements-scaling.txt
python -m spacy download en_core_web_sm
python start_gemma_scaling.py
```

This command runs Gemma calibration and immediately starts Gemma production when the saved workload is ready. Both phases resume their own checkpoints and share the 72-hour clock. To run calibration alone, use `python scaling.py gemma --device cuda --profile pilot`. The Gemma pilot stages the pinned tokenizers for all three models. Configure Hugging Face access to the gated Llama checkpoint if its pinned snapshot is absent. Calibration uses separate passages in six length ranges and measures both positional and learned-group conditions. It also measures the original Interpreto pipeline on the actual device. Its fit results, coverage and timings remain in `runs/token-scaling-v1/gemma/pilot/`. The budget decision and estimated hours are in `runs/token-scaling-v1/workload.json`. Once its status is `ready`, each of the other models can start on its own GPU using the same workload.

```bash
python scaling.py qwen --device cuda
python scaling.py llama --device cuda
```

For a quick integration check using one existing short question, run `python scaling.py qwen --device cuda --profile smoke`. The launcher writes live subprocess output and tracebacks to `worker.log` in the profile directory. Use `--status` for current progress and `--report` to regenerate figures for a partial or completed profile. Use the same `--work-dir` on every command if overriding the default. One machine can prepare the assets and the external manifest before another machine starts. Across separate disks transfer the shared `passages.json` and `workload.json`. Every model verifies the manifest and code fingerprint. A lock prevents two workers writing the same model run.

## Fit a completed pilot to a 50-hour total

When Gemma's original planner records `minimum_exceeds_limit`, preview the compact schedule on the machine with the calibration results. The preview reads the existing files, prints the estimated hours, passage counts and conditions, and uses no GPU.

```bash
python compact_study.py
```

Use `python compact_study.py --launch` to freeze that schedule and start or resume Gemma production on the visible CUDA GPU. Use `--freeze` to save the plan without launching a model. The first freeze archives the refused forecast as `workload.before-compact.json` alongside `workload.json`. Qwen and Llama use the ordinary production commands above and the same frozen workload.

The planner reserves positional placeholder swaps across six passage lengths, including an evaluation passage with exactly 128 positions for each tokenizer. On one short passage it crosses all four swap laws with the same eligible positions, and compares position, word, syntax, potential-guided and size-matched random groups under one law. It then buys independent passages, further paired controls, contiguous groups and additional short-input groupings as the budget allows. The per-fit methods, interaction orders, top-128-plus-OTHER output, row limits and time limits stay calibrated. A planned cell counts as a fidelity comparison only when both methods return finite scores. The workload lists which planned comparisons have passage replication.

The budget uses the full elapsed Gemma calibration time, the saved startup allowance, one native Interpreto charge per selected passage and the measured cost of each selected condition with a 25% contingency on production work. Fifty hours is the maximum **forecast** including calibration. The supervisor retains the 72-hour cumulative **wall-clock limit**. Actual times can differ across passages, group sizes and GPUs.

## What changes in a cell

- **d** counts real tokenizer positions of the explained passage, **d′** counts retained groups, and **L** includes the instructions, question, choices and any added BOS token. **r** is the maximum interaction order, 1–5. The 128 output token IDs are chosen once per intact prompt. The 129th coordinate is the remaining vocabulary mass.
- The all-token panel includes punctuation and word fragments. The matched panel uses the intersection of positions admitting the contextual one-token edit. Fixed positions keep their original IDs. Both data panels report their token coverage. Each model sees the same text and uses its own pinned tokenizer.
- Eight fit anchors include the intact input. Four modified recipients and the original prompt get explanation coefficients. A separately drawn bank of eight anchors provides fresh-donor scoring. The standard dense edit fraction is 5/6. A separate density control fully edits alternating non-native donor rows.
- Exact Sobol–ANOVA predicts using the signed Boolean expansion through the indicated degree. The original Interpreto first and total scores provide sensitivities. Its isolated worker applies the original attribution algorithm to the explained passage within a fixed prompt. The matched Interpreto arm applies the official aggregator to the experimental donor game. Both record the native winning-token sensitivity. Their results are available separately from the reconstructions.
- Regrouping changes the intervention. A pair of conditions at equal d′ can still represent different models of what can change together. Exact small-game reference scores and dense estimator results carry their own eligibility and memory statuses. SPEX records the effective recovered degree and shares expensive passage evaluations across channels.

## Measurements and stopping

The primary clock covers a cold-output-cache fit on an already loaded model. Group calibration has a separate timer and is added to setup-inclusive time. The replay clock measures the algorithm with the same model outputs available in RAM and verifies agreement with the live run. Model evaluations used for fresh truth, span removal or accuracy auditing sit outside both fit clocks. Record the device, numeric precision, rows, GPU batches, tokens, peak allocated GPU memory and term counts. Different GPU models warrant separate timing summaries.

The shared production defaults use 24 proper coalition probes plus the intact endpoint, a requested budget of 1,024 coalition samples for sampled estimators, up to 32,768 physical input rows per fit and a 180-second fit limit. At the 128-length all-token, positional, standard placeholder cell, every method receives 2,048 coalition samples where applicable, 98,304 model rows and 1,200 seconds per fit. This makes room for a true degree-five SPEX attempt on all five recipients. The lattice's independent convergence criterion is relative mean-squared error of 0.05 on the anchor outputs. The fit limit charges its subset search and recipient coefficients together. Completion, search stop reason and degree eligibility should accompany all comparisons. Frozen exact references are restricted to at most eight groups. At incomplete controls or undefined variance, the corresponding value is missing.

The Gemma pilot forecasts end-to-end condition costs with a 25% margin. It reports the ten measured lattice/SPEX high-dimension outcomes, including censored fits, and separately prices the ordinary and extended 128-position conditions. The planner considers a full grouping-by-swap crossing and a balanced version that rotates the four nonpositional groupings over the four swaps on long passages. Both preserve the full small-input crossing, long positional laws, contiguous controls and all three models’ matched workload. The planner reserves one passage per length and actual 128-position examples for every tokenizer, then fills additional passages up to the 48-hour target. If the measured minimum exceeds 72 hours, it records the forecast and declines to freeze a runnable workload. Elapsed pilot and production time share a 72-hour clock per model. The physical-row allowance is identical across methods, while the actual numbers of rows used often differ. The report's time-to-target is the fastest independently measured successful configuration reaching the target and should be interpreted alongside its coverage.

Reconstruction compares the 129-vector across masks of each recipient using both fit and fresh donors. For correctness, distinguish the native model answer, the recipient's actual edited answer, and individual donor-hybrid answers. The last measure also contains donor-to-donor variation because the reconstruction targets a donor mean. Answer-choice probabilities are saved separately even for option IDs outside the frozen top 128. MultiRC evidence scores use human annotations and a common token budget. Span-removal effects compare equal-length contiguous spans under fresh replacements.

The lattice stopping loss uses the frozen 129-dimensional output on each complete fit-anchor sentence. `search_anchor_r2` records this objective, and `searched_terms`, `search_fraction` and `retained_fraction` show how much of the order-limited lattice it needed. An order limit can bind before the anchor target is reached. The primary `fresh_r2` measures predictions across proper coalitions for independently edited recipients using a fresh donor bank. Both banks include the intact prompt as their first row. The remaining seven donors (two in the smoke run) are redrawn. The `original_fresh_r2` heatmap answers the same question about the original prompt. Its single unedited endpoint is described by total variation. Some estimators impose endpoint agreement by construction. The report can recover original-prompt scores from previously saved prediction arrays with no model calls.

`paired_cost_fidelity.csv` counts where either method ran faster at the same requested order and attained at least its competitor's fresh-donor R². A second set of comparisons allows an absolute loss of 0.02 R². Both use the same passages and conditions, include grouping cost, and report missing pairs. The fixed-budget tables independently compare all completed orders within common physical-input and time allowances. `batch_precision.csv` compares identical model inputs evaluated singly and together on one passage per length, outside the fit timers. The maximum absolute probability change and a same-batch repeat help interpret small numerical discrepancies.

The external run holds `plan.json`, `progress.json`, `warmup.json`, and `cases/` with the original prompt, banks, masks, true and predicted probabilities, fit timing and statuses. The original native Interpreto worker runs after the primary model process exits, so any vocabulary resizing stays local to that worker. The report directory contains the per-model dimension/order heatmaps and their underlying data. Keep raw files when moving a run if further analysis is planned.
