# Local token reconstruction

One explanation predicts Qwen’s next-token distribution around one prompt. Its 129 coordinates are the intact prompt’s top 128 token IDs and their remaining probability mass. The feature dimension is the number of editable token positions. Passage length and total formatted input length are recorded separately.

## Run the pilot

Use the main study environment with `requirements-compare.txt`, its prepared Qwen checkpoint, spaCy English parser, WordNet, and benchmark data. The main estimators use shapiq 1.4.1. Install the ProxySHAP worker separately so that it can use its official shapiq 1.9.0 implementation and XGBoost. The environment variable `INTERPRETO_WHEEL` can point to an existing verified Interpreto 0.5.2 wheel. ERASER MultiRC evidence comes from the prepared data or scaling manifest. Prepared assets and output files live outside this checkout.

```sh
python3.12 -m venv .venv-proxy
.venv-proxy/bin/python -m pip install -r requirements-frontier-proxy.txt
python local_frontier.py qwen --profile mac-pilot --device mps --hours 6 --detach
python local_frontier.py qwen --profile mac-pilot --status
```

By default both commands use the sibling directory `token_decomposition_study_results`. Use `--work-dir` to select the prepared data and model directory and `--output` to select a separate result root. Use the same values for launch and status. A run interrupted by a crash resumes with the same launch command. Completed jobs are stored transactionally. Active time, including setup and reporting, carries forward on restart. The detached supervisor continues when the terminal closes. The Mac must stay awake to compute.

## Read the results

The report is under `runs/local-frontier-v1/qwen/mac-pilot/report`. Start with `RESULTS.md` for current coverage and matched findings, and `table_A_summary.csv` for full-bank reference calculations and `table_B_summary.csv` for budgeted fits. In Table A, KernelSHAP-IQ and SVARM-IQ share one exact k-SII target. The ProxySHAP full-data row gives the fidelity of interactions extracted from its fitted tree. Interpreto returns first and total sensitivities and has its own attribution table. Signed Sobol–ANOVA produces the reconstruction by order.

Each editable position is independently kept with probability .8 for the primary local score. The numerator is expected squared Euclidean error across the 129 coordinates. The denominator is the sum of the 129 true coordinate variances in that neighborhood. Local R² equals one minus their ratio. A flat response has no defined R². On complete games, the score is the exact weighted average over every selector. On larger games it is estimated on a reproducible 128-selector sample. A separate selector sample is used to choose an order or compression level. The native lattice tolerance uses the actual search-anchor reconstruction error. These two criteria answer different questions.

A physical query is one distinct compact model-input sequence. Duplicate requests, repeated padding rows, and 129 output coordinates do not multiply this count. Physical rows actually processed, padding, batches, model time, the standalone cost of using a frozen predictor, and reporting overhead are saved separately. Most pilot fits reuse numerical responses with **independent per-method accounting**. Only rows marked `cold` measure live end-to-end wall time. Every such fit starts with an empty response cache and rebuilds its coalition geometry. Inspect `cases/<case>/<intervention>/batch_stability.json` and the saved batch protocol for checks on numerical consistency.

The token-change schedule is paired by passage across swap laws. For each law, informative-position donors are the restriction of the corresponding all-position donors. The five core games combine all positions or selected content positions with either placeholders or contextual alternatives, plus direct deletion of all editable positions. In the informative games, other words stay present. An unreplaceable contextual position is recorded and stays unchanged. On the deletion game the remaining IDs close up and retain their original order. Its score has no fresh-donor interpretation. On the swap games, the independently resampled donor bank retains the shared native anchor. A stricter sensitivity uses only new donor rows when any exist.

The pilot schedules four disjoint passages at each of 6, 8, 10 and 12 Qwen tokens. One is for development and three for evaluation. Each of the 16 passages receives all five interventions. Four additional uniform/Zipf conditions give 84 planned conditions. Complete grids are reserved for games of at most eight features and two ten-position deletion games. In the wider sweep the requested order runs through min(10, editable positions). The lattice reports its native stop and truncated readouts from that same fitted support. Where a physical limit is reached, read the status and the actually purchased support. Larger requested orders alone provide no evidence that the underlying function required them.

Use `validation_selected_thresholds.csv` and `paired_at_same_threshold.csv` for evaluations and terms at matched .90, .95 and .99 fidelity. Look at counts alongside means or medians. A missing fit does not establish a reconstruction advantage. At each displayed-term budget use both native and common-product-basis curves. A token subset counts once across all 129 channels. The intercept is free in the displayed-term count and remains part of the fitted predictor. On complete games the signed orthogonal decomposition also supplies the best achievable local error at each degree in `degree_floor.json`.

Each condition saves bank identities, gold labels/probabilities, selector truths, fitted coefficients, stopping reasons, solver metadata and timing, so its score can be recomputed. Positive-only evidence windows have limited diagnostic value. The meaningful ranking comparison requires both annotated and unannotated eligible positions. The gold label concerns the benchmark question; on edited inputs it represents persistence of that original answer.

## Prepare a matched DEEL study

Export the pilot’s measured costs and a disjoint, outcome-blind passage manifest. On the intended GPUs run a short calibration for each model, then freeze one design using the slowest model’s measured forecast. The shared design stores the actual feature count for each tokenizer; orders must be valid across all models. GPU speed and the final workload remain open until these measurements exist.

```sh
python frontier_freeze.py export --wait --pilot-dir "$PILOT_DIR" --bundle "$BUNDLE" --work-dir "$WORK"
python frontier_freeze.py calibrate qwen  --bundle "$BUNDLE" --work-dir "$WORK" --device cuda
python frontier_freeze.py calibrate llama --bundle "$BUNDLE" --work-dir "$WORK" --device cuda
python frontier_freeze.py calibrate gemma --bundle "$BUNDLE" --work-dir "$WORK" --device cuda
python frontier_freeze.py freeze --bundle "$BUNDLE" --models qwen llama gemma --target-hours 48 --hard-hours 72
python local_frontier.py qwen --profile deel-study --device cuda --work-dir "$WORK" --design "$BUNDLE/frozen.json" --detach
```

Substitute the external pilot directory, bundle path and prepared study directory for the three shell variables. After a successful freeze, use the same last command with each other model. The calibration and export commands do not launch the production study.
