# Token deletion, reconstruction and explanation size

The study tests whether the smaller dictionary seen with intact-centered InterQAt on Qwen3.5-0.8B replicates on Qwen3.5-2B, Llama-3.2-1B-Instruct and Gemma-4-E2B base. The question is whether each method can explain the same model response with fewer distinct evaluated inputs or fewer interactions at comparable accuracy.

## Run on DEEL

Use a shared results filesystem and the same checkout on each host. The scripts use an existing CUDA-enabled Python 3.11+ environment at `.venv`. The two official shapiq versions are installed in separate environments. Authenticate with HF on the host if the gated Llama or Gemma files are not already prepared. These setup commands only need to run once per shared checkout.

```bash
./setup_deletion.sh
.venv/bin/python deletion_panel.py
```

The second command freezes the common passages before accessing model responses. It uses all three pinned tokenizers and the pinned public datasets. A cached study checkpoint or access to the corresponding tokenizer files is sufficient. There is no need to download the other two models' weights on a host that runs just one model. Starting a worker also freezes the panel automatically if necessary.

Run the appropriate line on each assigned GPU host. The second argument is its physical GPU index. Each invocation starts a detached tmux session, records the log externally and returns to the shell.

```bash
./start_deletion.sh qwen2b 0
./start_deletion.sh llama 0
./start_deletion.sh gemma-base 0
```

```bash
.venv/bin/python launch_deletion.py qwen2b --status
tail -f ../token_decomposition_study_results/runs/deletion-tradeoff-v1/qwen2b/worker.log
```

Use `DELETION_WORK_DIR` with the shell launcher, or `--work-dir` with the Python commands, for a different shared results directory. Each model gets its own lock, cumulative 48-hour clock and results folder. Repeat its original launch after an interruption. Completed acquisition grids, method tables and ProxySHAP passages are reused. The default launcher includes ProxySHAP and marks the clock complete only if the supplement and final tables finish. `launch_deletion.py MODEL --core-only` runs only the primary estimators. If an initial CUDA inference batch is too large, the worker retries with progressively smaller batches. The model weights must fit on the chosen GPU.

## What is fixed

- Target 48 new public passages. If only 32–47 distinct passages qualify, retain all of them. Fewer than 32 stops the study before inference. Each passage has exactly eight editable model-token positions under **all three** pinned tokenizers. The text span, prompt, question and choices are shared across models. Subword boundaries may differ. The exact native positions, answer label IDs, intact top-128 token IDs and prompt lengths are saved. Prior short deletion pilot and follow-up passages, normalized spans and known MultiRC source documents are excluded. Candidates from the pinned question benchmarks and MultiRC are selected by stable hash while balancing the tasks with eligible texts. The realized dataset breakdown is in `design/panel.json`.
- Physically delete any subset of the eight positions. Answer options and all text outside the specified span stay fixed. For each of the 256 masks, the output is the intact prompt's top-128 next-token probabilities plus remaining mass. Local reconstruction weights masks by independent token retention with probability 0.8. For one passage it is one minus weighted squared vector error divided by the weighted squared variation of true model outputs. The complete-grid score includes purchased edits. A secondary score uses only edits unqueried by all core fits at that cap and reports their probability mass.
- All methods get caps of 64, 96, 128, 160, 192, 224, 240 and 256 distinct model input sequences per passage. Each method pays for the union of the intact input, fit inputs and validation used to choose a model, including rejected orders or lattice checkpoints. Repeated physical inputs are counted once. Independent exhaustive scoring is recorded separately from these costs. Up to 12,288 distinct reference input sequences per model cover all 48 audit grids. The collector also does padding, intact reads and numerical repeat checks. The runner enumerates candidate sample sizes using only their input IDs. This gives each baseline the largest design it can afford even when overlap with validation makes paid cost nonmonotone. Fitting replays those paid queries without running the neural model again. Solver replay timings and physical model collection time are separate.
- Compare the **same lattice search** with its original and intact-centered reconstruction formulas. The centered formula accumulates the extra effect of deleting each visited token subset around the intact input. KernelSHAP-IQ, Faithful Shapley and SVARM-IQ use the archived shared coalition proposal. Signed Sobol–ANOVA produces a reconstructing predictor. The separately isolated official XGBoost ProxySHAP worker returns its first-order additive prediction and a diagnostic raw tree score. Only the additive readout enters the main comparison.
- A case-specific frozen sampling seed and 128 validation draws are shared as in the pilot. Order/checkpoint selection uses purchased validation responses. The complete audit grid supplies reference scores, pair and triple effects. Flat-output cases, on which local or validation variance is undefined, are identified in the coverage metadata. They are never assigned an artificial perfect score.

## How to read the paper tables

**Primary summary.** Report the arithmetic mean local reconstruction R² and between-passage sample SD for every method, with the median provided alongside. Every passage has equal weight within a model. The two prespecified reporting caps are 128 and 224. Show the other six caps in the supplement. SD measures variability across passages under the fixed seed. Descriptive 95% paired bootstrap intervals use 10,000 resamples of passages within each model and cap. The intervals are unadjusted across comparisons. The paired counts and coverage show how often a selected method wins.

**Resource table.** Report median actual unique model inputs and median nonconstant interaction count. One distinct token subset counts once across the 129 outputs if the norm of its coefficient vector exceeds `1e-12 * max(1, largest norm)`. The primary estimator audit also counts at `1e-9`. An all-or-nothing resource claim can be tested per passage. The strict comparison requires at most as many inputs, at most as many terms, and at least one strict saving. Report both exact fidelity dominance and a descriptive 0.01 R² tolerance. We chose 0.01 as a practical margin. A formal test of equivalence would require an independently justified tolerance and its own analysis.

**Equal-fidelity comparisons.** At R²=0.90 report all methods' success counts and the lowest actual evaluation count among successful tested caps. Comparison counts include joint successes, ties and failures for either method. This cost is retrospective because the true reference outputs identify which caps reached the target. As a secondary check, re-express all primary predictors in a shared deletion basis and a shared orthogonal Bernoulli basis. Report the ranked terms needed to reach the same target under each representation. The fewest terms in these tested prefixes is an empirical compression measure.

**Interpretability check.** From the complete true model responses, subtract lower-order effects and rank the strongest pairs and triples by their joint deletion effect. Report top-three recovery on each passage, including ties and undefined rankings. This measures recovery of model behavior. Human judgements of explanation quality would need their own evaluation.

The main outputs are in `runs/deletion-tradeoff-v1/MODEL/report/`. Use `publication_reconstruction.md` and `publication_resources.md` for the two ready-to-paste tables, `publication_paired_cost_to_90.csv` for the matched threshold comparison, and `counts.json` for coverage. When all models have finished, combine their CSVs with one command.

```bash
.venv/bin/python merge_deletion_tables.py
```

The combined tables keep the model column. The merger checks all three revisions, the common passage digest, completion and ProxySHAP coverage.
