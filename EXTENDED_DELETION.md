# Extended Qwen and Llama deletion studies

The original 48-passage Qwen3.5-2B comparison took 24 minutes on DEEL. The extension tests whether the evaluation cost, sparsity, and token-pair findings persist on fresh passages, with a second random design and with 9 or 10 editable positions. The three grids contain 256, 512 and 1,024 possible token-deletion patterns respectively. All 129 output coordinates stay fixed to the intact prompt's top 128 and OTHER. The original 8-position protocol and run directory remain available.

## Three-model paper table

Use the current Qwen3.5-2B extension as the reference. From the Mac checkout, run each command in its own terminal, or detach the first session with Ctrl-b then d.

```bash
./start_matched_deletion.sh llama deel16 1
./start_matched_deletion.sh gemma-base deel16 0
```

These commands start separate tmux sessions. Both wait for Qwen to finish before loading GPU weights. They use `meta-llama/Llama-3.2-1B-Instruct` and `google/gemma-4-E2B`. Each runs to the end of one shared passage list with no wall-time cutoff. The host and GPU arguments can be changed when the same results directory and environment are available there. Launching the same command again attaches or resumes. The earlier `start_extended_llama.sh` starts the separately timed study.

The common list starts with all completed two-seed Qwen passages. The time limit of the original Qwen job thus determines the starting sample size. Before looking at model outcomes, the program checks the entire deletion grid under all three pinned tokenizers. It requires the same text after every deletion and the same pattern of duplicate physical inputs. The design file lists every tokenizer exclusion and its reason. Model-specific token IDs, top-128 tokens and native beginning-of-sequence handling are expected. Every method sees the same prompt format, delete-and-close-the-gap rule, retention weight (.80), budget fractions, anchor mask draws, validation mask draws and seed pair as in Qwen. CUDA precision, requested batch size and the recorded software versions come from Qwen's saved protocol. The shared inference code records any numerical or memory-driven batch fallback for each model.

The last run writes the joint paper tables under `runs/deletion-matched-v1/report/` in the external results directory. `paper_by_budget.csv` averages the two seeds within each passage, then summarizes the same scored passages for every model and method. `paper_by_dimension_and_span.csv` separates 8, 9 and 10 positions and whole spans from windows. `counts.json` and `passage_coverage.csv` show the denominators and exclusions. These tables describe the tokenizer-compatible subset of the Qwen reference. To rebuild them in the matched checkout, run `.venv/bin/python matched_deletion_table.py --work-dir "$HOME/VSC/token_decomposition_study_results"`.

## Timed extensions from a Mac

From this checkout, using the same SSH host alias and authenticated account as the original run:

```bash
./start_extended_qwen.sh deel16 0
```

For the seven-hour Llama-3.2-1B-Instruct extension, use the following command on the Mac.

```bash
./start_extended_llama.sh deel16 1
```

Its tmux session is `llama-deletion-7h`. It saves results under `runs/deletion-extended-v1/llama`. Llama uses the same text and editable span from the frozen Qwen queue wherever its own tokenizer yields the same number of editable tokens. The queue records the original Qwen index and digest, along with counts of omitted passages. Cross-model comparisons should pair completed passage IDs, dimension and span type. Different device speeds can give different numbers of completed passages.

The Qwen launcher starts or reattaches to `qwen-deletion-7h` in tmux, fetches the published branch, checks out the **local commit's exact SHA in a separate remote worktree**, and reuses the remote environments. It writes the extended results to the sibling results directory under `runs/deletion-extended-v1/qwen2b`. The second argument is the physical GPU index on the specified host. Use Ctrl-b followed by d to detach.

```bash
ssh -t deel16 'tmux attach -t qwen-deletion-7h'
ssh deel16 'cd ~/VSC/token_decomposition_study_results/runs/deletion-extended-v1/qwen2b && cat clock.json progress.json forecast.json'
```

If setup exits before progress appears, read `worker.log` in that directory. Rerun the same launch command to resume. To download the **original** Qwen run with a coverage and checksum check, run `./download_short_qwen.sh deel16` from the Mac checkout. This helper preserves the completed production report and per-passage metadata and prints the actual transfer size.

## Work and stopping rule

The program freezes up to 3,000 distinct passages before inspecting their predictions. It excludes the first run's passages and the earlier pilot exclusions, deduplicates normalized editable text and source passages/documents, and balances tasks within each dimension and span type. Its fixed queue alternates 8, 9 and 10 positions. At each dimension it prioritizes complete question or passage spans. Once exhausted it takes a reproducibly chosen contiguous window from a longer text and fixes all other tokens. The reports separate whole spans from windows in context.

Per passage, the program collects the model outputs on the complete grid once and runs both seed 0 and seed 1. Each seed changes the random comparator draws, the lattice's anchor bank, and the 128 paid validation draws. All seven readouts use the same local game at each seed, eight budget fractions from one quarter to the whole grid, and the same accounting of distinct purchased physical inputs. The two lattice readouts share the same search per seed. The other predictors are KernelSHAP-IQ, SVARM-IQ, Faithful Shapley, signed Sobol–ANOVA and official first-order XGBoost ProxySHAP. Report reconstruction, charged inputs, support, pair/triple recovery, and common-basis support to R²=.90. Common unqueried-mask scores record their coverage. Sensitivity scores at retention .65 and .90 evaluate the predictors fitted at .80. Average the two seeds within passage before computing population summaries.

The initial timing estimate uses the completed short Qwen clock when available. Timings for complete two-seed passages on the current GPU and CPU supersede it. The scheduler uses time and dimension alone. It aims to finish a whole passage near **7 cumulative active hours**, with a six-hour minimum goal and a hard watchdog at **8 hours** including retries. It may close early if the next passage cannot safely fit in the remaining time or if it exhausts the frozen queue. It never pads time. Environment installation, time disconnected between attempts, and SSH login sit outside the active clock. The workload includes inference on the GPU and estimator fitting on the CPU.

The program checkpoints each grid and seed, publishes interim tables after the first three passages and approximately every 30 minutes, and records the final stop reason. Use `extended_deletion.py --report` from the pinned remote worktree to regenerate reports from all completed passage pairs after an interruption. Coverage includes excluded seeds and partial passages. The elapsed time needed for the three dimensions can differ, so the resulting sample counts are empirical.
