# Paper run

The paper run compares one adaptive lattice search with KernelSHAP-IQ, SVARM-IQ, Faithful Shapley interactions, signed Boolean Sobol–ANOVA and XGBoost ProxySHAP. Official Interpreto first and total Sobol indices supply a separate token-ranking comparison. Each method explains the same intact prompt's 128 highest-probability next tokens and the summed probability of all other tokens. Primary outcomes are local reconstruction, distinct model inputs paid for, and interactions retained at a matched reconstruction level. The definitions and limits on interpretation are in the [metrics and pilot findings](PAPER_RUN_METRICS.md).

| Command name | Frozen checkpoint |
|---|---|
| `qwen2b` | `Qwen/Qwen3.5-2B` |
| `llama` | `meta-llama/Llama-3.2-1B-Instruct` |
| `gemma-base` | `google/gemma-4-E2B` |

## Install

Use the same checkout and shared results directory on all three CUDA machines. The default results directory is the checkout's sibling `token_decomposition_study_results`. Supply `--work-dir /path/to/your/results` on each command to change it. Prepare a CUDA-compatible PyTorch installation in the main environment and authenticate once with Hugging Face if the checkpoint requires access. Use an existing tested spaCy English model or install it. The ProxySHAP process requires a separate Python 3.12 environment because its official shapiq version differs from the main estimators.

```bash
.venv/bin/python -m pip install -r requirements-compare.txt
.venv/bin/python -m spacy download en_core_web_sm
python3.12 -m venv .venv-proxy
.venv-proxy/bin/python -m pip install -r requirements-frontier-proxy.txt
.venv/bin/python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'
```

If DEEL provides Python 3.11 for the main study and the `python3.12` executable is missing, use the following in place of the two ProxySHAP installation lines. This installs the interpreter and proxy dependencies in user-owned storage.

```bash
.venv/bin/python -m pip install uv
.venv/bin/uv python install 3.12
.venv/bin/uv venv --python 3.12 .venv-proxy
.venv/bin/uv pip install --python .venv-proxy/bin/python -r requirements-frontier-proxy.txt
```

If the login node has internet and the compute nodes are offline, stage the checkpoints and public data in advance. Otherwise calibration prepares them automatically. Standalone asset staging and software installation are outside the experiment clock. Calibration includes its own staging time, startup, data hashing and model loading.

```bash
.venv/bin/python paper_run.py prepare qwen2b
.venv/bin/python paper_run.py prepare llama
.venv/bin/python paper_run.py prepare gemma-base
```

## Measure, freeze and run

On each **intended CUDA host**, start its calibration. Choose the visible GPU with `CUDA_VISIBLE_DEVICES`. Each command below belongs on its own available GPU. They can run concurrently in three terminals or tmux sessions. Each measures one short deletion game, the new attention intervention on the same passage, and a longer placeholder-swap game. Calibration records actual editable dimensions and input lengths for every candidate on that model's tokenizer. The initial benchmark fit and scoring stages are timed independently.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python paper_run.py calibrate qwen2b
CUDA_VISIBLE_DEVICES=0 .venv/bin/python paper_run.py calibrate llama
CUDA_VISIBLE_DEVICES=0 .venv/bin/python paper_run.py calibrate gemma-base
```

Once all three print success, run the following command **once**, on any host with the same results storage. It uses only timings and tokenizer dimensions to choose an identical set of passages, interventions, orders, query budgets and donor counts. Every model gets the sparse lattice's native fit in the complete comparison. The common exact order ceiling is the minimum eligible token count across tokenizers, capped at ten. One complete deletion case must support all ten orders on all three models. The calibration passages are excluded from final evaluation.

```bash
.venv/bin/python paper_run.py freeze
```

Then start one job per GPU on the corresponding calibration host or the same GPU model. These commands start detached supervisors and return immediately. Follow a run from any host with shared storage using the status command. Repeat the launch command to resume interrupted work with its original time ledger.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python paper_run.py qwen2b --detach
CUDA_VISIBLE_DEVICES=0 .venv/bin/python paper_run.py llama --detach
CUDA_VISIBLE_DEVICES=0 .venv/bin/python paper_run.py gemma-base --detach
.venv/bin/python paper_run.py qwen2b --status
```

## What fits in 48 hours

A per-model hard allowance reserves two cumulative hours for calibration, 44 for the study, and two for automatic CPU reporting after releasing the GPU. The watchdog and persistent clocks cover interrupted attempts. Time between commands and scheduler queues is excluded. At the limit the runner preserves committed fits. Missing fits and cases must be counted as censored. Outputs can be regenerated independently from a saved database using `paper_run.py MODEL --report`. The two-hour reporting window is enforced by the automatic launcher.

The default forecast target is 40 hours, including the calibration reserve, 30 minutes allowance for final reporting, and 35% contingency on measured study costs. The design prioritizes more independent passages, then more intermediate query budgets. It can select 2–8 new held-out passages at each reference token count of 6, 8, 10 and 12, for 8–32 passages in total. The frozen plan records all model-specific eligible dimensions. A common design that exceeds the forecast threshold even at the minimum sample size prevents launch and leaves the estimates in `design/candidate_forecasts.json`.

A concrete pre-calibration scenario with four evaluation passages per stratum has 16 passages, 100 games and 21,810 scheduled jobs per model. The reference by the pilot cost profile is 4.73 hours of inference and 1.18 hours of other processing. Multiplying inference by the nominal active-parameter ratios (2.0, 1.23 and 2.3 billion relative to 0.8 billion), leaving host processing fixed, and varying assumed GPU throughput gives the following hours including the forecast reserves.

| Model | Equal per-parameter throughput to pilot Mac | Twice that throughput | Four times that throughput |
|---|---:|---:|---:|
| Qwen 2B | 20.1 | 12.1 | 8.1 |
| Llama 1B Instruct | 13.9 | 9.0 | 6.5 |
| Gemma E2B base | 22.5 | 13.3 | 8.7 |

These are scenario estimates for this fixed panel. GPU type, memory bandwidth, attention implementation, sorting, donor overlap, tokenizer lengths and batching affect actual runtime. Attention initially uses 1.5 times the deletion inference cost because the Mac pilot did not test a genuine attention mask. The remote freeze replaces this with the measured relative cost, floored at one. It also scales fitting and truth acquisition from model-specific development timings. Check `paper_run.py estimate` for machine-readable scenarios and `design/paper_plan.json` for the actual forecasts and selected workload.

## Design and outputs

Each retained passage gets all-position placeholders and contextual swaps, the same laws applied to informative positions with the rest fixed, direct token deletion, and fixed-position attention masking. The first eligible passage in each of the 6- and 8-token strata adds uniform and Zipf swap sensitivities. The direct interventions have a deterministic anchor. Varying the donor prefix in those arms does not add donor diversity. The paper has separate tables for a complete finite reference and a sampled budget frontier. KernelSHAP-IQ and SVARM-IQ target the same exact k-SII index. ProxySHAP is still a fitted tree surrogate even with complete coalition training data. For shorter games all selectors can be enumerated. Affordability limits, flat outputs and rank failures stay visible. The 20-minute per-fit guard applies across methods. Paired fivefold cost and cold-time analyses use recorded outcomes at the same fidelity target. Every baseline may run through its frozen limits even when it passes the lattice's fivefold cost. This preserves uncensored comparisons at other thresholds.

A first pass covers every condition with complete-reference fits where eligible, the principal matching budget, and donor prefixes of two, four and eight. The next pass fills orders and budgets. The final pass repeats seeds, tests the reference cutoff and obtains fresh-cache standalone timings. These waves prioritize the widest matched coverage when a time window expires. The model outputs used by a method in replay mode are charged to that method's own distinct-input counter. Replay elapsed seconds contain physical cache savings. Use the independent cold timings when comparing deployment speed. Independent scoring and setup are recorded separately.

Runs live in `runs/paper_run/<model>/paper/`. The immutable `manifest.json` records code hashes, package versions, checkpoint identity, features and conditions. The SQLite database retains committed per-method results. Under `cases/` are intact output coordinates, selected feature positions, banks, physical response caches, truth and validation arrays, acquisition costs and compressed fitted interaction coefficients. `report/` contains the reconstructed tables and paired analyses. The shared design directory contains the public case hashes, materialized corpus records, the three hardware measurements, shortlisted forecasts and the frozen plan hash. The distribution includes a compact timing profile derived from 23,995 measured pilot jobs, SHA-checked at load, plus public sample identifiers. The full public text is reconstructed and verified against its hash when preparing the inputs.
