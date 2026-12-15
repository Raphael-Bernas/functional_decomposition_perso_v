# Token lattice decomposition study

This study measures how well an empirical lattice search reconstructs the next-token output of Qwen3.5-0.8B, Gemma 4 E2B Instruct, or Llama 3.2 1B Instruct. It runs a separate search for each prompt and experimental condition. A prompt’s answer label is used to score the intact model and define selected output coordinates.

The [top-128 comparison](COMPARISON.md) measures reconstruction R² and runtime at maximum interaction orders 1–5 for the lattice, five shapiq arms, and exact Sobol ANOVA. It also compares Interpreto's first and total sensitivities with their exact values.

The convergence study fits one unrestricted lattice per token game and compares its order readouts, physical input counts and wall time with KernelSHAP-IQ and exact Sobol–ANOVA. It has a separate launcher and result directory. [Fair comparison protocol and commands](FAIR_COMPARISION.md)

The Qwen token study tests whether discovered word-group interactions transfer to new lexical items and how the lattice fares on independently measured high-order responses. [Qwen study protocol, launch and results](ACL_STUDY.md)

The [paper run](PAPER_RUN.md) measures local reconstruction, inference evaluations and the sparsity of interactions on Qwen3.5-2B, Llama 3.2 1B Instruct and Gemma 4 E2B base.

The eight-token deletion replication compares intact-centered and original InterQAt with KernelSHAP-IQ, SVARM-IQ, Faithful Shapley, signed Sobol–ANOVA and first-order ProxySHAP on up to 48 new passages shared across those three models. It produces separate reconstruction and resource tables. [Deletion study and launch commands](DELETION_STUDY.md)

The extended Qwen study tests 8, 9 and 10 editable positions on fresh passages with two randomized designs. It sizes the workload on the assigned GPU to target seven active hours and saves each completed grid and fit. [Extended study and Mac launch command](EXTENDED_DELETION.md)

The [three-model deletion replication](REPLICATION.md) tests the local reconstruction and sparsity findings on fresh passages, with a single 48-hour allowance shared by all three models.

The [updated search comparison](UPDATED_SEARCH.md) adds the parent-potential and VIN-inspired searches to both deletion panels. One CPU replay covers all three models using their archived predictions.

## Set up on the remote machine

Use Python 3.11 or newer on Linux or macOS. On a CUDA host, install a PyTorch build compatible with the host's NVIDIA driver before installing the remaining dependencies. Use the checkout of this project as the working directory. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

| Command name | Checkpoint |
| --- | --- |
| `qwen` | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) |
| `gemma` | [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) |
| `llama` | [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/tree/9213176726f574b556790deb65791e0c5aa438b6) |

Llama requires access approval on its Hugging Face model page. On the download machine, sign in with `hf auth login`, or supply a read token through the `HF_TOKEN` environment variable or the cluster's secret mechanism. [Request Llama access](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)

## Launch one model

Run the command for the model you want. Each command runs the full 96-prompt, 15,552-condition plan in `configs/study.json`. It fetches the selected checkpoint and shared resources on first use, then runs the model from local files.

```bash
python study.py gemma --device cuda
python study.py llama --device cuda
```

Use `--device auto` to select CUDA, Apple Metal, or CPU in that order. On a multi-GPU host, give each launch its own GPU through the scheduler or `CUDA_VISIBLE_DEVICES`. Run the command from a persistent scheduler job or terminal session. The default 22-hour budget starts after asset preparation. Set `--hours` for the worker allocation. The supervisor accepts up to 24 hours per launch.

Model weights, benchmarks, and results are stored in the checkout's sibling directory `token_decomposition_study_results` by default. Use `--work-dir /path/to/persistent/storage` to choose another location and pass the same option when resuming or monitoring. Each model and profile has its own output directory, such as `runs/gemma-study` or `runs/llama-study`. A separate `--run-dir` can reuse the same downloaded assets for another run. The runner reads the verified WordNet ZIP directly from `~/.cache/token-decomposition-study/lexicons`. Use `--lexicon-dir` to select an existing cache or a private directory on the cluster.

```bash
python study.py gemma --prepare-only
python study.py gemma --device cuda --profile smoke
python study.py gemma --status
python summary.py --results-dir ../token_decomposition_study_results/runs/gemma-study
```

`--prepare-only` can stage the model and datasets on a login node for an offline compute node using the same storage. Try `--profile smoke` to check the accelerator, including full-vocabulary conditions. Use `--batch-size` if needed to fit the GPU, and keep it consistent when resuming the full run. Automatic precision uses FP32 on CPU, the original FP16 path for Qwen on GPU, and native BF16 for Gemma and Llama on compatible CUDA GPUs. Use `--dtype` for an explicit override. Compare timings from the actual accelerator and model.

To resume, repeat the same model, profile, and execution options with the same result directory and software versions. Each finished condition is checkpointed atomically and skipped on resume. The interrupted condition is recomputed. The worker checks the model revision, weight checksums, and tokenizer and configuration fingerprints. It rejects changes to a recorded plan. Existing results from the original Qwen run can be read with `summary.py`. Run the updated Qwen pipeline in a fresh directory.

The lower-level `assets.py` and `launch.py` commands accept `--model` and explicit asset paths. `preflight.py` counts candidate input sequences using the selected model's tokenizer. For a time estimate, pass recent throughput from that model with `--reference-tokens` and `--seconds-per-row`. Use `--help` for the full options.

## Matched full-vocabulary study

`full_vocabulary.py` runs Qwen, Llama, and Gemma sequentially on the selected device. For each model it creates one full-vocabulary condition for every combination in the completed study with a top-$k$ result. This yields 96 prompts and 3,632 conditions per model, including the main, grouping, tolerance, width, density, anchor-bank, and small control panels. It reuses the saved token rows, groups, and frozen vocabulary coordinates for each condition. Each new job records the IDs of its original comparisons. Model weights and precision match the archived run. The new and reference runtime and accelerator are recorded because kernels can change the numerical output.

The runner accepts completed result directories or compact reference archives. In the default DEEL layout it reads `runs/llama-study` and `runs/gemma-study-deel13`. To stage Qwen from a separate machine, export the inputs from the completed Qwen run and copy the small archive to `references/qwen-topk.tar.gz` under the DEEL results directory.

```bash
python full_reference.py /path/to/runs/study-v1 /path/to/references/qwen-topk.tar.gz
```

In the remote checkout, use the same environment as the original runs.

```bash
python full_vocabulary.py --device cuda
python full_vocabulary.py --status
```

Use `--qwen-reference`, `--llama-reference`, or `--gemma-reference` for a different source path. Add `--pilot-prompts 4` for a limited timing run or `--only gemma` to select one model. Full results go into `runs/full-vocabulary/{qwen,llama,gemma}`. Repeating the command resumes incomplete models and checks the reference fingerprints. The per-model wall limit defaults to 22 hours. For a long run, launch inside a persistent remote terminal session.

The lattice scores the full output distribution and additionally scores its reconstruction on the original top-5, 16, 32, 64, and 128 coordinates plus `OTHER`. The output includes all raw full-width metrics, the projected metrics, selected interaction terms, and a compact top-128 archive for each distinct fit. Grouping and calibration come from the original study, with their original audit records available separately from the new search timing. For a matched comparison, use the saved reference job IDs and compare on the same coordinates.

Full vectors use a 4 GiB host cache per prompt. Retained components above the 6 GiB host threshold spill losslessly to temporary scratch storage. Use `--scratch-dir` to specify a writable local volume with space for large fits. The worker saves compact projection matrices after scoring the entire vocabulary.

## Experimental design

The four tasks are ARC-Easy test, ARC-Challenge test, HellaSwag validation, and CommonsenseQA development. The selection is deterministic and label-balanced within each task. ARC is filtered to four-choice items. The task scaffold asks the model to continue `Answer:` with one option letter. We record both accuracy among the listed letters and exact next-token accuracy across the vocabulary. These scores belong to this prompting protocol. The same raw text is used across models. A fixed beginning-of-sequence token is prepended when scoring Gemma and Llama. Token boundaries, editable positions and vocabulary coordinates follow each model’s tokenizer. [ARC](https://huggingface.co/datasets/allenai/ai2_arc) · [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag) · [CommonsenseQA](https://aclanthology.org/N19-1421/)

The primary panel crosses four donor laws, three groupings and multiple output views for every selected prompt. Supporting panels use smaller nested samples. See `configs/study.json` for the precise panel sizes, shared controls and profiles.

| Lever | Conditions |
| --- | --- |
| Donor law | Multiple mask-like token replacements, uniform token draws, a corpus-frequency law, and coherent lexical replacements |
| Grouping | Individual positions, syntactic groups, and AGREED-inspired groups in the primary panel. Supporting panels compare other word and token groups, frequent or syntactic tokens fixed or isolated, alternative merge criteria, a matched random control and a partition rebuilt after a lattice probe. |
| Output | Next-token probabilities on fixed original-prompt top-$k$ identities plus `OTHER`, probabilities among the given answer choices, gold log-odds among the answer choices, and vocabulary entropy. Supporting panels include full-vocabulary probabilities, log probabilities, centered logits, temperature changes, and a fixed additive shift. |

The editable span is the question or story. Instructions, answer choices, and the answer cue stay fixed. Grouping changes which positions are copied together as one input variable. Every replacement preserves input length and positional slots. The empirical anchor bank starts with the intact prompt. Other rows come from the specified donor law. The calibration bank scores candidate groupings. The held-out bank estimates reconstruction on new donor draws from the same prompt and law, with collisions with search inputs recorded.

The four donor laws share the same position patterns at each prompt and profile. Positions are chosen from those with at least one lexical alternative that changes exactly one tokenizer slot. When the scope is overfull, nearby pairs are sampled from evenly spaced strata of eligible positions. This gives local groupings opportunities to merge and also covers multiple parts of the prompt. Selection uses token order and lexical eligibility. Lexical alternatives use WordNet with local POS and context, plus same-role alternatives for common function words. Such edits can change the answer. Uniform draws use ordinary tokenizer IDs, the frequency law uses WikiText-2 counts, and the placeholder law uses single tokens such as space, punctuation and zero. The sampler prefers fresh donor rows. With small lexical pools a realized row can recur, and the bank metadata records this. [WikiText-2 raw training file](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet)

The default bank edits at most two of eight active positions per row. An anchored finite difference vanishes if one of its coordinates matches between both rows. The primary panel can therefore reveal at most order-four interactions in exact arithmetic. The denser panel permits larger pairwise disagreements. Each job records the observed maximum group disagreement and the edit count, so interaction-order summaries can be interpreted against what the bank could expose.

Frequency-fixed and syntax-fixed comparisons keep the filtered positions at their original values, which changes the intervention domain. Read their raw errors and output variance alongside normalized scores. AGREED-inspired methods fit on a small calibration bank. The random comparator matches the AGREED group sizes. The adaptive rebuild uses a retained pair from the anchor-only portion of the position search, then recomputes the decomposition on the new groups. Charge the probe when comparing that grouping's standalone costs.

Given an empirical bank $B=\{z_1,\ldots,z_N\}$ and feature set $u$, the centered component is

$$
F_u(x)=\frac{1}{N}\sum_{j=1}^N f(x_u,z_{j,-u})-\sum_{v\subsetneq u}F_v(x).
$$

The search estimates the native lattice potential from the row and column means of the anchored components, schedules expansions by that potential, and checks whether empirical mean squared residual is at most $\epsilon$ times output variance on the anchor bank. Supporting panels vary $\epsilon$, toggle the reference energy gate, increase editable-position or anchor-bank limits, and enumerate all subsets for small exhaustive controls. Held-out scoring fixes the chosen support and evaluates its terms on each new donor row against the original anchor bank. These are additional model evaluations within the same prompt.

## Results

| File | Contents |
| --- | --- |
| `plan.json`, `device.json` | Exact configuration, source and code fingerprints, and device used |
| `launcher.json`, `launch_events.jsonl`, `worker.log`, `progress.json` | Launch history and current progress |
| `cases/*/native.json` | Original prompt, ground truth, top-token scores, answer probabilities and correctness |
| `cases/*/banks/`, `cases/*/partitions/` | Exact token replacement rows and grouping decisions |
| `cases/*/jobs/`, `cases/*/arrays/` | Selected interactions, order statistics, native contributions, search traces, reconstruction scores and arrays |
| `summary/` | Per-condition CSVs, native task scores, completion counts and interaction-order summaries |

Reconstruction metrics include vector $R^2$, explained variance, MAE, RMSE, tail errors, prediction agreement and top-token overlap. For probability outputs, the study also measures total variation, Jensen–Shannon, KL and Hellinger distances or divergences, and reports raw probability violations separately. The probability distances use a simplex projection of the reconstruction. Ground-truth task accuracy is defined on intact prompts because donor edits can change which option is correct.

The fixed additive shift adds $0.125$ to every choice-probability coordinate. In exact arithmetic it changes only the constant term. This gives a control for numerical sensitivity and stopping decisions. Temperature, output dimension and log-score transforms change the reconstruction objective. The full-vocabulary panel also scores its reconstruction after projecting it onto the same frozen top-32 coordinates plus `OTHER`.

Use the prompt as the independent unit for effect estimates. Summarize paired differences within the same prompts across methods. Output views have different units, so compare raw distances within a common output view or after a common projection. Logical distinct model-input counts describe each condition, and measured model rows describe the work actually done with reuse across conditions.

Interaction order counts the groups in a retained term. Order summaries report term counts, mean squared contribution energy and cumulative or incremental reconstruction after adding terms in order. With dependent inputs the terms can overlap or cancel, so the sum of squared term energies is descriptive rather than an additive share of explained variance. Use incremental reconstruction on the same evaluation rows to compare what each interaction order adds.

The [token length and interaction-order study](SCALING.md) adds up to 128 editable positions, SPEX, and native Interpreto sensitivity.

The [local token reconstruction benchmark](LOCAL_FRONTIER.md) compares query cost, local fidelity and interaction count on small complete games and on sampled games. It includes a resumable Mac GPU pilot and a calibration step for a shared DEEL design.
