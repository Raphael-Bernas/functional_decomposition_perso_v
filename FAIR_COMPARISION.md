# A convergence-first comparison on token inputs

The separate command and output directory are named `fair_comparision`. The paper question is whether one adaptively selected decomposition can reach the anchor tolerance and supply several useful interaction orders more cheaply than an order-specific estimator. Time, reconstruction quality and the fraction of cases with usable results are all outcomes.

## Run

Use the existing external study work directory. It must contain the original frozen `runs/token-scaling-v1/{passages,workload}.json` or the previously downloaded compact Gemma or Llama scaling archive. The full raw DEEL results are optional for historical reuse. The three models can run concurrently on separate GPUs using the same design.

```bash
cd ~/VSC/functional_decomposition_perso_v
source .venv/bin/activate
python -m pip install -r requirements-fair.txt
python fair_comparision.py gemma --plan
python fair_comparision.py gemma --device cuda
```

Substitute `llama` or `qwen` for the other models. The existing study environment uses the spaCy English pipeline. If missing, install it with `python -m spacy download en_core_web_sm`. The optional `--profile smoke` uses a separate directory and clock. The study loads the pinned checkpoint, verifies the tokenizer and recalibrates numerical batching on each game. A warmed model and a fixed single-threaded BLAS policy are used for the fits. One process per model owns an exclusive lock.

```bash
python fair_comparision.py gemma --status
python fair_comparision.py gemma --report
```

The same run command resumes completed stages. Each model gets a cumulative 72-hour wall-clock limit, including preparation and reporting. The supervisor stops near the deadline and retains paid terms. Completed fits, truths, full response tables and cost measurements are atomic checkpoints. An interrupted individual fit restarts with a cold cache on a fresh attempt. In a hard kill, `--report` recovers the longest fully saved prefix from interrupted attempts. Use tmux on DEEL for runs that must survive SSH logout.

The worker records elapsed time every five seconds and holds its own deadline and process lock. If the machine loses power, a restart charges at most five extra minutes for the last unconfirmed window. An ordinary exit records the actual elapsed time. A run started with revision `1a5e736` can resume its saved fits under the same plan and environment. Its old clock can only recover from an unclean shutdown using the timing information that revision recorded.

## The games

The 78 preselected conditions use the same 21 evaluation passages as the earlier compact study, chosen before looking at reconstruction. Each model supplies the intact input's top 128 next-token IDs plus OTHER. The answer context stays fixed. Passage lengths span the old 8–128 target bins. On short inputs we retain individual positions. On long inputs we group all passage positions into six, eight or ten contiguous groups. This makes a complete search feasible while keeping long contexts. Short-input groupings from the previous experiment are included. Three length bins also compare all four swap laws on matched editable positions and include a donor-density control. The previous long study remains the source for results with 128 separate position features.

The source code fixes the case list and random seeds across models. Tokenizers give different physical lengths and sometimes different group counts. We save the actual coordinates, both dimensions, training and audit token banks, intact output IDs, input masks, original answer correctness and grouping cost. Eight fit donors and eight independently sampled audit donors each include the intact example. The main R² uses four edited recipients and up to 24 non-endpoint masks. The intact recipient and all-on endpoint have their own scores. For one group there is no non-endpoint mask and intermediate-selector R² is undefined.

## One lattice search and three order readouts

The search uses the supplied potential, reference energy cutoff and the original stopping criterion, anchor MSE ≤ .05 × anchor variance. There is no per-fit time, input, node or order cap. All terms up to the number of groups are reachable through the reference frontier rule. If the frontier empties first, the condition is marked `frontier_exhausted`. A separate uncapped run of the supplied lattice recurrence with the energy cutoff disabled then tests whether full exploration reaches epsilon. Both records are saved; only the primary fit enters the main crossover table. Limited time returns `deadline`. Each paid intermediate support is downward closed. Incomplete searches have their own scores and completion counts. Primary crossover estimates use epsilon-converged searches.

For a fixed recipient let the final surrogate be g(m) = Σ a(S) ∏ᵢ∈S mᵢ. Here mᵢ is one if the recipient supplies group i and zero if the donor does. Report three degree-r predictions from this single fit.

| Readout | Calculation | Use |
|---|---|---|
| Canonical | Keep anchored terms with cardinality ≤ r | What do the original signed terms reconstruct? |
| Uniform projection | Convert all retained terms to centered Walsh coefficients c(T) = Σₛ⊇ₜ 2^(−\|S\|) a(S). Keep centered terms up to r. | Same squared-error projection under fair independent selectors as Boolean Sobol–ANOVA. |
| k-SII | Compute exact Shapley interactions of the fitted surrogate and aggregate them using KernelSHAP-IQ's degree-r Bernoulli convention. | Compare like-for-like attribution indices and subset-sum predictions with KernelSHAP-IQ. |

For a pure pair g(m) = m₁m₂, the canonical singleton prediction is zero everywhere. The order-one k-SII prediction is 0, ½, ½, 1 on selectors 00, 01, 10, 11. Both come from the same fitted pair. For each recipient, the total Sobol importance of group i is the sum of squared norms of all centered coefficients containing i, divided by the summed energy of all nonconstant centered coefficients. Several groups can share the same interaction. The totals answer an importance question and cannot recover signed predictions. We save first and total sensitivities for the true fit-donor game and its lattice surrogate. Total variance zero yields undefined sensitivities.

## Cost comparisons

- **One requested order.** Charge the full lattice fit plus its readout. Compare with the pinned standalone KernelSHAP-IQ estimator. Use both the complete design and a smaller prespecified design with twice the width of the widest regression stage, bounded by the cube size and a minimum of twice the number of first-order parameters. Rank failures are recorded. The score for unused orders above the lattice's highest term repeats its final prediction.
- **All requested orders.** Both sides may reuse expensive computations. For the lattice, pay for one search. For KernelSHAP-IQ, measure one sequence of weighted regressions and its successive k-SII readouts on a complete or economical shared design. Tests compare against the pinned scalar/vector implementations. Every complete-grid comparison pays the measured cost of constructing the same complete table once. Its cold table cost is charged in each hypothetical standalone request. Reporting, verification replay, optional sensitivities and disk I/O are separate from solver timing. Lattice rows also carry time including checkpoint writes. Grouping setup is saved separately and included in the total-cost columns.
- **During the search.** We record when a degree first becomes eligible, first contributes a paid coefficient and last receives a paid coefficient. Accuracy at a saved prefix uses only fully purchased terms. Discovery of one pair does not finish order two. Audit scoring is independent of search decisions.
- **Exact arithmetic and inference.** Solvers share all 129 outputs in a single model evaluation. The lattice packs uncached inputs before submitting forwards, keeps one cold physical cache per method, and retains the reference accumulation order. Exact reuse of token sequences is enabled. The preflight compares fixed-shape outputs across batch slots, duplicates and repeat forwards against the reference probability extraction. Padding rows are charged separately from genuinely distinct sequences. A failed batched preflight falls back to a checked smaller shape. Prefix KV caching is disabled.
- **Historical controls.** Exact raw source groups, banks, recipients, masks, top-128 ordering, seeds, checkpoint, dependency versions and code fingerprint are verified before importing past competitor scores. Old times are labelled historical. A fixed-shape model can differ numerically from the previous variable-batch model. New primary evaluations share new fixed-shape truths. The old studies retain the broad shapiq and official Interpreto comparisons. A prespecified six-passage SPEX panel supplies fresh comparisons.

## Reading the results

To inspect early results, run `python fair_comparision.py gemma --status` from a second terminal. After the first conditions finish, run `python fair_comparision.py gemma --report`. The command reads the saved checkpoints and prints the number of completed conditions and passages with paired scores. A plot appears once a condition has finite paired results. The training worker can continue while you generate this report. Two report writers for the same model take turns. Use the same model, profile and work directory as the running study.

Results live under `runs/fair_comparision/study/<model>/report/` in the external work directory. `fits.csv` contains paired metrics and standalone costs. `coverage.csv` lists which method-orders were eligible, identifiable and scored. `conditions.csv` records stopping reasons. `all_orders_paired.csv` compares the total cost of supplying every order. `sensitivities.csv` compares first and total group importances. `paid_checkpoints.csv` and `recovered_partial.csv` show what work was usable before termination.

Start with `fixed_order_crossover.png` for the cost of asking for a single order. Each point compares the entire converged lattice plus its k-SII readout with an independent KernelSHAP-IQ fit at that order. The two curves use an economical sample and the complete coalition grid. A time ratio below one means the lattice was faster. A positive fresh-donor R² difference means it reconstructed better. The bottom rows count the distinct passages and paired conditions behind each point. Rank failures and undefined scores can change which passages contribute at each order. Compare adjacent orders on the same condition using `observed_crossovers.csv`. The time ratios use solver and inference time. The `total_time_ratio` column in `paired.csv` also includes grouping time. Use `matched_readouts.png` to see Kernel's shared-order designs and the exact Sobol–ANOVA comparison.

`paired_by_order.csv` gives counts and passage-bootstrap intervals. `paired_relative_to_stop.csv` aligns the requested order to the highest interaction actually found. `observed_crossovers.csv` distinguishes a first observed time win from one preceded by a measured loss. The second version also requires lattice R² within .02 of the comparator, a prespecified descriptive tolerance. Report gaps, nonconvergence and missing orders. `time_to_fidelity.csv` reports the first observed cost meeting each threshold on assessable conditions; these retrospective metrics were never used to stop the search.

The runtime estimate uses historical Gemma L40S throughput, a conservative upper count of distinct rows per game, padding, CPU/setup allowance and contingency. The 72-hour limit is enforced in code. The forecast does not guarantee completion under all hardware or batching choices. `--status` also shows a sensitivity estimate from measured preflight throughput on the active machine.
