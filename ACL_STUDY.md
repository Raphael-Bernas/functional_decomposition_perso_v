# Qwen token study for the ACL experiments

This Qwen3.5-0.8B study asks two questions. Can the lattice discover a set of interacting word groups on a few examples of an English construction, then reuse it cheaply on new words? Does the ordinary per-example lattice gain an advantage on functions with substantial high-order interactions? Each question has its own test. Results are reported on all eligible cases before looking at subsets.

## Launch on DEEL

In a terminal already connected to the allocated Linux GPU host, run the following. Change `0` to the physical GPU index assigned to you.

```bash
cd ~/VSC/functional_decomposition_perso_v
git pull --ff-only &&
tmux new-session -d -s acl-qwen 'cd "$HOME/VSC/functional_decomposition_perso_v" && CUDA_VISIBLE_DEVICES=0 bash launch_acl_qwen.sh'
```

The detached session can continue after closing SSH. The script uses the checkout's existing Python 3.11+ virtual environment, installs the study requirements, and loads the pinned Qwen checkpoint. It reuses the sibling results directory and the existing Qwen and ARC downloads when available. Run these commands on the same host to see progress or reattach.

```bash
cd ~/VSC/functional_decomposition_perso_v
.venv/bin/python acl_study.py qwen --status
tail -n 40 ../token_decomposition_study_results/runs/acl-token-usecase-v1/qwen/study/worker.log
tmux attach -t acl-qwen
```

Detach with Ctrl-B, then D. The supervisor gives the study **12 cumulative active hours**, including launch preparation and up to three minutes reserved for the report. An interrupted launch can be resumed with the same command after the previous session exits. Completed checkpoints are reused. The plan checks code, device, model, cases, packages and seeds when resuming. `--status` distinguishes a finished schedule (`complete`), a normal clock-limited finish (`budget_reached`) and an error. For an installation failure before the worker starts, see `../token_decomposition_study_results/runs/acl-token-usecase-v1/qwen/launcher.log`.

## Cases and targets

A **case** defines a family of edited texts, the varying slots and a scalar Qwen score. An individual slot can hold a word, a phrase or a linguistic choice. Editing three slots together is order three even when those slots contain more than three tokenizer tokens. All combinations are small enough to measure the true model response exhaustively. Case counts are frozen before seeing the model outputs.

| Panel | Scheduled cases | Possible texts per case | Qwen score |
|---|---:|---:|---|
| English grammar | 160 = 5 constructions × 32 lexical blocks | 729 = 3⁶ | Probability of *are* among *is/are*, or *herself* among *himself/herself* |
| Planted ballot rules | 224 = 7 rules × the same 32 blocks | 64 = 2⁶ | Probability of *Yes* among *No/Yes* |
| Published linguistic tests | 128 | 16 = 2⁴ | Surprisal of the entire critical region, summed over its tokens in nats |
| ARC science questions | 384 = 192 original questions × 2 edit laws | 64 = 2⁶ | Probability of the intact gold answer among the four answer labels |

The 896 cases yield 157,600 raw text conditions, with repeated seeds and methods evaluated on the same cases. The split is 48 calibration cases, 762 test cases and 86 labeled replications. Repetitions and related conditions share an inference unit.

- **Grammar.** Attraction, coordination, embedded clauses, reflexive binding and nested dependencies vary the controller of agreement or binding. Grammar uses 4 calibration and 28 unseen occupation triplets per construction. The correct continuation is labeled for every edit.
- **Planted rules.** Six roles cast binary votes. The instruction specifies a single decisive voter, conjunction of 3 or 5 voters, parity of 3, 5 or 6 voters, or conditional routing up to order 3. The active role positions vary by lexical block. Under independent fair votes, parity of five has one pure fifth-order term in the intended rule. Qwen may implement a different response. We score both Qwen and the exact binary rule, recording balanced accuracy so rare positive outcomes on conjunctions cannot inflate competence.
- **Published tests.** The garden-path games comprise two controls on 24 common items. The negation games comprise 38 cases in 19 matched lexical clusters. These 86 cases replicate previously explored materials. The held-apart filler–gap test uses 21 items and two critical regions per item. Native predictions require **both** region inequalities at the same item and embedding depth. Extra edits expand the intervention game, while the published inequalities use source contexts. [Materials, source, license and exact manipulations](assets/acl_study/README.md)
- **ARC.** Sample 96 ARC-Easy and 96 ARC-Challenge questions independently of Qwen predictions. Keep choices and formatting fixed. Split each question into six contiguous word spans and replace selected spans by `[...]` or by corresponding spans from a second question. Gold correctness is known on the intact question. An edited question may change meaning, so its score measures retention of the original answer. On the first 16 questions per ARC split and both edit laws, three vector predictors also explain the intact top 128 token IDs plus `OTHER` on all 64 inputs. Their paid-input counts and quality appear in the report. Vector times are stored-response timings.

## How each comparison works

For a recipient text $x$, a slot selector $m$ and a donor bank $B$, the fitted target is

$$
v_B(m,x)=|B|^{-1}\sum_{z\in B} f(x_m,z_{-m}).
$$

Selected slots keep their values in $x$. The remainder come from **one joint donor** $z$. Each bank uses disjoint training donors, recipients and fresh donors. For six ternary slots the counts are 9, 12 and 708, respectively. For six binary slots they are 8, 12 and 44. Reported fresh-donor $R^2$ compares the prediction to $v_{B_\mathrm{fresh}}$ across all selectors, centering the target separately for each recipient. MAE reports the error in probability units or nats. A fresh donor row can generate hybrid texts encountered during fitting. The complementary binary experiment additionally reports reconstruction on raw texts and MAE on texts unqueried by either of two compared methods, with the size of that common set.

**Transfer to new words.** For each grammar construction the lattice searches four source lexical blocks. Its union of discovered subsets is frozen. On a new block, each method buys its own stencil around a new reference text and refits the numerical effects. It transfers which slots interact. Competitors include source-trained sparse supports, all pairs, all pairs and triples, and an explicitly labeled linguistic-prior control. Assess reconstruction on common unqueried texts at least four edits from the reference. For $n$ new blocks, compare total inputs $C_{\mathrm{source}}+nC_{\mathrm{target}}$ alongside fidelity and the common-test count. A saving per new block can take many blocks to repay its source cost. All held-out cases have stored-response input accounting when the core finishes. Two additional measurements run on the loaded Qwen model. First, each source discovery strategy runs once per grammar construction and records agreement with its frozen support. Then the runner measures the wall time to apply these supports to matched new lexical blocks with new model calls. The core schedules 7 of the 28 held-out blocks per construction (35 case–seed banks total) on the first seed. Optional timing waves extend coverage across all held-out blocks. Report the marginal time per new block and the total for the observed matched workload, including its source setup once. Source times have one measurement per family and method.

**If the linguistic contrast is known in advance.** A direct test can calculate both original NP/Z or NPI context decisions from eight of the sixteen text scores in one game. For a filler–gap item it needs four text scores per critical region to cover both depths, eight across the two regions. These are counts of text–region scores. A multi-token region requires several next-token scores. The broader question for a blind audit is whether a method also recovers the response on other edits and finds the relevant groups without being given the contrast.

**Discovering high-order structure.** The default lattice expands subsets by the anchored potential until the training residual satisfies $\mathrm{MSE}\le .05\,\mathrm{Var}$ or the eligible frontier is exhausted. It has no preset maximum order on these finite games. Record its stopping reason. The numerical guarantee applies to that training residual. Tightening epsilon to .01 and disabling the reference cutoff are separate stored-response ablations.

| Comparison | Purpose |
|---|---|
| KernelSHAP-IQ, orders 1–5 when feasible | A separate fit per order. A complementary analysis chooses one order on calibration cases per family and measures it on held-out blocks. Order 6 is an additional replay control for six-slot cases. |
| Fixed- and matched-budget ridge regression | Select degree up to 5 and shrinkage on a portion of the paid raw texts. The matched arm buys exactly the focal lattice's distinct-input count. |
| `sparse_all_orders` | Orthogonal matching pursuit can select a contrast of any feasible degree, including a pure high-order term directly. It validates sparsity using purchased texts and buys the same fixed budget as fixed ridge. |
| Pair screen and full empirical game | A cheap screened-pair predictor and an exact training-donor reference. The empirical reference can itself differ from the fresh-donor game. |

Three views address the proposed high-order hypothesis. **Independent order** uses exact product-law ANOVA of the measured raw Qwen scores. The high stratum has at least 10% of nonconstant variance at orders three and above, the middle has 2% to below 10%, and the low stratum has below 2%. **Lattice-selected order** keeps cases whose first fit reached at least order three, then evaluates the other two analysis seeds on those same cases. This answers the suggested retrospective filtering question and does not establish that a practitioner can identify such inputs for free. **Planted order** is fixed by the vote rule before running Qwen. Compare the exact-rule result, the actual model's order and its ability to solve the task. Cases with undefined $R^2$ have their own coverage and retain their absolute errors.

## Timing, uncertainty and outputs

The core audit measures each true raw score, then replays independent per-method calls against the stored answers. The audit table supplies exact evaluation labels and controls for numerical drift. Each **live** fit starts with an empty private response cache on an already loaded model. It pays for its requested edits, the search or regression and computing predictions. Logs contain wall seconds, model forward batches, physical rows, processed tokens and unique inputs. Repeated raw texts within one fit are charged once. Do not use a stored-response solver time to claim an end-to-end speedup.

The core interleaves early live fits on the first two held-out cases per family. Three seeds are planned for scalar replay. Up to five fixed timing waves rotate through the families, with an on-device forecast based on early timings and the remaining clock. The report lists the full eligible denominator and actual coverage. A clock-limited ending can have fewer cases or seeds. Timing and quality share a headline comparison only when both methods returned usable values on the same case, seed and readout. A 12-hour budget bounds elapsed work and does not predict that every wave will finish.

Find the results under `../token_decomposition_study_results/runs/acl-token-usecase-v1/qwen/study/`. Read `report/README.md` and `report/counts.json` first.

| Question for the paper | Report file |
|---|---|
| Coverage and incompletes | `completion.csv`, `live_coverage.csv`, `case_coverage.csv` |
| Which method reconstructs better at a given order or competence level? | `paired_comparisons.csv`, `calibrated_kernel.csv`, `order_recovery.csv` |
| Which is faster on matched cases? | `paired_cost_fidelity.csv`, `live_fits.csv`. The table distinguishes strict wins on both metrics from faster fits within .02 $R^2$ of the comparator. |
| Does shared support repay setup costs? | `live_reuse_paired.csv` compares target time and common-test fidelity. `live_reuse_workload.csv` adds source discovery once per family to the sum of timings on common target cases. Raw timing receipts are in `live_reuse_fits.csv` and `live_reuse_source.csv`. `reuse_by_family.csv` and `reuse_fits.csv` give the stored-response comparisons. |
| Are the model's linguistic conclusions preserved? | `published_decisions.csv`, `fgd_joint_summary.csv`. Compare agreement with Qwen, Qwen's own pass rate and error in the signed margin. |
| Does high-order recovery reflect the model or the prescribed rule? | `variance_by_order.csv`, `ideal_rule.csv`, `order_recovery.csv` |
| Does the answer extend to a distribution over tokens? | `vector_fits.csv`, including fresh-donor $R^2$, total variation and winner agreement |

Paired differences match cases and seeds. Results average repeats within each item and give equal weight to independent lexical blocks, source-item clusters or ARC questions. The 95% intervals resample clusters 2,000 times. Report the cluster count, distance to the competitor and paired coverage alongside the sign of a difference. A useful ACL result can be specific to a construction, distribution or reuse workload. A favorable selected subset alone gives limited evidence about ordinary prompts.
