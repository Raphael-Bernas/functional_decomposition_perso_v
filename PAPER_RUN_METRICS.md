# What the paper run measures

The unit of analysis is a held-out passage under one token intervention. Each method explains the same next-token response for that game. The intact prompt fixes 128 token IDs once. The response vector contains their probabilities and a 129th coordinate for all other tokens. Each model has its own tokenizer and top tokens. Each model receives the same raw benchmark texts and frozen experimental schedule. Comparisons across methods are paired within model, passage and intervention. Attribute uncertainty across passages, since several interventions reuse each passage.

## Two meanings of local reconstruction

Let A be the search anchors and let U be the subsets the lattice has visited. The lattice stops when the empirical squared error of its donor-averaged reconstruction on A falls below ε times the empirical variance on A. The native loss is

    native loss = Σᵢ ‖f(aᵢ) − meanⱼ Σᵤ∈U Fᵘᵢⱼ‖² / Σᵢ ‖f(aᵢ) − meanⱼ f(aⱼ)‖².

This is a property of the specified anchors. The explanation subsequently returned for the intact prompt has its own coefficients. Its score should be measured on the same target as every other method. Write v(S) for the model's response when keeping positions S. A swap averages this response over the fixed eight-donor audit bank. A direct intervention gives one response per selector. To sample edits near the intact prompt, keep each feature independently with probability .8. Then

    local R² = 1 − Eₛ ‖v(S) − v̂(S)‖² / Eₛ ‖v(S) − Eₛ v(S)‖².

The Euclidean square sums all 129 coordinates. A score of .95 means that the squared error is 5% of the local variation. Zero equals prediction by the local mean. Negative values are possible. A constant target has undefined R². On small games the expectation is an exact weighted sum. Larger games use 128 reproducible audit selectors. An additional 128 validation selectors choose candidate settings. On a complete game the validation selectors also appear in the full audit, as required by the exact expectation. The choice never reads the audit scores.

## Reference and budgeted comparisons

| Quantity | How to read it |
|---|---|
| Table A | Eight search anchors per lattice run, no finite query cap, all coefficients of the complete finite game available to exact competitors. KernelSHAP-IQ and SVARM-IQ estimate the same k-SII reference. Faithful uses exact FSII. Signed Sobol–ANOVA uses the exact product basis. ProxySHAP with all coalition labels is still a fitted XGBoost surrogate. A common per-fit elapsed-time safety limit and the run-wide clock apply. |
| Table B | KernelSHAP-IQ, SVARM-IQ, Faithful regression, signed sampled Sobol–ANOVA, XGBoost ProxySHAP and the lattice at common physical-query caps. Every method gets the same donor prefix at a given comparison. The paper run also schedules the matched 2/4/8-bank experiment on held-out games. With fewer donors the audited target still uses the full bank. |
| Native ε | The published .05 stop is shown on its own. Also report validation selection among reached .10/.05/.01 stops, plus the last paid predictor when the budget prevented a natural stop. All prefix costs include the inputs required to construct the prompt-specific coefficients at that point. |
| Physical Q | Distinct real model inputs needed by one fit starting with an empty private response cache. Duplicate inputs are charged once within the fit. One model forward can process a batch, and one input supplies all output coordinates. Tables also retain logical requests, processed rows, batches, padding and model tokens. |
| Runtime | Cold sentinels time actual inference and fitting from an empty response cache. Most of the sweep reuses numerical responses with a separate cold-equivalent Q counter for each fit. Replay elapsed seconds measure a different workload. Per-order standalone times and the first time the adaptive search visits an order are saved. A visit to a higher order can precede later visits at a lower order. |
| Matched target | For each preset R² threshold choose the lowest-Q validation-qualified fit, then read its audit score. The reported Q is the cost of that fit alone. Validation queries are reported separately. Trying all hyperparameters prospectively can cost more. |
| Matched achieved fidelity | At a given lattice stop, choose the lowest tested competitor order attaining the lattice's validation score with at most 5× the lattice Q. Open the audit only after selection. Repeat for standalone seconds where cold times exist. A series ending before the landmark is incomplete evidence. A failed or untested fit cannot establish that its order was mathematically insufficient. |
| Interaction dictionary | Count each nonempty token subset once across all 129 outputs. Report returned, nonzero and validation-selected displayed terms. Compare the cost of compressing every method in its native basis and, on complete games, in the same Bernoulli-product basis. Fewer terms at equal fidelity imply a shorter representation. Human interpretability requires separate evidence. |
| Sobol sensitivity | Interpreto's official estimator returns first and total sensitivities on the matched intervention game. A total includes all orders involving the feature. These unsigned scores give rankings. The signed Sobol–ANOVA predictor supplies the reconstruction curve by order. |

Additional saved metrics include global and fresh-donor reconstruction where defined, errors on one- and two-token edits, total variation, winner agreement, probability error, original and modified answer correctness, and annotated evidence ranking where eligible. The raw XGBoost prediction and its extracted Shapley predictor are recorded separately.

## Check the scores before making a claim

Start with `report/RESULTS.md`, `report/condition_coverage.csv` and `report/paper_diagnostics.json`. Check the number of eligible passages and successful fits alongside any median. Core-phase completion by itself does not imply completion of the full sweep.

- `paper_tuned_targets.csv` gives the chosen tolerance or order, queries, returned terms and independent choice/audit roles for each threshold.
- `paper_tuned_pairs.csv` pairs those settings by game, counts actual query and term wins and ties, and bootstraps the difference in target reach over passages. The main panel excludes uniform and Zipf controls. Pairwise denominators and scheduled coverage both matter if the run hits its time limit.
- `paper_orders_to_match.csv` gives the lowest observed competitor order reaching the *achieved* validation score within the 5× limit and whether its audit score also reaches the lattice's. Distinguish matching a weak or negative target from matching high fidelity.
- `paper_exact_coefficient_checks.csv` compares the paid lattice coefficients with an independent full-game Möbius transform for each complete eight-anchor fit. Agreement checks the returned coefficients, not the adequacy of the selected support.
- `paper_direct_anchor_scores.csv` compares all frozen predictors on identical binary anchor selectors in complete deletion and attention games. This common endpoint differs from the internal per-anchor lattice stop.
- `paper_tuned_frontiers.csv` reports audited fidelity under common query and returned-term caps. `paper_tuned_displayed_terms.csv` selects the smallest validation-qualified compressed dictionary across all tested settings, including the lattice tolerance options.
- `paper_scheduled_coverage.csv` compares every job in the frozen paper plan with the saved ledger and shows which cells were unfinished or censored.
- `minimum_displayed_terms.csv`, `paired_minimum_displayed_terms.csv` and each condition's `degree_floor.json` distinguish small support from fidelity and measure the irreducible error at each degree. The latter is defined only for complete finite games.
- The attention arm uses fixed positions and the model's native attention mask. The pilot deletion arm physically removed tokens and shifted later positions. On hybrid models, report the semantics and tests documented in PAPER_RUN.md.

## Qwen-0.8B pilot baseline

The Mac pilot finished all 84 games and 24,014 jobs in 5 h 58 min. Its evaluation comprised 12 passages, 62 games across all panels, and 45 complete games. At .95 local R² the published lattice stop reached 19/45 and 14/62 in reference and budgeted tables respectively. Validation-based tolerance selection improved this to 39/45 and 24/62. Exact k-SII reached 45/45, while the sampled KernelSHAP-IQ implementation reached 56/62. On the 39 tuned joint exact successes, the lattice used equal Q in 12 cases and more Q in 27. The corresponding budgeted comparison had 23 joint successes, with 11 ties and 12 higher lattice costs.

At the default stop every deletion audit on the seven complete held-out deletion games had negative local R². At ε=.01 their median became 1.000. Across all complete games the median Q rose from 166 to 212, and median returned interactions rose from 15 to 28. Independent exact comparisons reproduced every checked coefficient on the retained support. The exact product-basis degree needed to achieve .95 was one on 16 games, two on 26 and three on three. These short-prompt results support claims about the distinction between the search stopping criterion and prediction on nearby edits. They do not establish a general advantage in query efficiency or a necessity for orders four through ten.

The optional reference energy cutoff had identical query counts, returned term counts and local R² to the primary search in all 19 paired complete pilot controls where both variants ran. This control is separate from changing the search tolerance.
