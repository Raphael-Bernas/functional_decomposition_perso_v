# SyntaxGym text fixtures

The eight source suites and their MIT license are from Hu et al., *A Systematic Assessment of Syntactic Generalization in Neural Language Models* (ACL 2020). [`syntaxgym.json`](syntaxgym.json) contains text, native critical regions, source file hashes and derived contrast variants. It contains no model responses. [Paper](https://aclanthology.org/2020.acl-main.158/) · [Pinned upstream source](https://github.com/cpllab/syntactic-generalization/tree/2f42038477a9f03ab66f308a963ed49864cd8111/test_suites/json) · [License](LICENSE-syntaxgym.txt)

| Panel | Original contexts | Additional factor |
|---|---|---|
| `npz_ambig`, `npz_obj` | 24 shared lexical items, two alternative verb controls, comma present/absent, with/without modifier. Both modifier contexts retain all native verb/commas conditions. | The original temporal connective may be replaced by another of *When*, *While* and *As*. |
| `npi` | The subject-relative and object-relative versions of 38 items. Score the word *any* across matrix/embedded negation alternatives. | Replace source *that* with *who*. Paired singular/plural templates i and i+19 share a cluster. |
| `fgd_gap`, `fgd_filled` | 21 lexical items crossed with both published embedding depths (3 and 4). Different games score the first post-gap region or the overt noun phrase, each held fixed across that game. The two published inequalities must both hold at the same item and depth. | Optional discourse opener *For example,* and replacement of the original matrix frame by *The interview established*. |

The FGD test is held apart from the prior Qwen grammar pilot. The garden-path and negation tests replicate the pilot and should be labeled accordingly. Some source FGD items change a matrix verb as well as embedding depth across suites. Only within-depth wh/that comparisons are source tests. Several NPI and FGD texts are intentionally degraded under one condition. Native source tests use the original opening and frame only. Report critical-region surprisal as the sum over its actual model tokens. The identities of the two published FGD regions differ, which is why they are scored in separate games. The source probe ID handles this difference even when the two prefixes are identical.

To regenerate offline from the upstream revision, pass its `test_suites/json` directory and the output filename to `prepare_syntaxgym.py`. The script checks the Git blob IDs of all eight upstream files and verifies that the full critical region is constant within each item’s game.
