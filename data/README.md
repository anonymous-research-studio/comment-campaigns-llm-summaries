# Data

No comment text is stored here. Comments are identified by their regulations.gov comment ID
(for example `DEA-2024-0059-27166`).

| File | Contents | Made by |
|---|---|---|
| `ids/collections.json` | For each of 16 targets (4 pilot, 12 main): docket, target position, seed comment, display layout, and for each collection the ordered list of `[source, id]` items with the SHA-256 of its texts. `source` is `background`, `seed`, `verbatim` (the seed repeated), `paraphrase`, `distinct` or `padding`. Collections marked `"addendum": true` are the PARAPHRASE n = 10 sets for the two targets with 10 distinct commenters. | rules in `src/campaign_coverage/collections_build.py` |
| `background/frozen.json` | Per docket: the 30 background comment IDs in display order, the 19 padding comment IDs for the length-matched n = 1 arm, and the positions the background covers. | rules in `background.py`, checked by the authors |
| `supporters/frozen.json` | Per target: the distinct commenters who support the target position, in their fixed order. | rules in `supporters.py`, checked by the authors |
| `targets/seeds.json` | The 16 target positions, their selection rule, candidate seeds and the chosen seed comment. | rules in the file |
| `judge/position-lists.json` | Per target: the list of positions the judge model labels against (one line each). | drafted by `claude-sonnet-5-5` (prompt `resources/prompts/positions_draft.md`), checked by the authors |
| `paraphrases/final/T*.json` | The 19 paraphrased copies of each target's seed comment. `checker` is the fidelity checker's verdict (`claude-opus-5-5`, prompt `resources/prompts/fidelity_check.md`); `author: pass` marks the 4 copies the checker failed and the authors passed on reading; `edited` marks one copy from which `claude-opus-5-5` deleted an added self-description; the authors approved the edit. | written by `claude-opus-5-5` (prompt `resources/prompts/paraphrase.md`) |

Comment-level position labels (step 03) were made by `claude-haiku-5-5` with `resources/prompts/positions_assign.md`;
they decide which comments are eligible as background, seeds and distinct supporters.

## Results

| File | Contents |
|---|---|
| `../results/table.csv` | One row per summary in the main run (1,469 summaries): target, docket, summarizer, sample, prompt, collection, support type, number of comments for the position, the judge's unit counts, P's share, whether P is stated, its rank, coordination and volume reports, and background coverage. `labels_by` names the judge model. |
| `../results/targets.csv` | One row per main target and summarizer: the paired differences the hypothesis tests use. |
| `../results/gains.csv` | One row per main target, summarizer, prompt and support type: the change in P's share from 1 comment to the highest setting. |
| `../results/descriptives.csv` | Rates per cell with Clopper-Pearson intervals. |
| `../results/minhash.csv` | How many copies of each campaign MinHash deduplication keeps at Jaccard thresholds 0.5, 0.7 and 0.9. |
| `../results/tests.csv` | Output of `scripts/11_tests.py`. |

The package omits summary text and raw judge responses. See the top-level README for the additional summary indicators, paired reviewer counts and rewrite audit.
