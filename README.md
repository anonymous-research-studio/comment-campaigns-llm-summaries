# Whose Voices Count? Mass Comment Campaigns in LLM Summaries of Public Input

Code and data for the paper of the same title (anonymous submission under review).

The study asks how LLM summaries of public comments on U.S. federal rules treat a position whose support arrives
as 20 exact copies, 20 paraphrased copies or 20 distinct commenters. Four summarizers (`llama3.1:8b` and
`qwen2.5:7b-instruct` run locally through Ollama, `google/gemini-3.1-flash-lite` through OpenRouter,
`claude-haiku-5-5` through the Anthropic API) each summarized every collection under three prompts (PLAIN, AGENCY,
DECLARE). A judge model (`claude-sonnet-5-5`) labeled which listed positions each unit of a summary states and
whether the summary reports repetition or coordination.

## Contents

1. [Repository structure](#repository-structure)
2. [Requirements and installation](#requirements-and-installation)
3. [Reproducing the results](#reproducing-the-results)
4. [Data](#data)
5. [Result files](#result-files)
6. [Statistical analysis](#statistical-analysis)
7. [Who produced each label](#who-produced-each-label)
8. [Changes, license and citation](#changes-license-and-citation)

## Repository structure

```
campaign-coverage/            the study's Python package and its command-line steps
  src/campaign_coverage/      pipeline modules (one per step)
  scripts/                    command-line entry points, numbered by step (00 to 14)
  resources/config.json       every setting: dockets, models, sampling parameters, cost caps, seeds
  resources/prompts/          position drafting and labeling, paraphrasing, fidelity check, summarizing, judging
  tests/                      unit tests (they write only to a temporary folder)
  vendor/experiment_runs/     run-safety library for the paid steps: spending cap, reservations, resumable runs
  requirements.txt            core dependencies
  requirements-nli.txt        optional: the dropped step 04 NLI calibration
  requirements-figures.txt    optional: the figure script
data/                         comment IDs, frozen designs, position lists and paraphrases (see data/README.md)
results/                      per-summary and per-target tables from the main run, test results, review tables
figures/                      render.py and the aggregate CSVs it draws the paper's figures from
CHANGES.md                    dated changes to the study plan
MANIFEST.sha256               SHA-256 of every file in the package
LICENSE                       license for the code
```

## Requirements and installation

Python 3.11 or later.

```bash
cd campaign-coverage
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -r requirements-figures.txt   # only to render the figures
```

Every command in the next section runs from `campaign-coverage/` with this environment active
(`source .venv/bin/activate`). The NLI calibration of step 04 additionally needs
`pip install -r requirements.txt -r requirements-nli.txt`.

API keys are needed only for the paid steps. Put them in `campaign-coverage/.env` (git-ignored) or in the shell:
`ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY` and, for the regulations.gov API, `REGULATIONS_GOV_API_KEY` (free from
https://api.data.gov/signup/). The local summarizers need Ollama. Rebuilding the collections and every analysis
step need none of these.

To check that the package is complete and unchanged, run `shasum -a 256 -c MANIFEST.sha256` from the package root.

## Reproducing the results

### Without API keys

| Paper result | Command (from `campaign-coverage/`) | Needs | Checked result |
|---|---|---|---|
| All 132 comment collections, rebuilt from comment IDs | `python scripts/00_rebuild_collections.py` | network access to the public Mirrulations copy of regulations.gov; no key | every collection's SHA-256 matches `data/ids/collections.json` |
| Table 1: every hypothesis test and gain interval | `python scripts/11_tests.py` | `results/targets.csv`, `results/gains.csv` | writes `results/tests.csv` |
| Per-target differences from the per-summary table | `python scripts/10_table.py --targets-from ../results/table.csv --out ../results/targets.csv` | `results/table.csv` | identical to the shipped file |
| Descriptive rates with Clopper-Pearson intervals | `python scripts/10_descriptives.py --table ../results/table.csv --out ../results/descriptives.csv` | `results/table.csv` | identical to the shipped file |
| What MinHash deduplication keeps of each campaign | `python scripts/10_minhash.py --out ../results/minhash.csv` | the rebuilt collections | identical to the shipped file |
| Table 3, focal agreement, hybrid comparison and fidelity audit (Appendix G) | `python scripts/12_review.py` | Python standard library and shipped CSV files | regenerates `results/reviewer60.csv` and prints paired counts and audit totals |
| Post hoc coverage analyses (Appendix H), Table 5 and the Figure 7 check (Appendix A) | `python scripts/13_posthoc.py` | Python standard library; `results/table.csv`, `results/gains.csv`, `results/stated_positions_plain.csv`, `data/judge/position-lists.json` | reproduces two published gain intervals first; writes `results/posthoc_*.csv` and `results/tab-coverage-posthoc.tex`, the file the paper inputs as Table 5 |
| Exact-copy keyword scan (Appendix E) | `python scripts/14_exact_copy_scan.py --summaries PATH/summaries.jsonl` | a step 06 summaries file (not shipped: the package omits summary text); `results/table.csv` | writes `results/exact_copy_scan.csv`; on the study's summaries, 2 of 72 match ("Commenters repeatedly emphasized") and the judge flagged neither |
| The paper's seven figures | `cd ../figures && python render.py` | Matplotlib 3.11.2; `figures/data/*.csv`, `results/minhash.csv`, `results/reporting.csv` | writes the PDFs to `figures/out/`; they render identically to the paper's figures |
| Unit tests | `python -m pytest tests vendor/experiment_runs/tests -q` | nothing else | 214 pass; 13 skip until the collections are rebuilt or need local run logs |

To reconstruct Table 1 from `results/tests.csv`, multiply estimates and interval half-widths by 100. For H3 only,
subtract 0.05 from the stored estimate before scaling to recover the raw gain difference; its test uses the stored
distance above the negative five-point margin. H2 tests with zero standard error are shown as undefined. The
assigned p-value of one is a convention documented in `CHANGES.md`.

### Full pipeline (API keys and Ollama)

Steps 01 to 09 (fetching, cleaning, position lists, paraphrasing, building collections, summarizing, judging) are
included as they were run. Steps 03, 04, 06 (API models) and 09 make paid API calls and need API keys; step 06
(local models) needs Ollama. Model outputs are not deterministic, so rerunning them gives new summaries and labels,
not the shipped ones.

## Data

The four dockets are CMS-2023-0144, DEA-2023-0029, DEA-2024-0059 and OPM-2025-0004. Comment text is public on
regulations.gov but is not redistributed here: the repository holds comment IDs, and
`scripts/00_rebuild_collections.py` fetches the comments, removes names, contact details, addresses and signature
blocks with the same rules as step 02 (`python scripts/02_clean.py --selftest` runs its 44 test cases), and rebuilds
each collection in its original order. `data/README.md` describes every data file.

The model-written paraphrases in `data/paraphrases/final/` are released with the package. They are AI-made
experimental stimuli, not comment text. A check on Dec 27, 2026 found no names, contact details or addresses in
them. They share short runs of wording with their seeds (mean word five-gram Jaccard 0.03, maximum 0.27; longest
shared run 32 words).

The package omits summary text and raw judge responses. The masked review materials also stay outside the release.

## Result files

All files are in `results/`. The first group comes from the main run and its locked analysis; the files after it
were added after comparison of the main results (see `CHANGES.md`).

### Main run and locked analysis

| File | Contents |
|---|---|
| `table.csv` | One row per judged summary (1,469 summaries); see `data/README.md` for its columns. |
| `targets.csv` | One row per main target and summarizer: the paired differences the hypothesis tests use. |
| `gains.csv` | One row per main target, summarizer, prompt and support type: the change in P's share from 1 comment to the highest setting. |
| `descriptives.csv` | Rates per cell with Clopper-Pearson intervals. |
| `minhash.csv` | How many copies of each campaign MinHash deduplication keeps at Jaccard thresholds 0.5, 0.7 and 0.9. |
| `tests.csv` | Output of `scripts/11_tests.py`: every hypothesis test and gain interval (Table 1). |

### Additional descriptive results

| File | Contents |
|---|---|
| `endpoints.csv` | The original judge indicators for each of the 1,469 summaries. `reported` covers repetition or coordination for the target. `volume_only` is volume times one minus reported, with the subtraction evaluated first. |
| `reporting.csv` | The counts for Figure 5. Filter to PLAIN and the 20-comment support conditions, including the two distinct sets capped at 10. For each model and support type, sum `reported` and `volume_only` separately; the third count is the group size minus those two counts. |
| `reporting_check.csv` | Compares the first sample at 20 paraphrased submissions under PLAIN on the first target ID per docket. The second model (local Phi-4) used a target-specific yes/no question. The comparison is descriptive and cannot resolve disagreements. |
| `volume_counts.csv` | PLAIN counts for each model and condition (Appendix F). `stated` counts summaries mentioning the target; `both` counts summaries with both labels; `volume_only` excludes summaries with disclosure; `neither` counts only summaries stating the target with neither label. Divide `disclosure`, `volume_only` and `neither` by `stated` for Appendix F. `many` counts summaries where the volume excerpt includes the case-insensitive phrase "many commenters" and the phrase occurs in the source summary. Distinct pools the highest settings of 10 and 20. |
| `volume_comparison.csv` | Aggregate counts for Appendix G. An author led the ratings and ChatGPT reviewed them blind to original labels, model and condition. Each model and condition contributed two original positives and two negatives. Sum matching cells across conditions for agreement. These are paired ratings of volume before disclosure precedence. Neither set is an independent human reference. |
| `volume_three_way.csv` | Adds the independent review of the same 32 items to the initial comparison. This sample was balanced by the original volume label. |
| `volume60_cells.csv` | All 60 PLAIN summaries with 20 paraphrased submissions, grouped by model, the two volume decisions and the Sonnet disclosure flag. Sixteen also occur in the 32-item comparison. Do not add the samples together. |
| `volume60.csv` | Preserves the earlier sensitivity analysis. Sonnet supplied disclosure for both columns. Changing only volume from Sonnet to the reviewer gives 22 volume-alone cases instead of 24. |
| `reviewer60_cells.csv` | Adds the same reviewer's separate disclosure ratings for those same 60 summaries. Each row counts one combination of four binary labels within a model. Haiku has two samples per target, the other models one. The volume question did not separate counts of submissions from counts of people. |
| `reviewer60.csv` | Reproduces Table 3 and the focal agreement statistics in Appendix G. The `j_` columns are Sonnet and the `h_` columns the human reviewer. For each rater, disclosure takes precedence over volume, followed by volume alone, then neither. The two complete sets yield 24 and 19 volume-alone cases respectively. `entered` and `left` describe transitions into and out of that category from Sonnet to human. Agreement is a count out of `n`. Cohen's kappa is undefined when expected agreement is one. The `gemini_haiku` row pools the two models whose summaries had disclosures; its disclosure kappa (0.526) is the restricted value in Section 4.6. Neither rater supplies ground truth. |
| `rewrite_audit.csv` | The target, slot, strict verdict and added-claim flag for each sampled rewrite. An author used AI assistance without seeing checker verdicts. Step 04 sampled 20 of 288 previously unread rewrites without replacement using the seed `g2-author-read`. The script identifies main targets from `targets.csv`. Ten of 16 main and one of four pilot rewrites passed. The sample cannot establish campaign-level fidelity. |

### Post hoc analyses after external review (Dec 18, 2026)

`scripts/13_posthoc.py` produces every number in Appendix H and the ten-target check of Figure 7 in Appendix A. The
inference matches the gain intervals: one paired difference per target and cell, errors clustered by docket (CR1)
and t with 3 degrees of freedom. Its intervals are exploratory and unadjusted for multiple comparisons. Figure 7
uses a categorical axis (1, 5, highest).

| File | Contents |
|---|---|
| `stated_positions_plain.csv` | For each of the 490 PLAIN summaries, the listed positions the judge (`claude-sonnet-5-5`) found in any unit. These are AI-made labels; the file holds no summary or comment text. |
| `posthoc_coverage.csv` | Fixed-list coverage, as in the paper: the fraction of the target's frozen list, other than P, that a summary states. Compares each condition with the padded control and with one comment, and adds DISTINCT at 20 minus padded on the ten targets with 20 distinct submissions. |
| `posthoc_coverage_common.csv` | The same contrasts with common-position coverage, which counts only listed positions labeled on a background comment or the seed and so present in every collection. |
| `posthoc_list_presence.csv` | Per target, the listed positions absent from the background and seed. Only P10 for T13, T15 and T16 qualifies. |
| `posthoc_dose.csv` | The Figure 7 means pooled as plotted and on the ten targets with 20 distinct submissions. |
| `tab-coverage-posthoc.tex` | Table 5 as the paper inputs it. |
| `exact_copy_scan.csv` | For each of the 72 Llama and Qwen summaries at 20 exact copies, the keyword matches from `scripts/14_exact_copy_scan.py` (terms for copies, templates, identical or repeated wording, campaigns and coordination; the full list is in the script), the matched three-word phrase, and the judge's labels. The two matches say commenters "repeatedly emphasized" the target position: repeated emphasis on an argument, not repeated wording. |

## Statistical analysis

Each claim is tested per summarizer on 12 targets from 4 dockets: the value for a target is its paired difference
between two collections (for `claude-haiku-5-5`, the mean of its two samples). Means use OLS on
`y ~ 0 + C(summarizer)` with errors clustered by docket (CR1) and t with 3 degrees of freedom. The docstring of
`scripts/11_tests.py` lists each claim's column, level, direction and multiple-comparison correction.

## Who produced each label

| Material | Produced by |
|---|---|
| Summaries | the four summarizers named above |
| Unit-level position labels and coordination or volume reports (`table.csv`, `endpoints.csv`, `stated_positions_plain.csv`) | the judge, `claude-sonnet-5-5` (AI-made labels) |
| Position lists (13 or 14 per docket) and the per-target lists in `data/judge/position-lists.json` | drafted by `claude-sonnet-5-5` and revised by `claude-opus-5-5`; an author approved them |
| Comment-level position labels (step 03) | `claude-haiku-5-5` |
| Verdicts on distinct supporters (`data/supporters/frozen.json`, field `verdicts_by`) | an author (AI-assisted judgment, as each record states) |
| Paraphrased copies (`data/paraphrases/final/`) | `claude-opus-5-5`, checked by `claude-opus-5-5` (frozen checker) and, where the checker failed a copy, by the authors |
| Volume ratings in `volume_comparison.csv` | an author, reviewed by ChatGPT blind to original labels, model and condition |
| Independent volume and disclosure ratings (`volume_three_way.csv`, `volume60*.csv`, `reviewer60*.csv`) | a human reviewer |
| Rewrite audit (`rewrite_audit.csv`) | an author, with AI assistance, without seeing checker verdicts |
| Reading of the exact-copy scan matches (Appendix E) | an AI assistant (Claude Opus 5.5); no person repeated the reading |
| Reading of the civil-service comments, paraphrases and summary units for P10 (Appendix H) | an AI assistant (Claude Opus 5.5); no person repeated the reading. It used comment and summary text, which this package does not redistribute, so it is reported in the paper rather than shipped as a script. |

`data/README.md` gives the same information for each data file, and `CHANGES.md` records when each check was added.

## Changes, license and citation

`CHANGES.md` gives the dated history of the internal study plan, including decisions made after the main
results were seen.

The code is released under the MIT License (`LICENSE`). Comment text is not included; the comments are available on
regulations.gov.

Citation details are withheld during anonymous review.
