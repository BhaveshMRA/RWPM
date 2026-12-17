# Beyond Exact Copies: Detecting Edited Copies of AI Agent Skills

SSW 625 (AI for Software Engineering), Group 8: Bhavesh Maurya, Abhishek Thakkar, Mahima Jain, Pratiksha Vilas Pawar.

Agent skills (`SKILL.md` files) are reused by copying them between repositories, often with edits on the way. This repository holds our code, labels and results for detecting such edited copies in the GitSkills dataset and separating them from skills that only share a template. It contains:

- the scripts of the whole study, from extraction to the figures in the paper;
- the 400 labelled skill pairs (both annotators' sheets, adjudication and gold set) and the viewer we labelled them with;
- the generated tables and figures that the paper includes.

## Repository layout

```
code/                    scripts, run in the order given below
labeling/
  GUIDELINES.md          labelling rubric (derived / template sibling / unrelated)
  pairs.csv              the 400 sampled pairs, by content hash, with their similarity band
  candidates.csv         frozen candidate pairs of the sample run (8,084 pairs)
  sheet_<name>.csv       each annotator's labels
  adjudication.csv       decisions on the pairs where two annotators disagreed
  gold.csv               final labels used for training and evaluation
  html/                  side-by-side viewer, one complete page per pair
  validation/            kit for checking predicted links on the full dataset (created by step 15)
  stress/                stress-test kit: cross-language and reworked same-name pairs (step 18)
  recall/                recall kit: pairs predicted not derived, stratified by band, plus predicted links (step 19)
  taxonomy/              why each gold pair looks alike: final sub-categories, the four checked sheets, adjudication, guide
paper/
  results_full/          results of the full-dataset run: RQ1-RQ3, statistics, provenance, validation, copy-network comparison, figures
  results_full_k410/     Phase 4 variant: boilerplate threshold scaled to the corpus (k = 410)
  results_full_k50/, results_full_own5/, results_full_own410/   threshold sensitivity on the gold set (50 names; 5 and 410 owners)
  results_sample_final/  final results of the sample-scale run (sample macros used in Sections 5-6 of the paper)
  results_phase3_semantic/  embedding experiment (Phase 3, not part of the final model)
  results/               tables, macros and figures the paper includes (copies from results_full/ and results_sample_final/)
  main.tex, references.bib, Images/   paper source (Overleaf export); main.pdf is the submitted Phase 3 paper   
requirements-full.txt    pinned versions used for all runs
requirements-lock.txt    complete environment of our Windows machine (sample runs, embedding experiment)
requirements-mac.txt     complete environment of the machine that ran the full-dataset pipeline
```

## Setup

We used Python 3.14.2. Create a virtual environment and install the pinned versions:

```bash
python3.14 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-full.txt
```

`requirements-full.txt` covers everything except the optional embedding experiment (step 5b), which also needs `sentence-transformers`; `requirements-lock.txt` lists our complete environment.

Two datasets are used:

- **Official sample** (13,000 distinct contents, same schema as the full release). Labels were drawn from it. Clone it inside the repository root, so that `../gitskills-sample` resolves from `code/`:
  ```bash
  git clone https://github.com/giuseppedestefanis/gitskills-sample
  cd gitskills-sample && unzip agent_skills_sample.zip && cd ..
  ```
- **Full release**, `agent_skills_release.db` (41 GB), from Zenodo: https://doi.org/10.5281/zenodo.21875637.

All scripts run from inside `code/`. They read and write three folders, which can be changed with environment variables:

| Variable | Default | Holds |
|---|---|---|
| `SKILL_WORK` | `work/` | intermediate files (large, never committed) |
| `SKILL_LABELS` | `labeling/` | pairs, sheets, gold set |
| `SKILL_RESULTS` | `work/results/` | tables, macros, figures of a run (compare with `paper/results_sample_final/` or `paper/results_full/`) |

`paper/results/` holds exactly the files the compiled paper reads (copies of `paper/results_full/` and, for the sample statistics, of `paper/results_sample_final/`); no script writes there by default, so rerunning the pipeline cannot change the numbers in the paper.

## Part 1: sample run (labelling and evaluation)

| Step | Command | Writes |
|---|---|---|
| 1 | `python 01_extract.py --db ../gitskills-sample/agent_skills_sample.db` | work/skills.pkl, work/occurrences.pkl |
| 2 | `python 02_candidates.py` | work/candidates.pkl (loaded from labeling/candidates.csv) |
| 3 | already done; do not run again | labeling/pairs.csv, sheets |
| 3b | `python 03b_render_viewer.py` | labeling/html/ (complete pages, no resampling) |
| 4 | `python 04_agreement.py` | labeling/adjudication.csv, labeling/gold.csv |
| 5 | `python 05_features.py --pairs gold`, then `python 05_features.py --pairs all` | work/features_gold.pkl, work/features_all.pkl |
| 6 | `python 06_rq1_rq2.py` | RQ1 and RQ2 tables, out-of-fold predictions |
| 7 | `python 07_rq3.py` | RQ3 table and macros |
| 8 | `python 08_stats.py` | McNemar's test, bootstrap confidence intervals |
| 9 | `python 09_whitebox.py` | fig_pair_features.pdf, fig_model.pdf |

Notes:

- Step 2 recomputes candidates only with `--rebuild`. By default it reloads the frozen record in `labeling/candidates.csv`, because the LSA blocker uses randomised SVD whose last digits differ between machines; the frozen record keeps the candidate set identical everywhere.
- Step 3 drew the labelled sample. Running it again would overwrite the annotators' sheets, so it refuses unless `--force` is given.
- If step 4 reports disagreements, fill `final_label` (D, T or U) for each row of `labeling/adjudication.csv` and run it again. Until then it removes `gold.csv`, so later steps cannot run on stale labels.
- Step 5b (`05b_embeddings.py`) is optional: it reproduces our Phase 3 experiment with multilingual sentence embeddings, which did not improve the classifier. Its results are in `paper/results_phase3_semantic/`. If `work/embeddings.npz` exists, steps 5-9 include the embedding features, so delete or rename that file to reproduce the final model.

## Part 2: full-dataset run

The full release does not fit in memory, so steps 10-13 stream it in chunks and produce the same files that steps 6-9 read. The labelled pairs stay the same: the official sample is a subset of the release.

Needs about 80 GB of free disk and 16 GB of RAM. Set the folders first (in every new terminal):

```bash
export SKILL_WORK=~/gitskills/work_full
export SKILL_RESULTS=../paper/results_full
mkdir -p "$SKILL_WORK" "$SKILL_RESULTS"
# Windows PowerShell: $env:SKILL_WORK="C:\gitskills\work_full"; $env:SKILL_RESULTS="..\paper\results_full"
```

| Step | Command | What it does | Time (MacBook Pro) |
|---|---|---|---|
| 10 | `python 10_full_extract.py --db ~/gitskills/agent_skills_release.db` | streams the release with the filters of step 1 | 1-2 h |
| 11 | `python 11_full_index.py` | boilerplate lines over the whole corpus, MinHash signatures | 1-2 h |
| 12 | `python 12_full_candidates.py` | same-name and MinHash candidates | 10-40 min |
| 13 | `python 13_full_features.py --pairs gold` | features of the 400 gold pairs with full-corpus statistics | 10-20 min |
| 13 | `python 13_full_features.py --pairs all --workers 6` | features of every candidate pair, in parallel | 1-3 h |
| 6-9 | `python 06_rq1_rq2.py`, `python 07_rq3.py`, `python 08_stats.py`, `python 09_whitebox.py` | as in Part 1 | 30-60 min |
| 14 | `python 14_provenance.py --db ~/gitskills/agent_skills_release.db` | provenance evidence for the labelled pairs | 1 min |
| 15 | `python 15_validate_edges.py --make --annotators Bhavesh,Abhishek,Mahima,Pratiksha` | validation kit for predicted links | minutes |
| 16 | `python 16_edge_diagnostics.py` | where the predicted links come from: bands, names, hubs, largest components | 10-20 min |
| 7 | `python 07_rq3.py --same-name-only` | conservative RQ3 variant: families from same-name links only (files `*_samename*`) | 10-20 min |

Differences from the sample run, all deliberate:

- **No LSA blocker.** At this scale we generate candidates with MinHash and same-name blocking only. In the labelled sample, the pairs found only by LSA (band B6) contain no derived pair.
- **Bucket caps.** A MinHash bucket with more than `--max-bucket` skills (default 50) is not expanded into all pairs; each member is paired with the `--anchors` lowest-id members (default 5). Large catalogs of near-identical skills would otherwise produce billions of pairs.
- **Corpus statistics.** Boilerplate lines are counted over all skills. TF-IDF, LSA and normalisation models are fitted once on 50,000 randomly chosen skills plus every gold skill (`--fit-size`), then applied to all pairs.

On the sample database, steps 10-13 reproduce the features of steps 1-5 exactly (same 11,009 skills, 2,476 boilerplate lines, 4,352 MinHash pairs, identical gold features), so the two runs differ only in scale.

If step 12 prints more than about 40 million candidate pairs, rerun it with `--max-bucket 30 --anchors 3` before step 13. If step 13 runs out of memory, lower `--workers`, or delete `work_full/full_models.pkl` and use a smaller `--fit-size`.

## Part 3: Phase 4 analyses

These run on the full-dataset work folder of Part 2. `run_phase4_mac.sh` runs all of them in order, logs every step to `gitskills/phase4_log.txt` and stops at the first error; if the work folder of Part 2 is missing, it rebuilds it first (results of the rebuild go to `paper/results_full_rerun/`, so committed results are never overwritten):

```bash
caffeinate -i bash code/run_phase4_mac.sh ~/gitskills/agent_skills_release.db
```

| Step | Command | What it does |
|---|---|---|
| 17 | `python 17_copy_network.py --all-links` | joins the gold set, the validation sample and every predicted link with the dated copy network of Seddik (Skill Constellations, release data-v1.0, CC BY 4.0; downloaded once, 591 MB): how many are dated by commits, how many the network connects, time between first appearances |
| 7 | `python 07_rq3.py --hub-degree 50` | RQ3 with links through hubs limited: a skill with more than 50 predicted links keeps only its same-name links (files `*_hub50*`) |
| 18 | `python 18_stress_kit.py --make` / `--score` | stress test on cross-language and heavily reworked same-name pairs (30 of each), labelled like the gold set in `labeling/stress/` |
| 11-17 | see the script | the whole pipeline with the boilerplate threshold scaled to the corpus (5 names on 9,944 names in the sample, so 410 on 815,488 in the release), in its own folders `gitskills/work_full_k410` and `paper/results_full_k410` |

As for the validation kit, do not open `labeling/stress/pairs.csv` while labelling: it contains the model's predictions. It is committed only after scoring.

GitSkills identifies files by their git blob hash (`file_sha` is the SHA-1 of the git blob of the content), as the copy network does, so the two join directly. The variant was compared with a rule fixed before the run: it replaces the k = 5 model only if its gold-set F1 is at least as high and fewer of the five largest all-links components join different skills. It did not: its gold-set F1 was higher (0.96), but its largest component grew from 4,564 to 9,090 skills and all five largest components still join different skills, so the final model keeps k = 5.

**Finding the edited relatives of a skill.** `find_relatives.py` applies the method of the paper to any skill: give it a skill folder (or its `SKILL.md`), and it lists the skills of the release that are probably edited copies or sources of it, with the probability of the RQ1 model. It uses the same two blockers, step 13's own feature code and the best RQ1 model, so it needs the work folder of a full-pipeline run (on the official sample, steps 10-13 and 6 take about ten minutes):

```bash
export SKILL_WORK=~/gitskills/work_full SKILL_RESULTS=../paper/results_full
python find_relatives.py path/to/my-skill/ --top 20 --out relatives.csv
```

To query a skill that is already in the release, `export_skill.py` first writes it as a folder: `python export_skill.py <content hash or prefix> --out demo` (add `--db path/to/agent_skills_release.db` to export the exact original file).

## Part 4: response to the Phase 3 review

`run_feedback_mac.sh` runs these on the full-dataset work folder (log in `gitskills/feedback_log.txt`, copied to `paper/results_full/feedback_run_log.txt`):

| Step | Command | What it does |
|---|---|---|
| 6 | `python 06_rq1_rq2.py` | also saves the confusion matrix of every ablation; `macros_owner_shortcut.tex` reports the template/derived confusion without the repository group (same-owner signal) |
| 16 | `python 16_edge_diagnostics.py` | also counts the distinct owners behind the largest components |
| 19 | `python 19_recall_kit.py --make` / `--score` | recall of the predicted links: 60 pairs predicted not derived, stratified by band (B2-B4: 12 each, B5: 14, B0: 6, B1: 4), plus 20 predicted links for blinding; band sizes in `labeling/recall/strata.json`; recall within the candidates with a 95% interval (Jeffreys prior, 10,000 draws) in `recall.json` and `macros_recall.tex` |
| 11, 13, 6, 9 | see the script | boilerplate threshold sensitivity on the gold set: 50 names, 5 owners and 410 owners (`--boiler-by owner`), each in its own folders; `09_whitebox.py --model "Ours (gradient boosting)"` explains the same model at every threshold |

Two checks that need only a GitSkills database (the official sample is enough):

```bash
python 20_blob_hash_check.py --db ../gitskills-sample/agent_skills_sample.db    # file_sha is the git blob hash (200 of 200)
python 21_taxonomy_suggest.py --db ../gitskills-sample/agent_skills_sample.db   # reproduces the 400 suggested sub-categories
```

`paper/results/` holds only the files the compiled paper reads (see Setup).

## Part 5: response to the Phase 4 review

Precision of the links inside the two largest all-links families (the Composio integration catalog and a second catalog). Run from `code/` with the folders of the full-dataset run (Part 2; on the Mac of Part 4, `SKILL_WORK` is `../gitskills/work_full`):

```bash
export SKILL_WORK=~/gitskills/work_full SKILL_RESULTS=../paper/results_full
python 15_validate_edges.py --make --families 2 --edges 20 --decoys 5 --kit families --id-prefix F --prefix ResFam
# label labeling/families/sheet_<name>.csv with the usual rubric and viewer (labeling/families/html/index.html)
python 15_validate_edges.py --score --kit families --prefix ResFam
```

`--make` rebuilds the all-links Louvain families exactly as step 7 does (it stops if their sizes differ from `rq3_top_families.csv`), draws 20 predicted links and up to 5 decoys (candidate pairs predicted not derived) from inside each of the two largest families, and writes the size, names and owners of each family to `families_families.json`. `--score` writes the precision per family, split by same and different names, to `families.json` and `macros_families.tex`; copy the macros file to `paper/results/`.

## Labelling

**Gold set (400 pairs).** Every pair was labelled by two of us independently with the rubric in `labeling/GUIDELINES.md`, using the viewer in `labeling/html/`. A pair is *derived* when the two skills share distinctive content that is unlikely to be written twice independently (renamed and translated copies included); *template* when only generic scaffolding is shared; *unrelated* otherwise. Disagreements were settled in discussion (`labeling/adjudication.csv`).

**Validation of predicted links (full dataset).** Step 15 draws 80 links the model predicts on the full dataset and 40 candidate pairs it predicts as not derived, shuffled together. Each annotator labels their sheet in `labeling/validation/` with the same rubric and viewer. Do not open `labeling/validation/pairs.csv` while labelling: it shows which pairs the model predicted. Afterwards:

```bash
python 15_validate_edges.py --score
```

reports the agreement, the precision of the predicted links with a 95% confidence interval and the share of derived pairs among the decoys. Disagreements are settled through `labeling/validation/adjudication.csv`, as for the gold set.

## Reproducibility

- Versions are pinned in `requirements-full.txt`; all random choices use a fixed seed (625).
- Candidate pairs of the sample run are frozen in `labeling/candidates.csv`; the labelled sample is stored by content hash in `labeling/pairs.csv`.
- Threshold tuning rounds scores before choosing a threshold, so tiny floating-point differences between machines cannot change baseline decisions.
- The labelling viewer shows complete skills; `03b_render_viewer.py` rebuilds it from `pairs.csv` without resampling.
- Fenced code blocks are parsed as in CommonMark (fence length and indentation respected, unclosed fences run to the end).
- The sample keeps each skill in at most two candidate pairs and each name in at most four; the 20 random pairs were drawn without the skill limit, so one skill appears in a third pair (P0044, P0145, P0096).
- The version of the code and results reported in the Phase 3 paper is tagged `phase3`; the final (Phase 4) paper is tagged `phase4`.
- Rerunning the sample pipeline on Linux with the pinned versions gives identical decisions for every baseline and for logistic regression; the tree models differ in one of 400 out-of-fold decisions (gradient boosting: P0141, random forest: P0297) because of floating-point differences between platforms, which moves the sample-scale F1 of gradient boosting from 0.944 to 0.950. All sample values used in the paper are identical.

## Data

GitSkills: Destefanis, Graziotin, Vaccargiu and Ortu, *GitSkills: A Dataset of Agent Skills on GitHub*, MSR 2027 (arXiv:2608.10906); release at https://doi.org/10.5281/zenodo.21875637; official sample at https://github.com/giuseppedestefanis/gitskills-sample.


## Use of AI tools

We used an AI assistant (Claude Opus 5.5, Anthropic) for brainstorming the research direction; for searching the literature, which led us to the Skill Constellations study; for help in debugging the analysis scripts and assisting with the approach overview figure; for a review of labels and notes after the annotators had finished labelling, which changed some confidence values and notes but no labels; for suggestions during the adjudication of disagreements, where the final decisions were ours; and for drafting parts of the paper's text from our results and notes, which we reviewed and edited. We also used it to write the scripts of the later analyses, including the check of the largest families, and the `find_relatives` tool, which we tested and ran ourselves; to propose taxonomy sub-categories from our labelling notes, which the annotators confirmed or corrected; and to suggest revisions of the text in response to the review. All labels were assigned by the authors, and the authors take full responsibility for the content of the paper.
