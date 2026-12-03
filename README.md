# Case Study Part 2- Comprehensive Model Evaluation & Interpretability

Albert Kabore — PHD student in AI at the University of the Cumberlands

Evaluation of seven recommendation approaches on the assignment-linked
[Amazon Beauty ratings dataset](https://www.kaggle.com/datasets/skillsmuggler/amazon-ratings).
The report and executed notebook distinguish measured results, behavioural proxies, and
research that still requires new data.

## Deliverables

| File | Content |
|---|---|
| [Corrected report](reports/Case_Study_Part2_Report.docx) | Final report with no appendices |
| `notebooks/Case_Study_Part2_Evaluation.ipynb` | Executed analysis and interpretation |
| `reports/results/results.json` | Numerical results, configuration, and run provenance |
| `reports/results/assignment_requirement_audit.csv` | Status against each assignment step |
| `reports/results/assignment_criterion_audit.csv` | Criterion-level evidence, missing work, and report locations |
| `reports/results/` and `reports/figures/` | Supporting tables and figures |
| `src/recsys_eval/` | Data, models, metrics, inference, and experiment-analysis helpers |
| `tests/` | Metric checks and regression tests for leakage and statistical edge cases |

Markdown subtitles sit immediately before each visualization's code, with additional guides
for preparation, fitting, inference, and export. Plots remain embedded in executed outputs.
The notebook keeps observations between steps and a 300-word final insights section.
The Word report contains the results and synthesis without separate observation sections.

## Scope of the evidence

The file has reviewer IDs, product IDs, stars, and dates. It has no impressions, clicks,
orders, product descriptions, demographic attributes, or collected interviews/surveys.
The historical A/B arm exercise does not measure causal treatment effects. The profile-based
GBM is a content proxy, not a true product-content model. Behavioural segments and rating-day
summaries do not establish personas, browsing sessions, or customer satisfaction.

The assignment's live experiment, qualitative fieldwork, true content-based model, online
business metrics, and demographic fairness assessment remain outstanding. The introduction states
the research objectives. Unfielded survey questions, a post-purchase questionnaire, a 24-interview
plan, thematic/sentiment methods, and a proposed journey map are included in report section 6.
The shared fieldwork design is in `scripts/research_design.py` and also appears in the notebook.
No responses or outcomes are fabricated. The separate grading rubric was not supplied.

## Reproduce

```powershell
python -m pip install -r requirements.txt
python -m pytest -q tests
python scripts/build_notebook.py
python scripts/execute_notebook.py
python scripts/add_narrative_to_notebook.py
python scripts/build_report.py
python scripts/check_deliverables.py
```

The first run downloads the ratings with `kagglehub` if `data/ratings_Beauty.csv` is absent.
A full CPU run includes two attention-model fits and can take roughly 40 minutes or longer.
The runner checkpoints completed cells. Model caches include hashes of the training values,
model source, and fit settings. Cached reruns are faster. All recorded random processes use
seed 42; package versions and input/source hashes are recorded with the results.

For a diagnostic subset, set `$env:RECSYS_SMOKE = '1'` before execution. Diagnostic tables and
figures and the diagnostic notebook go to `reports/smoke/`, preserving the full-run artifacts.
Remove that environment variable before the production run.

The account screen is fitted before validation, and the k-core uses training history only.
Core eligibility remains fixed when base models refit on train plus validation. Headline
rating-error intervals resample users; paired error tests use per-user MSE. Ranking includes
both any-rating and positive-only targets. Deep-feature ablation retains the original
candidate pool and does not establish that the deep candidate generator is unnecessary.
