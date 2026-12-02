"""Markdown guides placed immediately before the code they describe."""
from __future__ import annotations

import re
import nbformat as nbf

VISUAL_TITLES = {
    "01_eda_overview": "Rating distribution, annual rating volume, and catalog concentration",
    "02_temporal_split": "Chronological training, validation, and test windows",
    "03_ranking_ci": "Ranking quality with bootstrap confidence intervals",
    "03_pairwise_tests": "Pairwise NDCG comparisons after Holm correction",
    "04_ab_weekly": "Historical arm comparisons by week",
    "05_user_journey": "Ranking quality across prior rating counts",
    "07_shap_summary": "SHAP contributions across sampled candidates",
    "07_shap_force_case_A": "SHAP explanation of the positive case",
    "07_shap_force_case_B": "SHAP explanation of the one-star case",
    "07_shap_dependence": "SHAP dependence for the leading feature",
    "07_lime_case_A": "LIME explanation of the positive case",
    "07_permutation_importance": "Permutation importance on the candidate sample",
    "07_pdp": "Partial dependence of model log odds",
    "07_attention": "Attention across recent history positions",
    "07_tsne_embeddings": "Item embeddings projected with t-SNE",
    "07_exposure_fairness": "Exposure concentration across popularity deciles",
    "08_tradeoff": "Ranking quality and recommendation novelty",
}

# Match the code's purpose, not execution counts, which change when cells are split.
CODE_GUIDES = [
    ("import os, sys, json", "Environment, configuration, and reproducibility",
     "Set the random seeds, evaluation settings, artifact paths, and CPU thread limit before loading data."),
    ("raw = D.load_raw()", "Load the ratings and inspect the available evidence",
     "Check dimensions, missing values, rating frequencies, dates, and the proportion of reviewers with a single rating."),
    ("availability = pd.DataFrame", "Audit requested and available signals",
     "Separate observed fields from missing clicks, orders, product content, demographic attributes, and qualitative responses."),
    ("import gc", "Clean ratings and fit the account screen on training history",
     "Retain the cleaning audit. The screening rules flag suspicious accounts and do not establish verified automation."),
    ("per_day = df.assign", "Construct chronological windows and the training core",
     "Summarize rating days, freeze the user and item universe from training, and retain excluded interactions for the coverage audit."),
    ("train_n = D.add_normalised_ratings", "Inspect feedback transformations and cold-start coverage",
     "Display normalized training ratings and the share of validation and test interactions outside the fixed core."),
    ('print("Fitting base models on TRAIN', "Fit base recommenders and retrieve validation candidates",
     "Generate candidates from pre-validation history. Candidate recall describes the retrieval ceiling before reranking."),
    ("# Learned models trained on validation", "Train the profile regressor and hybrid reranker",
     "Learn from validation outcomes using earlier features; estimate the popularity baseline for the later power calculation."),
    ("del base_val; gc.collect()", "Refit base models and score the held-out test cohort",
     "Use training plus warm validation history, mask previously rated products, and construct test candidates without fitting on test labels."),
    ("tu, ti, ty =", "Estimate rating accuracy with user-clustered uncertainty",
     "Compute RMSE and MAE on observed warm pairs; resample whole users when estimating RMSE confidence intervals."),
    ("# Paired per-user squared errors", "Compare rating errors across the same users",
     "Use each user's mean squared error as the paired unit rather than treating their repeated ratings as independent."),
    ("# Paired per-user mean squared errors", "Compare rating errors across the same users",
     "Use each user's mean squared error as the paired unit rather than treating their repeated ratings as independent."),
    ("truth_te, pos_te, neg_te =", "Evaluate any-rating and positive-only ranking targets",
     "Report user-averaged metrics at several cutoffs. Keep recovery of a later rating separate from recovery of a favorable rating."),
    ("item_pop = np.bincount", "Measure coverage, diversity, novelty, and exposure concentration",
     "Derive item frequencies and similarities from pre-test history. These behavioral measures do not establish semantic diversity or seller fairness."),
    ("biz_rows = []", "Summarize rating-overlap business proxies",
     "Count any, positive, and negative overlaps with logged ratings. These are not observed clicks, purchases, or revenue."),
    ("omni_ndcg = ST.omnibus", "Test overall differences among the recommendation models",
     "Use Friedman and repeated-measures ANOVA summaries before interpreting the paired model comparisons."),
    ("vs_control = ST.paired_comparisons", "Estimate paired ranking differences and adjust for multiple tests",
     "Report effect sizes, bootstrap intervals, and corrected p-values against popularity, against the hybrid, and across all pairs."),
    ('p0 = float(val_rank["Popularity"]', "Plan sample size from the validation overlap rate",
     "Calculate illustrative users per arm for several relative effects. A live purchase experiment needs its own baseline and follow-up horizon."),
    ("users_df = pd.DataFrame", "Assign historical users within activity and rating strata",
     "Build persistent analysis arms from pre-test covariates and inspect sample counts; this assignment does not change historical user behavior."),
    ("# Covariate balance check", "Inspect balance in pre-period covariates",
     "Compare prior activity and rating tendency between analysis arms. Non-significant tests alone do not prove balance."),
    ("def arm_outcomes", "Compare primary, secondary, and guardrail outcomes",
     "Estimate historical arm differences with confidence intervals and Holm-adjusted secondary tests. Interpret them as offline comparisons."),
    ("# Reliability check: 1,000 A/A", "Check the analysis procedure with repeated A/A assignments",
     "Keep popularity outcomes fixed and randomize arm labels within strata. Report uncertainty around the observed rejection frequency."),
    ("# Exploratory arm differences", "Inspect exploratory differences by activity group",
     "Compare the assigned arms within each activity tercile. Subgroup significance does not establish causal effect heterogeneity."),
    ("fb_rows = []", "Analyze star feedback among rated recommendation overlaps",
     "Compare positive, neutral, and negative shares on a selected subset of rated items; interface satisfaction remains unmeasured."),
    ("# Interaction-stream", "Describe rating-day patterns without inferring browsing sessions",
     "Review the stored interaction summaries. Rating dates cannot identify visits, checkout paths, or retention."),
    ("from sklearn.preprocessing import StandardScaler", "Construct provisional behavioral user segments",
     "Standardize pre-test profiles, compare clustering solutions by silhouette, and describe segment differences without treating labels as validated personas."),
    ("c_h = cand_test.copy()", "Select reproducible success, failure, and edge cases",
     "Apply explicit selection rules and export full histories and recommendation lists. Model scores are uncalibrated classifier outputs."),
    ("# ---------- Failure-mode taxonomy", "Quantify failure indicators and list-integrity defects",
     "Keep coverage, exposure, history similarity, temporal drift, and adverse rating outcomes on their stated denominators."),
    ('print("Filter bubble:"', "Inspect the failure-analysis summaries",
     "Review the measured indicators and integrity counts. History similarity is a narrowness proxy, not proof of a longitudinal filter bubble."),
    ("# Feature ablation", "Retrain the reranker after removing each feature group",
     "Hold candidate retrieval fixed and compare user NDCG with uncertainty. This does not remove candidate generators from the pipeline."),
    ('users_df["tenure"]', "Compare ranking performance across behavioral groups",
     "Adjust the attribute-by-model comparisons with Holm correction. These groups cannot substitute for unavailable demographic attributes."),
    ("def to_jsonable", "Export numerical results and reproducibility information",
     "Save the result tables, configuration, package versions, and input/source hashes used to rebuild the report."),
]


def figure_names(source: str) -> list[str]:
    return re.findall(r'V\.save\([^\n]*?["\']([^"\']+)["\']', source)


def code_heading(code_cell):
    figures = figure_names(code_cell.source)
    if len(figures) > 1:
        raise ValueError("Give each visualization its own code cell before assigning subtitles.")
    if figures:
        title, description = VISUAL_TITLES[figures[0]], ""
    else:
        guide = next((entry for entry in CODE_GUIDES if code_cell.source.startswith(entry[0])), None)
        if guide is None:
            raise ValueError(f"Missing code guide: {code_cell.source.splitlines()[0]}")
        _, title, description = guide
    text = f"#### {title}" + (f"\n\n{description}" if description else "")
    heading = nbf.v4.new_markdown_cell(text)
    heading.metadata["narrative"] = True
    heading.metadata["code_heading"] = {"source_cell": code_cell.id, "figures": figures}
    return heading


def with_code_headings(cells):
    result = []
    for cell in cells:
        if cell.metadata.get("code_heading"):
            continue
        if cell.cell_type == "code":
            result.append(code_heading(cell))
        result.append(cell)
    return result
