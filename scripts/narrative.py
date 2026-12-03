"""Shared, evidence-bounded prose for the report and notebook."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / 'reports/results/results.json').read_text())
AUTHOR = 'Albert Kabore'
AFFILIATION = 'PHD student in AI at the University of the Cumberlands'
HYB, POP, KNN, DL = 'Hybrid LTR (GBM)', 'Popularity', 'Item-kNN CF', 'Attentive neural (DL)'

def pct(x, d=1):
    return f'{100*x:.{d}f}%'

def _rank(model, k=10, metric='ndcg'):
    return next(r[metric] for r in R['ranking'] if r['K'] == k and r['model'] == model)

S, C, FM = R['split'], R['cleaning'], R['failure_modes']
PRIM = R['ab_results']['primary_hit@10']
GUARD = R['ab_results']['guardrails']
ACC = {r['model']: r for r in R['accuracy']}
ABL = {r['removed_group']: r for r in R['ablation']['rows']}
BEYOND = {r['model']: r for r in R['beyond_accuracy']}
KNN_DL_P = next(p['p_holm'] for p in R['all_pairs'] if {p['model_a'], p['model_b']} == {KNN, DL})
FRIENDLY = {POP: 'popularity baseline', KNN: 'item-kNN', DL: 'attention model', HYB: 'hybrid'}

INTRODUCTION = [
    'Two questions drive this evaluation: how accurately can a model predict a recorded star rating, and which '
    'model puts the products a reviewer later rates near the top of a recommendation list? The Amazon Beauty '
    'data allows both questions to be tested. It also exposes a practical problem: most reviewers have too '
    'little history for the personalized models evaluated here.',
    'The comparison covers popularity, a regularized bias baseline, item kNN, matrix factorization, a profile '
    'regressor, an attention model, and a hybrid ranker. Models are judged on chronological holdouts using '
    'rating error, ranking quality, and catalog exposure. Case studies and explanations examine what those '
    'aggregate scores leave unclear.',
    'Reviewer IDs, product IDs, stars, and dates are the entire observed record. Purchases, impressions, '
    'product descriptions, demographics, and participant responses are absent. Business outcomes and interface '
    'satisfaction therefore remain open questions. The historical arm comparison tests an analysis workflow; '
    'the requirement audit separates completed work from research that still needs new evidence.'
]

OBSERVATIONS = {
    1: [
        f"Although the file contains {R['raw']['rows']:,} ratings, {pct(R['raw']['share_single_rating_users'])} of reviewers appear only once. That imbalance makes personalized learning difficult for most accounts.",
        f"The top 1% of products attract {pct(R['raw']['share_ratings_top1pct_items'])} of ratings. A model can recover frequently rated items while providing uneven visibility across the catalog.",
        'The star distribution is concentrated near the upper end. This limits how much a small rating error says about useful product discovery. The missing product descriptions and purchase logs also narrow which evaluation claims are defensible.',
        'Dates support chronological evaluation, but daily timestamps cannot reconstruct browsing sessions or establish the order of actions within a day.'
    ],
    2: [
        f"Screening identified {C['bot_users_total']} suspicious accounts and removed {C['bot_rows_removed']:,} ratings. These counts quantify the heuristic's effect, rather than establishing that every excluded reviewer was automated.",
        f"Only {pct(S['test_share_fully_warm_rows'])} of test ratings involve users and products retained in the training core. Reported personalized performance therefore describes a small, selected population.",
        'Screening and core filtering use training history, preventing selection from future account behavior. Keeping the eligibility universe fixed also makes coverage limitations visible.',
        'Outside that universe, some entities are genuinely new while others simply lack enough prior activity. These groups should not automatically be interpreted as entirely new customers or newly launched products.'
    ],
    3: [
        f"The hybrid's NDCG@10 of {_rank(HYB):.4f} exceeds popularity's {_rank(POP):.4f}, but this measures recovery of later rated products within the eligible cohort, rather than measuring what a recommendation caused in practice.",
        f"The regularized bias baseline has the lowest RMSE, {ACC['Bias baseline']['RMSE']:.3f}. Its weak ranking results show that predicting star values and retrieving products are different objectives.",
        f"The item kNN versus attention comparison gives an adjusted p-value of {KNN_DL_P:.3f}; insufficient evidence of a difference does not establish equivalent performance.",
        'Positive-only ranking separates favorable ratings from any observed interaction. Interpreting both tables prevents a recommendation later rated poorly from being mistaken for evidence of satisfaction.'
    ],
    4: [
        f"Historical Hit@10 is {pct(PRIM['rate_control'],2)} in control and {pct(PRIM['rate_treatment'],2)} in treatment. The observed gap describes agreement with logged ratings, rather than behavior caused by delivered recommendations.",
        f"The A/A rejection rate is {pct(R['aa_test']['false_positive_rate'])}; its interval includes the nominal 5%. This result does not establish that the procedure is excessively liberal.",
        f"Negative overlap rises from {pct(GUARD['negative_exposure']['rate_control'],2)} to {pct(GUARD['negative_exposure']['rate_treatment'],2)}. This exploratory warning should be considered alongside the favorable primary metric, not dismissed because engagement recovery improved.",
        'The power calculation uses a rating overlap baseline. A purchase experiment requires its own baseline, eligible population, and fixed observation horizon before any sample requirement can be transferred.'
    ],
    5: [
        f"Among {next(x['rated_recommendations'] for x in R['explicit_feedback']['by_model'] if x['model'] == HYB)} hybrid overlaps, {pct(next(x['thumbs_up_share'] for x in R['explicit_feedback']['by_model'] if x['model'] == HYB))} carry four or five stars. That conditional distribution describes selected rated products, not satisfaction with an actual online recommendation interface.",
        f"The clustering identifies {R['personas']['k']} behavioral segments. Their differing activity and rating patterns help describe the evaluated cohort, but the labels do not establish validated customer personas.",
        "The lifecycle plot compares prior rating counts rather than following shoppers through checkout. Differences between stages cannot establish how an individual's experience changes over time.",
        'No interview transcripts, survey responses, or participant comments were analyzed. The proposed instruments identify missing qualitative evidence without supplying observed themes or sentiment results.'
    ],
    6: [
        'The observed positive and one-star cases demonstrate that strong interaction signals can precede contrasting ratings. Their explanations identify scoring mechanisms without guaranteeing that a user will enjoy a product.',
        'The short-history case succeeds within the training core. It demonstrates a sparse eligible history, rather than successful personalization for an entirely unseen reviewer.',
        'Popularity and history similarity indicators describe concentrated or narrow recommendations. They do not establish seller harm or a filter bubble developing over repeated recommendation cycles.',
        'Automated list integrity checks found no defects in evaluated lists. This leaves serving outages, inventory errors, and documented financial consequences outside the evidence.'
    ],
    7: [
        f"SHAP and LIME share {pct(R['shap_lime_agreement']['mean_top5_overlap'],0)} of their leading five features on average across 30 positive candidates. This agreement supports a description of model behavior without verifying explanation stability. Agreement does not demonstrate trust.",
        f"Removing deep features changes NDCG@10 by {ABL['deep (attention)']['delta_vs_full']:+.4f}. Deep-generated candidates and source counts remain, so the experiment cannot establish that the generator is unnecessary.",
        'The attention display shows recent history receiving substantial weight. Internal weights are not validated contributions to any particular recommendation.',
        'Behavioral disparities and exposure concentration are measurable here. Missing demographic attributes prevent protected group comparisons, while correlated features restrict causal interpretations of the explanation plots.'
    ]
}

FINAL_INSIGHTS = [
    f"The hybrid led the ranking comparison on the warm test cohort: NDCG@10 reached {_rank(HYB):.4f}, against {_rank(POP):.4f} for popularity. The bias baseline, which predicts star values, had the lowest RMSE among evaluated models. A shortlist recommender therefore needs a ranking objective; low star prediction error alone would have selected a different system. Paired tests and user bootstrap intervals quantify uncertainty for this specific model comparison.",
    f"Coverage is the larger obstacle. Just {pct(S['test_share_fully_warm_rows'])} of test ratings involve both a user and a product retained in the training core. Some excluded entities are genuinely new; others were filtered out because their earlier activity was sparse. Results from the retained group offer little evidence about how the system would serve the rest.",
    f"Higher ranking quality also comes with narrower catalog exposure. The hybrid covers {pct(BEYOND[HYB]['catalog_coverage'])} of eligible products, compared with {pct(BEYOND[KNN]['catalog_coverage'])} for kNN. Its exposure Gini is higher. Together with the rise in negative rating overlap across the historical arms, these findings give a reason to track discovery and adverse outcomes alongside the primary metric.",
    'No recommendation lists were delivered during the arm comparison. The large gap in rating overlap measures predictive agreement with existing records, leaving causal engagement and revenue effects unresolved. An online trial needs an outcome baseline drawn from actual exposures and orders, a fixed observation period, and enough users to detect a useful change.',
    f"Explanations make the scores easier to inspect. SHAP and LIME shared {pct(R['shap_lime_agreement']['mean_top5_overlap'],0)} of their leading features on average across 30 positive candidates; no user study tested whether those explanations were understood. Removing deep score features left candidates from the deep model in the pool, so the ablation leaves that generator's value unresolved. Descriptive product metadata, separate explanation tests, and feedback from study participants are needed to judge whether the model's apparent strengths translate into useful recommendations."
]
assert all(sum(len(s.split()) for s in items) == 100 for items in OBSERVATIONS.values())
assert sum(len(s.split()) for s in FINAL_INSIGHTS) == 300

RECOMMENDATIONS = [
    'Run a live trial with user assignment fixed at enrollment. Choose one purchase outcome and keep all assigned users in the analysis, including those who never return.',
    'Size that trial from its own baseline and a minimum useful effect. Give users the same follow-up period and cover complete weekly cycles.',
    'Before removing the deep generator, rebuild candidate pools and source counts without it. Test the resulting pipeline against a chosen non-inferiority margin on fresh data.',
    'Add real product descriptions and category data, then evaluate content-based recommendations for users and items excluded by the current core filter.',
    'Try reranking that accounts for exposure. Report its effect on relevance, diversity, visibility for less popular products, and negative rating overlap.',
    'Carry out the planned survey and 24 interviews. Recruit some users outside the training core so the research includes people the current evaluation misses.',
    'Repeat the comparisons across time windows and training seeds. Check score calibration and explanation fidelity, then test comprehension with people who have used the system.'
]

CONCLUSION = [
    'Under this temporal split, the hybrid recovered later-rated products more successfully than the popularity '
    'baseline. That finding warrants a live experiment, with coverage and exposure treated as part of model '
    'quality. The gap between rating prediction and ranking also matters: selecting solely on RMSE would have '
    'favored a different system.',
    'Further progress depends on evidence this file cannot provide. Purchase and exposure logs are needed for '
    'business impact; interviews and surveys for user experience; demographic data for protected-group fairness. '
    'A deployment decision should wait for those measurements and for evaluation across additional time windows.'
]
