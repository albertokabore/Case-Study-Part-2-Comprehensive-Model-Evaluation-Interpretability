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
KNN_DL_P = next(p['p_holm'] for p in R['all_pairs'] if {p['model_a'], p['model_b']} == {KNN, DL})
FRIENDLY = {POP: 'popularity baseline', KNN: 'item-kNN', DL: 'attention model', HYB: 'hybrid'}

INTRODUCTION = [
    'A recommendation system can predict ratings reasonably well while missing the products a customer later chooses. '
    'It can also improve ranking by concentrating attention on a small part of the catalogue. This study examines '
    'those tensions using the Amazon Beauty ratings dataset specified in the assignment.',
    'Seven approaches are compared: popularity, a regularised bias baseline, item-based collaborative filtering, '
    'matrix factorisation, a profile-based gradient-boosted regressor, an attention model, and a hybrid ranker. '
    'The evaluation combines temporal holdouts, statistical comparisons, catalogue exposure, case studies, and model explanations.',
    'The file contains reviewer IDs, product IDs, star ratings, and dates. It has no verified purchases, impressions, '
    'product descriptions, demographic attributes, or research-participant responses. Those omissions limit the conclusions. '
    'Historical arm comparisons are an exercise in experiment analysis; behavioural segments are descriptive; '
    'the qualitative instruments remain a research plan. The requirement audit identifies work that still needs new evidence.'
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
    f"The hybrid provides the strongest observed ranking performance within the evaluated warm cohort, reaching NDCG@10 of {_rank(HYB):.4f} against {_rank(POP):.4f} for popularity. This advantage concerns recovery of recorded ratings. It does not establish that users would prefer its recommendations or buy the products that appear in its lists.",
    f"Coverage limits the reach of that finding. Only {pct(S['test_share_fully_warm_rows'])} of test interactions belong to the fixed training universe. The excluded population combines genuinely new entities with existing ones removed by activity thresholds. Generalizing results to that population would require additional models, appropriate product information, and direct evaluation of cold start behavior.",
    'Rating prediction and retrieval lead to different model choices. The bias baseline attains the lowest RMSE, yet has weak ranking quality. This disagreement shows why an operational decision needs a clearly defined target. Exposure concentration adds a consideration: a higher NDCG does not automatically mean broader catalog visibility.',
    'The historical arm exercise demonstrates the analysis workflow without estimating causal treatment effects. Users never received these lists, so differences in rating overlap do not measure behavioral change caused by a model. Increased negative overlap is an exploratory warning. Business decisions require an actual randomized experiment with prespecified outcomes, sufficient power, and guardrails.',
    "Interpretability makes model behavior inspectable, but it does not validate user trust. SHAP and LIME agree partly, while correlated inputs limit their interpretation. The feature ablation retains the deep generator's candidates, so its results do not justify removing that component. Attention weights and embedding plots provide descriptive evidence rather than proof of causal reasoning.",
    'The evidence supports continued testing of the hybrid with attention to coverage, exposure, and negative feedback. It cannot replace uncollected surveys and interviews or resolve demographic fairness. Rolling temporal evaluations, repeated training seeds, and purchase outcomes would test whether these observations persist and matter beyond this dataset.'
]
assert all(sum(len(s.split()) for s in items) == 100 for items in OBSERVATIONS.values())
assert sum(len(s.split()) for s in FINAL_INSIGHTS) == 300

RECOMMENDATIONS = [
    'Evaluate the hybrid in a live, user-randomised experiment with eligibility fixed at enrolment, persistent assignment, exposure logging, and an intention-to-treat analysis.',
    'Recalculate power for a single chosen online primary metric using its actual baseline. Observe each enrolled user for the same prespecified period and cover complete weekly cycles.',
    'Test a complete pipeline without the deep generator, regenerating candidate pools and source counts. Use a prespecified non-inferiority margin before claiming a cheaper model preserves quality.',
    'Obtain authentic product metadata and evaluate a true content-based model, including users and products excluded by the current core filter.',
    'Compare exposure-aware reranking against the accepted hybrid on relevance, diversity, long-tail exposure, and negative-rating overlap.',
    'Collect the planned survey and 24 interviews. Include low-activity users outside the evaluated cohort so research does not reproduce the same selection bias.',
    'Repeat the evaluation across rolling time windows and training seeds. Add tests of explanation fidelity and model calibration before showing individual prediction scores to users.'
]

CONCLUSION = [
    f"The hybrid achieved NDCG@10 of {_rank(HYB):.4f}, compared with {_rank(POP):.4f} for popularity, on the warm test cohort. "
    'The accompanying comparisons quantify evidence for differences under this temporal protocol. Rating accuracy, '
    'catalogue exposure, and negative-rating overlap add qualifications that ranking scores alone would miss.',
    'The evidence supports further evaluation of the hybrid rather than a deployment claim. The study does not establish '
    'causal business lift, measured explanation effectiveness, or demographic fairness. Completing the assignment in full '
    'requires a live experiment, genuine product content, and collected qualitative evidence.'
]
