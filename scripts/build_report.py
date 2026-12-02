"""Build the reviewed report from the corrected notebook's numerical artifacts."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import narrative as N
from docx_helpers import BLACK, Report
from report_appendix import add_instruments
ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / 'reports/results', ROOT / 'reports/figures'
R = json.loads((RES / 'results.json').read_text())
if R.get('protocol', {}).get('version') != 'reviewed-2026-12-01':
    raise RuntimeError('Execute the corrected notebook before rebuilding this report.')
if not R.get('provenance') or any('full_history_file' not in c for c in R['case_studies'].values()):
    raise RuntimeError('The final notebook run must finish before rebuilding the reviewed report.')
HYB, POP, KNN, DL = N.HYB, N.POP, N.KNN, N.DL
S, C = R['split'], R['cleaning']
rank = pd.DataFrame(R['ranking']); r10 = rank[rank.K == 10].set_index('model')
acc = pd.DataFrame(R['accuracy']); ba = pd.DataFrame(R['beyond_accuracy'])
AB = R['ab_results']; prim = AB['primary_hit@10']; fm = R['failure_modes']
pairs = pd.DataFrame(R['all_pairs'])
rep = Report(); doc = rep.doc

def pct(x, d=1): return f'{100*x:.{d}f}%'
def fp(x):
    if x is None or pd.isna(x): return 'n/a'
    return '< 0.001' if x < .001 else f'{x:.3f}'
def table(frame, caption, rename=None, widths=None, fmt=None):
    return rep.table(frame.rename(columns=rename or {}), caption, col_widths=widths, font_size=8.5, fmt=fmt)
def fig(name, caption, width=6.3): rep.figure(FIG / (name + '.png'), caption, width=width)

for _ in range(3): doc.add_paragraph()
rep.p('Case Study Part 2',size=14,color=BLACK,align=WD_ALIGN_PARAGRAPH.CENTER)
rep.p('Comprehensive Model Evaluation and Interpretability',size=23,align=WD_ALIGN_PARAGRAPH.CENTER)
rep.p('E-commerce Product Recommendation System: Amazon Beauty Ratings',size=14,align=WD_ALIGN_PARAGRAPH.CENTER)
doc.add_paragraph()
rep.p(f'**{N.AUTHOR}**',size=16,align=WD_ALIGN_PARAGRAPH.CENTER)
rep.p(f'**{N.AFFILIATION}**',size=12,align=WD_ALIGN_PARAGRAPH.CENTER)
rep.p('December 1, 2026',size=11,align=WD_ALIGN_PARAGRAPH.CENTER)
rep.p('Companion analysis: notebooks/Case_Study_Part2_Evaluation.ipynb',size=9,color=BLACK,align=WD_ALIGN_PARAGRAPH.CENTER)
rep.page_break()
rep.h('Abstract')
rep.p(f"Seven recommendation approaches were evaluated on {R['raw']['rows']:,} Amazon Beauty ratings using chronological holdouts. "
      f"The hybrid achieved NDCG@10 of {r10.loc[HYB,'ndcg']:.4f}, compared with {r10.loc[POP,'ndcg']:.4f} for popularity. "
      'Paired user comparisons, multiple-testing adjustments, and bootstrap intervals describe uncertainty under this split. '
      'The study also examines catalogue exposure, rating feedback, illustrative failures, and explanations. '
      f"Only {pct(S['test_share_fully_warm_rows'])} of test ratings lie within the fixed training-core universe. "
      'A historical arm-assignment exercise demonstrates experiment-analysis code but estimates no causal treatment effect. '
      'True content-based modelling, live business outcomes, demographic fairness, and collected qualitative evidence '
      'remain unavailable. The findings support further evaluation of the hybrid rather than deployment claims.')
rep.h('Contents')
rep.numbered(['Research scope','Data collection','Preprocessing and evaluation protocol','Models and quantitative results',
              'A/B framework and historical exercise','User feedback and qualitative research design','Cases and failures',
              'Interpretability and fairness','Interpretation and recommendations','Limitations and requirement audit',
              'Conclusion','References and appendices'])
rep.page_break()
rep.h('1. Research scope')
for p in N.INTRODUCTION: rep.p(p)
rep.h('2. Data collection (Step 1)')
rep.p('The source is the assignment-linked Kaggle dataset, skillsmuggler/amazon-ratings, file ratings_Beauty.csv. '
      'Its fields are UserId, ProductId, Rating, and Timestamp. McAuley\'s archive distinguishes ratings-only files '
      'from richer review and metadata releases; those additional fields are not in this local file '
      '(McAuley, n.d.; skillsmuggler, n.d.).')
raw = R['raw']
table(pd.DataFrame([
    ('Ratings',f"{raw['rows']:,}"),('Users / products',f"{raw['users']:,} / {raw['items']:,}"),
    ('Dates',f"{raw['first_date']} to {raw['last_date']}"),('Matrix density',f"{raw['density']:.3e}"),
    ('Mean stars',f"{raw['mean_rating']:.2f}"),('Single-rating users',pct(raw['share_single_rating_users'])),
    ('Single-rating products',pct(raw['share_single_rating_items'])),
    ('Ratings on top 1% of products',pct(raw['share_ratings_top1pct_items']))
],columns=['Property','Observed value']),'Raw dataset profile.',widths=[3,3.5])
fig('01_eda_overview','Star ratings, annual rating volume, and product concentration.')
table(pd.read_csv(RES/'data_availability.csv'),'Availability of requested signals.',widths=[1.8,1.5,3.2])
rep.p('The five-star skew and many single-rating users restrict training and evaluation. A rating records an '
      'opinion; it is not proof of an order, click, impression, or shopping visit.')
rep.h('3. Preprocessing and evaluation protocol (Step 2)')
rep.h('3.1 Cleaning and account screening',2)
rep.p(f"Validation found {C['invalid_rating_or_ts']} invalid rating/timestamp rows and {C['duplicate_user_item']} repeated user-product pairs. "
      'The general rule retains the earliest duplicate, preventing later records from erasing training observations. '
      'Date boundaries are fixed before account screening. Suspicious-account rules use only pre-validation history: '
      'at least 20 ratings on a day, or at least 10 on a day with no variation in the account\'s prior star values. '
      f"The frozen screen flagged {C['bot_users_total']} accounts and removed {C['bot_rows_removed']:,} ratings. "
      'These heuristics can remove prolific legitimate reviewers and miss automation that begins later. They do not verify bot traffic.')
rep.h('3.2 Feedback and normalisation',2)
rep.p('Raw stars are retained for rating prediction. A training-only demonstration also computes (rating - 1)/4 '
      'and per-user mean-centred stars. These demonstration columns are not supplied to every model; models use '
      'their own rating or interaction objectives. Any rating is an implicit recorded interaction. Ratings of '
      'four or five stars are positive; one or two are negative. Missing pairs remain unobserved, not confirmed dislikes.')
rep.h('3.3 Chronology and eligibility',2)
rep.p(f"Training precedes {S['val_start']}; validation covers {S['val_start']} up to but excluding {S['test_start']}; "
      f"test covers {S['test_start']} through {S['test_end']}. The boundaries are the 80th and 90th time percentiles "
      'before screening. Tied days stay in one window. The iterative training-only k-core requires three ratings '
      'per user and five per item. Its user universe and catalogue remain fixed. Base models refit on core '
      'training plus warm validation rows; GBMs learn validation outcomes from pre-validation features. '
      'No fitting labels come from test. Previously rated products are masked from recommendations.')
table(pd.DataFrame([
    ('Training core',S['train_core_rows'],S['train_core_users'],S['train_core_items']),
    ('Validation, warm',S['val_warm_rows'],S['val_warm_users'],None),
    ('Test, warm',S['test_warm_rows'],S['test_warm_users'],None)
],columns=['Window','Ratings','Users','Products']),'Modelled data after training-core filtering.',widths=[2.3,1.4,1.4,1.4])
fig('02_temporal_split','Weekly rating volume and temporal boundaries.')
table(pd.DataFrame([
    ('Outside user core',S['val_share_cold_user_rows'],S['test_share_cold_user_rows']),
    ('Outside item core',S['val_share_cold_item_rows'],S['test_share_cold_item_rows']),
    ('Core user, outside item core',S['val_share_warm_user_cold_item_rows'],S['test_share_warm_user_cold_item_rows']),
    ('Both inside core',S['val_share_fully_warm_rows'],S['test_share_fully_warm_rows'])
],columns=['Share of window ratings','Validation','Test']),'Coverage of the fixed training universe; user/item exclusion shares overlap.',
      widths=[3.5,1.5,1.5],fmt={'Validation':pct,'Test':pct})
rep.p('The code\'s cold-start label combines genuinely unseen entities with existing entities removed by activity '
      'thresholds. It does not measure first-time customers. Coverage is a share of ratings, not site traffic. '
      'Time quantiles define a retrospective benchmark; prospective dates should be fixed in advance. '
      'Within-day action order is unknown, limiting next-item sequence interpretation.')
rep.h('4. Models and quantitative results (Step 3)')
table(pd.DataFrame([
    ('Popularity','Interaction counts; non-personalised ranking.'),
    ('Bias baseline','Regularised global, user, and item rating offsets.'),
    ('Item-kNN CF','Binary co-rating cosine; shrinkage 10, 100 neighbours; residual rating prediction.'),
    ('Matrix factorisation','32 factors; explicit-rating objective, 25 epochs.'),
    ('Content-proxy (GBM)','Rating regressor on 15 user/item profile features; no product content.'),
    ('Attentive neural (DL)','64-dimensional embeddings; 20-item history; next-item and rating objectives; 6 epochs.'),
    ('Hybrid LTR (GBM)','Pointwise interaction classifier over 22 features; scores rerank candidates.')
],columns=['Model','Implementation']),'Seven evaluated approaches; the content proxy is not a true content-based model.',widths=[1.8,4.7])
rep.p('Base models score the full core catalogue. GBMs rerank the union of top-50 candidates from popularity, '
      f"kNN, MF, and attention. Candidate recall is {pct(R['test_candidates']['candidate_recall'])} of warm test ratings. "
      'The hybrid uses a pointwise classification loss rather than a pairwise or listwise loss. Unobserved '
      'candidates receive zero training labels, an exposure-sensitive assumption. GBM early stopping uses a '
      'seeded row holdout within validation, not a separate temporal tuning period.')
rep.h('4.1 Rating error',2)
table(acc[['model','RMSE','RMSE_ci_low','RMSE_ci_high','MAE']],'Interaction-weighted rating accuracy; RMSE intervals resample whole users.',
      rename={'model':'Model','RMSE_ci_low':'95% CI low','RMSE_ci_high':'95% CI high'})
best=acc.loc[acc.RMSE.idxmin()]
rep.p(f"The lowest observed RMSE is {best.RMSE:.3f} for {best.model}. Accuracy concerns observed warm pairs. "
      'The hybrid has no star-prediction head, and the global mean supplies the non-personalised star baseline.')
a=pd.DataFrame(R['accuracy_tests'])
table(a[['model','mean_diff','diff_ci_low','diff_ci_high','t_p_holm','wilcoxon_p_holm']],
      'Paired per-user MSE against the bias baseline; positive differences mean worse error.',
      rename={'model':'Model','mean_diff':'MSE difference','diff_ci_low':'95% CI low','diff_ci_high':'95% CI high',
              't_p_holm':'t p (Holm)','wilcoxon_p_holm':'Wilcoxon p (Holm)'},fmt={'t p (Holm)':fp,'Wilcoxon p (Holm)':fp})
rep.p('Cluster-bootstrap intervals preserve each user\'s repeated ratings. Paired error tests compare per-user '
      'mean squared errors with equal user weight; headline RMSE weights ratings equally. These are different estimands.')
rep.h('4.2 Ranking targets',2)
rep.p('The main relevance target is any later-rated product, including low ratings. Precision@K is hits/K; '
      'Recall@K is hits divided by the relevant-item count; binary NDCG discounts hits by log2(rank+1). AP@K '
      'sums precision at hit positions and divides by min(K, relevant items); MAP averages AP across users. '
      'The discounted-gain formulation follows Järvelin and Kekäläinen (2002), with binary relevance here. '
      'Hit@K indicates at least one overlap. Scores are user means at K = 5, 10, and 20. Positive-only sensitivity '
      'uses stars >=4 and the common cohort with at least one positive test rating.')
cols=['model','precision','recall','ndcg','map','hit']
rank_names={'model':'Model','precision':'Precision','recall':'Recall','ndcg':'NDCG','map':'MAP','hit':'Hit rate'}
table(rank[rank.K==10][cols],'Logged-interaction ranking at K = 10.',rename=rank_names)
fig('03_ranking_ci','NDCG@10 with 95% user-bootstrap intervals, and Recall@K.')
positive=pd.DataFrame(R['positive_ranking'])
table(positive[positive.K==10][cols],'Positive-only ranking at K = 10; identical positive-user cohort across models.',rename=rank_names)
rep.p('Historical item recovery may favour previously exposed products. Unobserved recommendations count as misses '
      'even if they could be useful. These metrics measure logged-item recovery, not complete preference accuracy.')
rep.h('4.3 Hypothesis testing',2)
om=R['omnibus']['ndcg@10']
rep.p(f"Friedman chi-square = {om['friedman_chi2']:.2f} (p {fp(om['friedman_p'])}). Repeated-measures ANOVA gives "
      f"F({om['rm_anova_df1']}, {om['rm_anova_df2']}) = {om['rm_anova_F']:.2f}, Greenhouse-Geisser epsilon "
      f"{om['rm_anova_gg_epsilon']:.3f}, corrected p {fp(om['rm_anova_p_greenhouse_geisser'])}, and partial eta squared "
      f"{om['partial_eta_sq']:.4f}. Paired t-tests target mean differences. Wilcoxon signed ranks targets a location "
      'shift under symmetry of paired differences. Zero inflation and shared products limit ideal assumptions. '
      'Holm correction applies within each stated family (Holm, 1979); CSVs also include Benjamini-Hochberg adjustments. '
      'Reference-comparison significance flags require both corrected tests; all-pairs flags use Wilcoxon alone.')
for key,label in [('tests_vs_control','popularity'),('tests_vs_hybrid','hybrid')]:
    t=pd.DataFrame(R[key])
    table(t[['model','mean_diff','diff_ci_low','diff_ci_high','cohens_dz','t_p_holm','wilcoxon_p_holm']],
          f'NDCG@10 versus {label}; difference = model minus reference; pointwise intervals.',
          rename={'model':'Model','mean_diff':'Difference','diff_ci_low':'95% CI low','diff_ci_high':'95% CI high',
                  'cohens_dz':'d_z','t_p_holm':'t p (Holm)','wilcoxon_p_holm':'Wilcoxon p (Holm)'},
          fmt={'t p (Holm)':fp,'Wilcoxon p (Holm)':fp})
fig('03_pairwise_tests','Holm-adjusted all-pairs Wilcoxon evidence on NDCG@10.',5.4)
rep.p('The 2,000-resample user bootstrap conditions on this model and time split. Intervals are not simultaneous '
      'and do not capture training-seed or temporal variation. Large p-values do not establish equivalence; '
      'small p-values do not establish commercial importance.')
rep.h('4.4 Diversity, novelty, and exposure',2)
table(ba[['model','catalog_coverage','gini_exposure','novelty','ild','mean_pop','long_tail_share']],
      'Top-10 catalogue exposure and list characteristics.',
      rename={'model':'Model','catalog_coverage':'Coverage','gini_exposure':'Gini','novelty':'Novelty (bits)',
              'ild':'ILD','mean_pop':'Mean popularity','long_tail_share':'Long-tail share'})
rep.p('Coverage counts core items in any top-10 list. Exposure Gini includes zero-exposure items. Novelty is '
      'mean -log2 of Laplace-smoothed pre-test frequency; ILD is one minus mean pairwise co-rating cosine. '
      'The long tail is the bottom 80% of core items by pre-test count, with item-index tie breaking. These '
      'measure behavioural rather than semantic diversity. Exposure slots are not rank-weighted. Popularity '
      'lists can differ across users after seen-item masking. The observed-rating reference weights interactions; '
      'recommendation summaries weight users equally. Their popularity ratio is descriptive, not an exposure-adjusted demand estimate.')
fig('08_tradeoff','Logged-interaction NDCG@10 against novelty.',5.1)
rep.h('4.5 Business proxies',2)
biz=pd.DataFrame(R['business'])
table(biz[['model','engagement_proxy_hit@10','satisfied_conversion_proxy','negative_exposure_rate','satisfied_conversions_per_1000_users']],
      'Offline rating overlaps; positive means a later rating >=4, negative <=2.',
      rename={'model':'Model','engagement_proxy_hit@10':'Any overlap','satisfied_conversion_proxy':'Positive overlap',
              'negative_exposure_rate':'Negative overlap','satisfied_conversions_per_1000_users':'Positive users / 1,000'})
rep.p('Legacy CSV fields use engagement/conversion proxy names. These are rating overlaps, not CTR or purchases. '
      'CTR requires clicks and impressions; conversion needs a defined order event and denominator; revenue needs '
      'transaction values. None is measurable here. Applying assumed order values to rating overlaps would not yield defensible revenue lift.')
rep.h('5. A/B framework and historical exercise (Step 4)')
rep.h('5.1 What was executed',2)
rep.p('Users with warm test ratings are partitioned into popularity and hybrid analysis arms with seed 42 and '
      'an approximately equal split within six activity-by-rating-tendency strata. Covariates precede test. '
      'No user received either list. Selecting the active test cohort uses future activity, so this is an offline '
      'framework exercise, not a live trial or unbiased counterfactual replay. Exposure propensities are unavailable. '
      'No timestamped preregistration supports a claim that the design preceded outcome inspection.')
rep.p('Hit@10 is designated primary; positive overlap, NDCG@10, and Recall@10 form one Holm-adjusted secondary '
      'family. Negative overlap, novelty, and long-tail share are exploratory guardrails. Proportions use pooled '
      'chi-square tests with Fisher sensitivity. Continuous outcomes use Welch t-tests with Mann-Whitney '
      'sensitivity. The pooled tests do not explicitly adjust for the allocation strata.')
d=R['ab_design']
rep.p(f"Arm sizes are {d['srm']['n_control']:,} and {d['srm']['n_treatment']:,}; nominal SRM p = {d['srm']['p']:.3f}. "
      'Near balance is imposed by the allocation algorithm, making this check largely mechanical. Non-significant '
      'covariate tests do not prove balance. A live trial should monitor enrolment, delivery, attrition, and '
      'standardised covariate differences as well as arm counts.')
rep.h('5.2 Power and duration',2)
pw=pd.DataFrame(R['power']['table'])
table(pw,f"Illustrative users per arm, alpha .05, power .80; validation Hit@10 baseline {pct(R['power']['baseline_hit_rate_validation'],2)}.",
      rename={'relative_lift':'Relative lift','required_users_per_arm':'Users per arm','required_weeks_at_observed_traffic':'Illustrative weeks'},
      fmt={'Relative lift':pct,'Users per arm':lambda x:f'{int(x):,}','Illustrative weeks':lambda x:f'{x:.1f}'})
rep.p(f"At the available sample size, the planning MDE is {100*d['mde_abs']:.2f} percentage points ({d['mde_rel']:.0%} relative). "
      'The normal approximation assumes equally sized independent arms. Weeks extrapolate historical unique warm '
      'users as if they were stable new-user accrual; this is not a deployment schedule. A live purchase experiment '
      'requires a purchase baseline and a fixed follow-up horizon. Longer observation can alter the event rate '
      'and is not interchangeable with enrolling more users.')
rep.h('5.3 Results and reliability',2)
abrows=[('Primary','Any overlap',prim['rate_control'],prim['rate_treatment'],prim['abs_diff'],prim['diff_ci_low'],prim['diff_ci_high'],prim['p_chi2'])]
for label,results in [('Secondary',AB['secondary']),('Guardrail',AB['guardrails'])]:
    for key,v in results.items():
        p=v.get('p_holm',v.get('p_chi2',v.get('p_welch')))
        abrows.append((label,key,v.get('rate_control',v.get('mean_control')),v.get('rate_treatment',v.get('mean_treatment')),
                       v['abs_diff'],v['diff_ci_low'],v['diff_ci_high'],p))
table(pd.DataFrame(abrows,columns=['Role','Outcome','Control','Hybrid','Difference','95% CI low','95% CI high','p']),
      'Historical arm differences, native metric units; secondary p-values Holm-adjusted. No causal interpretation.',fmt={'p':fp})
rep.p(f"Any-overlap rates are {pct(prim['rate_control'],2)} and {pct(prim['rate_treatment'],2)}, a difference of "
      f"{100*prim['abs_diff']:.2f} percentage points (95% Newcombe CI {100*prim['diff_ci_low']:.2f} to "
      f"{100*prim['diff_ci_high']:.2f}; Fisher p {fp(prim['p_fisher'])}). These intervals describe offline scores, "
      'not changes caused by recommendations. Non-rejection of negative-outcome differences does not prove absence of harm.')
aa=R['aa_test']
rep.p(f"Across {aa['n_simulations']:,} A/A partitions of fixed popularity outcomes, the .05 test rejects "
      f"{pct(aa['false_positive_rate'])} of the time (Monte Carlo Wilson 95% CI {pct(aa['false_positive_ci_low'])} to "
      f"{pct(aa['false_positive_ci_high'])}; binomial calibration p {fp(aa['calibration_p'])}). This checks one "
      'cohort and outcome distribution. A continuous-uniform KS test is not a general calibration criterion for discrete p-values.')
fig('04_ab_weekly','Weekly overlap among users rating that week, with cumulative nominal p-values. The final week is partial.')
rep.p('Weekly cohorts change and users may recur. These summaries are not independent replications or measurements '
      'of novelty effects. Stopping at the first nominal .05 crossing would not preserve the error rate.')
table(pd.DataFrame(R['ab_hte'])[['activity_tercile','n_control','n_treatment','rate_control','rate_treatment','abs_diff','p_holm']],
      'Exploratory activity-group arm differences. Subgroup significance alone does not establish heterogeneity.',
      rename={'activity_tercile':'Activity','n_control':'Control n','n_treatment':'Hybrid n','rate_control':'Control rate',
              'rate_treatment':'Hybrid rate','abs_diff':'Difference','p_holm':'p (Holm)'},fmt={'p (Holm)':fp})
rep.h('5.4 Live experiment specification',2)
rep.p('Enrol users before outcomes and persist assignment across sessions. Predefine one primary outcome, '
      'such as purchase within a fixed follow-up period, and calculate power from its actual baseline and minimum '
      'useful effect. Log eligibility, assignment, impressions, clicks, orders, returns, and dates. Analyse all '
      'enrolled users by assigned arm, including those who never return. Cover complete weekly cycles and '
      'outcome maturation, use a fixed horizon or valid sequential method, and set guardrail thresholds before '
      'launch. Use a stratification-adjusted analysis with confidence intervals for a rollout decision.')
rep.h('6. User feedback and qualitative research design (Step 5)')
rep.p('No surveys, interviews, or open-text responses were collected. Behavioural summaries below cannot substitute '
      'for completed qualitative research; Appendix A gives the collection and analysis plan.')
feedback=pd.DataFrame(R['explicit_feedback']['by_model'])
table(feedback[['model','rated_recommendations','thumbs_up_share','neutral_share','thumbs_down_share','mean_stars']],
      'Star distributions for recommended products with observed later ratings.',
      rename={'model':'Model','rated_recommendations':'Rated overlaps','thumbs_up_share':'4-5 stars','neutral_share':'3 stars',
              'thumbs_down_share':'1-2 stars','mean_stars':'Mean stars'})
rep.p('These distributions concern selected products and reviewers. Comparison with all test ratings is '
      'descriptive, without selection adjustment or a satisfaction-equivalence test. Because the interface was '
      'never shown, claims that users trusted, liked, or acted on its recommendations would be unsupported.')
st=R['stream']
rep.p(f"The cleaned data contains {st['sessions(user-days)']:,} rating user-days, averaging {st['mean_ratings_per_session']:.2f} "
      f"ratings each; {pct(st['share_multi_item_sessions'])} contain multiple ratings. {pct(st['share_users_single_session'])} "
      f"of reviewers appear on only one rating day. The median observed inter-rating gap is "
      f"{st['median_days_between_ratings_returning_users']:.0f} days. These are rating records, not browsing "
      'sessions, return visits, or retention measures. Gaps include zero-day ties.')
pr=pd.DataFrame(R['personas']['profiles'])
table(pr[['persona','persona_name','share','user_n_ratings','user_mean_rating','user_rating_std']],
      f"Behavioural clusters: k = {R['personas']['k']}, chosen from 3-6 by silhouette; activity counts are medians.",
      rename={'persona':'Cluster','persona_name':'Descriptive label','share':'Share','user_n_ratings':'Ratings',
              'user_mean_rating':'Mean stars','user_rating_std':'Star SD'},fmt={'Share':pct})
rep.p('K-means uses six standardised pre-test profile features, with log transforms for counts, tenure, and '
      'inactivity. Labels describe behaviour rather than validated customer personas. Clustering only the warm '
      'cohort excludes much of the population facing cold start.')
fig('05_user_journey','Ranking by pre-test rating-count stage; a cross-sectional lifecycle proxy.')
rep.p('Rating-count stages do not reconstruct discovery, checkout, delivery, or aftercare. A full journey study '
      'would join exposure and order events to interview accounts. The proposed guide asks where recommendations '
      'helped, confused, or narrowed discovery; no such themes are claimed as observed findings.')
rep.h('7. Cases and failures (Step 6)')
rep.p('Cases use explicit selection rules rather than representative sampling. Users are hashed and products '
      'identified by public ASIN. A hybrid score is an uncalibrated classifier output for the candidate pool, '
      'not a verified purchase or interaction probability. Full pre-test histories and top-10 slates, including '
      'observed test ratings and component ranks, are exported as case_history_*.csv and case_top10_*.csv in reports/results/.')
titles={'A_success':'A. Positive outcome','B_failure':'B. One-star outcome','C_edge_short_history':'C. Short-history edge case','D_controversial':'D. Rating dispersion'}
for key,c in R['case_studies'].items():
    rep.h(titles.get(key,key),2)
    h='; '.join(f"{v['date']}: {v['product']} ({v['stars']} stars)" for v in c['history_tail'])
    outcome='no test rating' if c['outcome_stars'] is None else f"a later {c['outcome_stars']}-star rating"
    rep.p(f"User {c['user']} has {c['n_history']} prior ratings, averaging {c['history_mean_stars']:.2f} stars. "
          f"Recent history: {h}. The hybrid places {c['recommended_product']} at position {c['hybrid_rank']} "
          f"with score {c['hybrid_probability']:.3f}. The kNN, attention, and popularity ranks are "
          f"{c['knn_rank']}, {c['deep_rank']}, and {c['pop_rank']}; {c['n_sources']} sources retrieve it. "
          f"The item has {c['item_train_ratings']} prior ratings, shrunk mean {c['item_mean_rating']:.2f}, "
          f"and SD {c['item_rating_std']:.2f}. Outcome: {outcome}.")
    if key=='A_success':
        rep.p('Selected as the highest-scored top-10 item later rated >=4. This illustrates a positive outcome; it does not estimate an average success rate.')
        fig('07_shap_force_case_A','SHAP for the positive case, in model log-odds.',6.4)
    elif key=='B_failure':
        rep.p('Selected as the highest-scored top-10 item later rated one star. Co-rating and sequence signals can '
              'recover an interaction without predicting enjoyment. Recent dissatisfaction is a feature hypothesis, not a demonstrated cause.')
        fig('07_shap_force_case_B','SHAP for the selected one-star case.',6.4)
    elif key=='C_edge_short_history':
        rep.p('Selected as the shortest history among top-10 overlaps for a user distinct from Cases A and B, '
              'breaking ties by score. This edge case is inside the warm cohort, not a genuinely unseen user.')
    else:
        rep.p('Selected by greatest prior star SD among recommended items with more than 30 prior ratings. Dispersion suggests disagreement, not verified controversy or harm.')
    shap_key={'A_success':'case_A_shap','B_failure':'case_B_shap'}.get(key)
    if shap_key and R.get(shap_key):
        rep.p('Largest SHAP contributions (log-odds): '+', '.join(
            f'{name} {value:+.3f}' for name,value in list(R[shap_key].items())[:5])+'.')
pb=fm['popularity_bias']; bub=fm['filter_bubble']; cat=fm['catastrophic']; sy=fm['system_errors']
errors=sum(sum(x.values()) for x in sy['list_integrity'].values())+sum(sy['non_finite_scores_sample500'].values())
table(pd.DataFrame([
    ('Outside user core',pct(S['test_share_cold_user_rows'])+' of test ratings','Personalisation not evaluated.'),
    ('Outside item core',pct(S['test_share_cold_item_rows'])+' of test ratings','Outside the model catalogue.'),
    ('Popularity concentration',f"Hybrid popularity / observed test mean = {pb[HYB]['ratio_vs_consumed']:.2f}",'Exposure indicator, not thresholded failure incidence.'),
    ('History narrowness',f"Hybrid similarity {bub[HYB]:.3f}; observed next items {bub['actual_next_items_similarity_to_history']:.3f}",'Snapshot similarity, not a longitudinal filter bubble.'),
    ('Temporal drift',f"Popularity Spearman {fm['temporal_drift']['spearman_item_pop_train_vs_test']:.3f}",'Distribution shift, not an error frequency.'),
    ('One-star overlap',pct(cat[HYB],2)+' of evaluated hybrid users','Adverse-rating proxy; trust and money costs unknown.'),
    ('No-model overlap',pct(cat['share_users_missed_by_every_model'])+' of warm users','No top-10 overlap from any compared model.'),
    ('List/score integrity',f'{errors} detected violations','All-user lists; raw-score checks sampled on 500 users.')
],columns=['Failure or risk','Observed measure','Interpretation']),'Failure taxonomy; measures use distinct denominators.',widths=[1.4,2.1,3])
rep.p('Outside-core coverage is the clearest operational gap. Concentration and narrowness warrant monitoring, '
      'but their trust, revenue, and long-term impact are unmeasured. One-star overlap is not a verified '
      'catastrophic failure. Integrity checks do not test latency, outages, stock, or prohibited products. '
      'Rating-range checks follow clipping and cannot establish that raw predictions were in range.')
rep.h('8. Interpretability and fairness (Step 7)')
rep.h('8.1 SHAP and LIME',2)
fig('07_shap_summary','SHAP contributions for hybrid candidates, in model log-odds.',5.8)
top=list(R['shap_importance'].items())[:5]
rep.p('The leading mean absolute SHAP contributions are '+', '.join(f'{k} ({v:.3f})' for k,v in top)+'. '
      'Tree SHAP decomposes a model score relative to an explainer baseline (Lundberg & Lee, 2017). The summary '
      'uses an outcome-enriched sample: up to the first 1,000 positive candidates and 3,000 sampled unobserved '
      'candidates. It is not prevalence-weighted global importance. Correlated ranks, scores, and source counts '
      'share information; their attribution is not causal.')
fig('07_shap_dependence','SHAP dependence for the leading feature.',4.8)
fig('07_lime_case_A','LIME local surrogate for Case A.',5.5)
ag=R['shap_lime_agreement']
rep.p(f"LIME perturbs inputs to fit a local surrogate (Ribeiro et al., 2016). Across 30 sampled positive candidates, "
      f"top-five feature overlap with SHAP averages {pct(ag['mean_top5_overlap'])}, with rank correlation "
      f"{ag['mean_spearman']:.3f}. SHAP explains raw log-odds; LIME approximates class probabilities. Independent "
      'perturbations can create implausible rank/score combinations. Agreement does not establish fidelity, '
      'repeated-seed stability, or user trust.')
rep.h('8.2 Permutation and ablation',2)
fig('07_permutation_importance','Average-precision loss after feature permutation, five repeats.',5.5)
rep.p('Permutation importance uses a positive-enriched test-candidate subset. Average precision depends on that '
      'class mixture and does not directly measure user NDCG. Shuffling correlated features can understate '
      'shared information and generate unrealistic inputs.')
abl=pd.DataFrame(R['ablation']['rows'])
table(abl[['removed_group','ndcg@10','delta_vs_full','diff_ci_low','diff_ci_high','p_holm']],
      'Feature ablation with retrieval and source counts fixed; pointwise user-bootstrap intervals.',
      rename={'removed_group':'Removed group','ndcg@10':'NDCG@10','delta_vs_full':'Difference','diff_ci_low':'95% CI low',
              'diff_ci_high':'95% CI high','p_holm':'p (Holm)'},fmt={'p (Holm)':fp})
rep.p('Dropping deep score/rank features leaves deep-generated candidates and information in n_sources. It cannot '
      'justify removing the deep generator or claiming an equivalent cheaper pipeline. That requires candidate '
      'regeneration, updated source counts, and a prespecified non-inferiority margin on fresh evidence.')
rep.h('8.3 Response curves, attention, and embeddings',2)
fig('07_pdp','Partial dependence for the leading features; response scale is indicated on each axis.')
rep.p('Partial dependence averages model responses over the same enriched candidate sample as a feature varies. Correlated rank/score features can '
      'produce combinations outside observed support (scikit-learn developers, n.d.). These curves describe '
      'the fitted model rather than causal effects. Direct prediction averaging includes the GBM baseline '
      'term; tree recursion would omit that term in this implementation.')
fig('07_attention','Attention across recent history positions, with user means.')
att=R['attention']
rep.p(f"For {att['n_users']} users with at least 20 history items, the last five positions receive "
      f"{pct(att['mean_weight_last5'])} of attention, compared with 25% under uniform weighting. These are internal "
      'weights, not validated contributions to an individual recommendation. Attention alone is insufficient '
      'evidence of faithful explanation (Jain & Wallace, 2019); within-day sequence order is also unknown.')
fig('07_tsne_embeddings','t-SNE for 3,000 frequent-item embeddings; colour indicates prior popularity.')
e=R['embedding_popularity_corr']
rep.p(f"Embedding-norm/log-popularity correlations are {e['mf_norm_vs_logpop_spearman']:.3f} for MF and "
      f"{e['dl_norm_vs_logpop_spearman']:.3f} for attention. Low norm correlation does not exclude popularity in "
      'other directions. The t-SNE view (van der Maaten & Hinton, 2008) is exploratory; apparent clusters '
      'are not verified product categories.')
rep.h('8.4 Behavioural disparities and exposure',2)
fair=pd.DataFrame(R['fairness_users']); selected=fair[fair.model.isin([POP,KNN,DL,HYB])].copy()
def group_means(row):
    return '; '.join(f'{k[5:-1]} {v:.4f}' for k,v in row.items() if k.startswith('ndcg[') and v is not None and pd.notna(v))
selected['Group NDCG']=selected.apply(group_means,axis=1)
table(selected[['attribute','model','Group NDCG','max_min_ratio','kruskal_p_holm']],
      'Behavioural disparities; Holm adjustment across all 21 attribute-by-model tests.',
      rename={'attribute':'Attribute','model':'Model','max_min_ratio':'Max/min','kruskal_p_holm':'p (Holm)'},fmt={'p (Holm)':fp})
rep.p('Activity, rating tendency, and tenure are behavioural groups, not demographic groups. Kruskal-Wallis '
      'compares distributions; unequal activity and relevant-item counts can partly explain differences. '
      'Non-rejection does not certify fairness. Protected-group and intersectional performance are unmeasured.')
fig('07_exposure_fairness','Recommendation exposure by prior-popularity decile against held-out rated-item shares.')
rep.p('Observed ratings already reflect unknown historical exposure. Popularity deciles do not identify sellers, '
      'so this concentration analysis cannot establish seller or demographic fairness. A marketplace audit needs '
      'provider identity, availability, eligibility, and an explicit exposure objective.')
rep.h('9. Interpretation and recommendations (Step 8)')
rep.h('9.1 Final insights',2)
for p in N.FINAL_INSIGHTS: rep.p(p)
rep.h('9.2 Tradeoffs and next actions',2)
b=ba.set_index('model')
rep.p(f"The hybrid improves logged-interaction NDCG@10 from {r10.loc[KNN,'ndcg']:.4f} for kNN to "
      f"{r10.loc[HYB,'ndcg']:.4f}, while catalogue coverage changes from {pct(b.loc[KNN,'catalog_coverage'])} "
      f"to {pct(b.loc[HYB,'catalog_coverage'])} and exposure Gini from {b.loc[KNN,'gini_exposure']:.3f} "
      f"to {b.loc[HYB,'gini_exposure']:.3f}. These results make exposure concentration a concrete trade-off. "
      'Item-kNN offers directly inspectable neighbours; the hybrid needs an additional attribution layer. '
      'Neither structure by itself establishes that customers understand the explanation. Training timings '
      'are available in results.json, while serving latency and operational cost remain unmeasured.')
rep.p('Explanations create testable product ideas. Proposed wording should refer to recorded ratings or similar '
      'reviewer histories; the data does not support claims that customers bought a product. A user study '
      'should compare comprehension, task performance, calibrated trust, and feedback use with and without explanations.')
rep.numbered(N.RECOMMENDATIONS)
table(pd.DataFrame([
    ('Product leadership','Choose one online metric and minimum useful effect; fund live testing and cold-start coverage.'),
    ('Data science / engineering','Repeat time splits; test generator removal, authentic content, and serving latency.'),
    ('UX research','Collect consented responses; validate segment labels and explanation comprehension.'),
    ('Marketplace teams','Define provider exposure goals; test exploration and reranking with relevance guardrails.'),
    ('Trust / governance','Audit eligibility and screening; assess protected groups with suitable consented data.')
],columns=['Stakeholder','Next action']),'Stakeholder actions supported by this evidence.',widths=[1.7,4.8])
rep.p('No monetary benefit is estimated. A future business analysis should compare observed revenue per enrolled '
      'user across arms, account for returns and margin, and subtract incremental costs. Offline rating-overlap '
      'differences cannot be treated as incremental conversions.')
rep.h('10. Limitations and requirement audit')
rep.bullets([
    'The dataset ends in 2014. One product domain, one time split, and one seed limit generalisation; current shopping behaviour is not established.',
    'Core filtering excludes most ratings. Existing low-activity entities and genuinely new entities are combined in outside-core counts.',
    'Ratings are selective and missing not at random; exposure propensities are unknown. Full-catalogue scoring within the core does not remove logging bias.',
    'Default settings and internal row-based early stopping leave tuning uncertainty. Shared products may introduce dependence beyond the user clusters.',
    'Case, ablation, and importance analyses inspect test outcomes. Any resulting model revisions need a fresh holdout for confirmatory evaluation.',
    'The Research Project Rubric was not supplied. This audit maps the provided instructions and does not establish a rubric score.'
])
audit=pd.DataFrame([
    ('1. Collection','Partial','Real ratings, IDs, dates; no clicks, orders, rich metadata, or demographics.'),
    ('2. Preprocessing','Implemented with limits','Training-fitted screen, time split, normalisation demonstration, and core/cold-start quantification; no deployed cold-start solution.'),
    ('3. Models / metrics','Partial','CF, deep, hybrid, rating/ranking/diversity metrics and tests; content is a profile proxy; live business metrics absent.'),
    ('4. A/B testing','Design + offline exercise','Assignment, power, and statistical code executed on historical scores; no user-facing experiment.'),
    ('5. Qualitative','Primary research designed','Behavioural summaries executed; surveys, 20-30 interviews, thematic and text sentiment analyses not collected or completed.'),
    ('6. Cases / failures','Implemented with proxy limits','Rule-selected cases and quantified indicators; catastrophic, trust, and financial impacts unverified.'),
    ('7. Interpretability','Implemented with gaps','SHAP, LIME, permutation, feature ablation, PDP, attention, t-SNE, and exposure audit; demographic fairness and user effectiveness unmeasured.'),
    ('8. Reporting','Available evidence documented','Results, uncertainty, limitations, recommendations, and reproduction provided; rubric alignment unverified.')
],columns=['Assignment step','Status','Evidence or outstanding requirement'])
table(audit,'Requirement audit. A plan is not counted as completed empirical research.',widths=[1.1,1.6,3.8])
audit.to_csv(RES/'assignment_requirement_audit.csv',index=False)
rep.h('11. Conclusion')
for p in N.CONCLUSION: rep.p(p)
rep.h('References')
refs=[
    'Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65-70.',
    'Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. ACM Transactions on Information Systems, 20(4), 422-446. https://doi.org/10.1145/582415.582418',
    'Jain, S., & Wallace, B. C. (2019). Attention is not explanation. NAACL-HLT, 3543-3556. https://aclanthology.org/N19-1357/',
    'Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 30. https://arxiv.org/abs/1705.07874',
    'McAuley, J. (n.d.). Amazon product data. University of California, San Diego. https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html',
    'Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. KDD. https://arxiv.org/abs/1602.04938',
    'scikit-learn developers. (n.d.). Partial dependence and individual conditional expectation plots. https://scikit-learn.org/stable/modules/partial_dependence.html',
    'skillsmuggler. (n.d.). Amazon ratings (Beauty products) [Data set]. Kaggle. https://www.kaggle.com/datasets/skillsmuggler/amazon-ratings',
    'Braun, V., & Clarke, V. (n.d.). Frequently asked questions. Thematic Analysis. https://www.thematicanalysis.net/faqs/',
    'van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. Journal of Machine Learning Research, 9(86), 2579-2605. https://www.jmlr.org/papers/v9/vandermaaten08a.html'
]
for ref in refs:
    p=doc.add_paragraph(ref); p.paragraph_format.left_indent=Pt(18); p.paragraph_format.first_line_indent=Pt(-18)
    for run in p.runs: run.font.size=Pt(9.5)
rep.page_break()
add_instruments(rep,R['personas']['profiles'])
rep.h('Appendix B. Reproduction and artifacts')
rep.p('Install requirements.txt; run python -m pytest -q tests; generate with python scripts/build_notebook.py; '
      'execute with python scripts/execute_notebook.py; then run python scripts/add_narrative_to_notebook.py '
      'and python scripts/build_report.py. RECSYS_SMOKE=1 runs only a diagnostic subset. Data and model caches '
      'are excluded from version control. Cache keys hash training user, item, rating, and time values plus '
      'model source and fit settings.')
rep.p(f"Recorded analysis runtime: {R['runtime_minutes']:.1f} minutes; cache reuse changes runtime. Seed 42 controls "
      'the recorded random processes, without guaranteeing software- or hardware-independent results. '
      'Package versions and provenance are recorded in results.json. Rebuild narrative and report after any new evaluation.')
rep.h('Appendix C. Supplementary ranking and comparisons')
for k in (5,20): table(rank[rank.K==k][cols],f'Logged-interaction ranking at K = {k}.',rename=rank_names)
table(pairs[['model_a','model_b','mean_diff','wilcoxon_p','p_holm']],'All-pairs Wilcoxon comparisons on NDCG@10.',
      rename={'model_a':'Model A','model_b':'Model B','mean_diff':'Difference (A-B)','wilcoxon_p':'Raw p','p_holm':'p (Holm)'},fmt={'Raw p':fp,'p (Holm)':fp})
rep.save(ROOT/'reports/Case_Study_Part2_Report.docx')
print(f'Rebuilt reviewed report: {rep.fig_n} figures; {rep.tab_n} tables.')
