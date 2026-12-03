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
import research_design as D
from assignment_audit import COLUMNS as AUDIT_COLUMNS, CRITERIA
from docx_helpers import BLACK, REPORT_TITLE, Report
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
rep.p(REPORT_TITLE,size=23,align=WD_ALIGN_PARAGRAPH.CENTER)
rep.p('E-commerce Product Recommendation System: Amazon Beauty Ratings',size=14,align=WD_ALIGN_PARAGRAPH.CENTER)
doc.add_paragraph()
rep.p(f'**{N.AUTHOR}**',size=16,align=WD_ALIGN_PARAGRAPH.CENTER)
rep.p(f'**{N.AFFILIATION}**',size=12,align=WD_ALIGN_PARAGRAPH.CENTER)
rep.p('December 1, 2026',size=11,align=WD_ALIGN_PARAGRAPH.CENTER)
rep.p('Companion analysis: notebooks/Case_Study_Part2_Evaluation.ipynb',size=9,color=BLACK,align=WD_ALIGN_PARAGRAPH.CENTER)
rep.page_break()
rep.h('Abstract')
rep.p(f"Seven recommenders were compared on {R['raw']['rows']:,} Amazon Beauty ratings, holding out later dates for evaluation. "
      f"The hybrid reached NDCG@10 of {r10.loc[HYB,'ndcg']:.4f}, against {r10.loc[POP,'ndcg']:.4f} for popularity; "
      'the bias baseline had the lowest rating error. Paired comparisons and bootstrap intervals quantify those '
      f"differences for the evaluated users. Coverage is a substantial limit: just {pct(S['test_share_fully_warm_rows'])} "
      'of test ratings involve users and products retained in the training core. Exposure analysis reveals '
      'concentration on popular items, while the case studies show how strong interaction signals can accompany '
      'a poor rating. SHAP, LIME, and ablation help inspect the model scores. The historical arm comparison '
      'uses existing ratings; no lists were delivered to users. Purchases, interface satisfaction, demographic '
      'fairness, and revenue effects need evidence beyond this file.')
rep.h('Contents')
rep.numbered(['Introduction','Data collection','Preprocessing and evaluation protocol','Models and quantitative results',
              'A/B framework and historical exercise','User feedback and qualitative research design','Cases and failures',
              'Interpretability and fairness','Interpretation and recommendations','Limitations and requirement audit',
              'Conclusion','References'])
rep.page_break()
rep.h('1. Introduction')
for p in N.INTRODUCTION: rep.p(p)
rep.h('1.1 Research objectives',2)
rep.numbered(D.RESEARCH_OBJECTIVES)
rep.p('The assignment combines an offline benchmark with live experimentation and participant research. '
      'This submission completes the analyses supported by the local ratings file and provides designs for '
      'the remaining work. Section 10 identifies the outstanding empirical requirements; a proposed method '
      'is not evidence that a study was conducted.')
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
availability=pd.read_csv(RES/'data_availability.csv')
availability.loc[availability['Signal'].eq('Survey / interview / open-ended text'),'Handling in this study'] = (
    'Qualitative fieldwork not conducted; no responses available')
table(availability,'Availability of requested signals.',widths=[1.8,1.5,3.2])
rep.p('Most ratings sit near the top of the scale, while many reviewers appear only once. A model must learn '
      'from this uneven record. The file captures expressed opinions; it gives no impression, click, or order '
      'against which to judge a shopping decision.')
rep.h('2.1 Completing the collection requirement',2)
rep.p(D.DATA_COLLECTION_PLAN)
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
rep.p('An entity outside the core may be new, or it may have appeared earlier without enough activity to survive '
      'filtering. The cold-start counts combine both situations. Their denominator is recorded ratings, so '
      'they cannot describe the share of site visitors who are new. Calendar cutoffs would need to be fixed '
      'before a prospective test. Daily timestamps also leave the order of actions within a day unresolved.')
rep.h('3.4 Cold-start handling',2)
cold=fm['cold_start_user']
rep.p(f"A separate popularity fallback recovers at least one later-rated item for "
      f"{pct(cold['popularity_fallback_hit@10'],2)} of {cold['n_cold_users']:,} users outside the fixed training core. "
      'It uses a common top-10 list and is evaluated separately from the warm-user ranking tables. Some of '
      'these reviewers have earlier ratings despite being outside the core, so this is not a pure unseen-user '
      'benchmark. The fallback does not solve the missing-item problem: products outside the catalogue cannot '
      'be retrieved by these models.')
rep.p('For deployment, start users without usable history with eligible popular items and voluntary preference '
      'questions. Use genuine product content to retrieve new items, then evaluate users and items with zero '
      'history separately from those removed by filtering. These extensions remain unimplemented; their '
      'performance is not established by the warm benchmark.')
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
rep.p('A true content-based arm remains missing. One proposed implementation represents product descriptions '
      'and categories with TF-IDF, forms a user profile from earlier positively rated items, and ranks by cosine '
      'similarity. Its vocabulary and user profiles must be fitted before the relevant cutoff, with product '
      'metadata limited to versions available at prediction time. No text features or content-model results '
      'are invented for the current file.')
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
rep.p('The bootstrap resamples a user\'s ratings together. For the paired tests, each user contributes one mean '
      'squared error; for headline RMSE, each rating contributes equally. Prolific reviewers consequently '
      'carry more weight in RMSE than in the paired error comparison.')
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
rep.p('These intervals come from 2,000 user resamples with the fitted models and dates held fixed. They describe '
      'one comparison at a time and omit variation from other seeds or time windows. An inconclusive test '
      'leaves a difference unresolved; a significant result still needs a practical effect-size judgment.')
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
rep.p('Some CSV fields retain engagement and conversion proxy names. Their values count overlaps with later '
      'ratings. Actual CTR would require impressions and clicks, and purchase conversion would require orders '
      'and an eligible denominator. Transaction values are also absent, leaving revenue lift unmeasured.')
table(pd.DataFrame(D.BUSINESS_METRICS,columns=['Business metric','Definition','Required evidence and analysis']),
      'Definitions for the proposed live study. None of these business outcomes is observed in this file.',
      widths=[1.3,2.6,2.6])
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
target20=next(row for row in R['power']['table'] if row['relative_lift']==.2)
rep.p(f"For a 20% relative improvement in the illustrative Hit@10 target, the calculation requires "
      f"{target20['required_users_per_arm']:,} users per arm. The exercise has only "
      f"{d['srm']['n_control']:,} and {d['srm']['n_treatment']:,}. This sample cannot provide the planned 80% "
      'power for that target under the stated approximation; a significant result for a larger observed '
      'difference does not establish sensitivity to smaller effects.')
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
      f"{100*prim['diff_ci_high']:.2f}; Fisher p {fp(prim['p_fisher'])}). This is agreement with historical ratings. "
      'Users had no chance to respond to either recommendation list, so the interval cannot estimate a '
      'change in behavior caused by the model.')
negative=AB['guardrails']['negative_exposure']
rep.p(f"Negative overlap also rises, from {pct(negative['rate_control'],2)} to {pct(negative['rate_treatment'],2)} "
      f"(unadjusted Fisher p {fp(negative['p_fisher'])}). This exploratory result warrants attention alongside "
      'the favorable primary metric; recovering more interactions can include recovering more disappointing ones.')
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
rep.numbered(D.LIVE_EXPERIMENT_PLAN)
rep.h('6. User feedback and qualitative research design (Step 5)')
rep.p('No surveys, interviews, or open-text responses were collected. The available feedback comes from star '
      'ratings and their timing. Those records allow a behavioral analysis of product opinions; questions '
      'about trust, explanations, and the shopping interface need participants who have used the system.')
rep.h('6.1 Observed rating feedback and behavioural segments',2)
feedback=pd.DataFrame(R['explicit_feedback']['by_model'])
table(feedback[['model','rated_recommendations','thumbs_up_share','neutral_share','thumbs_down_share','mean_stars']],
      'Star distributions for recommended products with observed later ratings.',
      rename={'model':'Model','rated_recommendations':'Rated overlaps','thumbs_up_share':'4-5 stars','neutral_share':'3 stars',
              'thumbs_down_share':'1-2 stars','mean_stars':'Mean stars'})
rep.p('Only products that appear in a list and receive a later rating enter this table. Comparing their stars '
      'with all test ratings gives a descriptive reference, but selection into that subset has not been adjusted. '
      'Opinions about the products cannot answer whether someone understood or trusted the unseen interface.')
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
rep.p('The chart places reviewers in groups by prior rating count. It does not follow a person from discovery '
      'through checkout and delivery. Connecting those stages would require exposure and order logs, followed '
      'by interviews about where recommendations helped or confused the shopper. No journey themes were collected here.')
rep.h('6.2 Proposed in-app survey and post-purchase questionnaire',2)
rep.p(D.SURVEY_PROTOCOL)
table(pd.DataFrame(D.SURVEY_ITEMS,columns=['Item','Construct','Proposed question']),
      'Unfielded in-app survey. Q1-Q6 use the stated Likert scale; Q7 is open-ended.',widths=[.5,1.1,4.9])
rep.p('Invite consenting customers to a separate questionnaire 14 days after confirmed delivery. '
      'This timing is a design choice; the local dataset has no order or delivery events.')
rep.numbered(D.POST_PURCHASE_QUESTIONS)
rep.h('6.3 Proposed interviews: target n = 24',2)
rep.p(D.INTERVIEW_RECRUITMENT)
rep.numbered(D.INTERVIEW_QUESTIONS)
rep.h('6.4 Thematic and sentiment analysis protocol',2)
rep.p(D.QUALITATIVE_ANALYSIS)
rep.h('6.5 Personas, explicit feedback, and journey mapping',2)
rep.p(D.PERSONA_AND_FEEDBACK_PLAN)
table(pd.DataFrame(D.JOURNEY_PLAN,columns=['Journey stage','Events and interview prompt','Question to investigate']),
      'Proposed shopping-journey research map. These stages are not observed findings.',widths=[1,2.9,2.6])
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
    if key=='A_success':
        rep.p(f"The hybrid puts {c['recommended_product']} at position {c['hybrid_rank']} for reviewer {c['user']}. "
              f"The held-out {c['outcome_stars']}-star rating agrees with this positive recommendation. "
              'This case was chosen from the highest-scored top-10 items later rated at least four stars; '
              'its selection cannot estimate an average success rate.')
    elif key=='B_failure':
        rep.p(f"Reviewer {c['user']} rated {c['recommended_product']} {c['outcome_stars']} star, although it appears "
              f"at position {c['hybrid_rank']} in the hybrid list. It is the highest-scored one-star overlap. "
              'The collaborative and sequence signals recover an interaction while missing the unfavorable opinion.')
    elif key=='C_edge_short_history':
        rep.p(f"Only {c['n_history']} prior ratings are available for {c['user']}. The hybrid still places "
              f"{c['recommended_product']} at position {c['hybrid_rank']}, and the held-out rating is "
              f"{c['outcome_stars']} stars. The selection rule takes the shortest successful history from a "
              'user outside Cases A and B, breaking ties by score. This is a sparse warm history, not an unseen user.')
    else:
        rep.p(f"Product {c['recommended_product']} has prior rating SD {c['item_rating_std']:.2f}, the largest "
              'among the recommended items considered with more than 30 earlier ratings. '
              f"For {c['user']}, it sits at hybrid position {c['hybrid_rank']}; the observed outcome is {outcome}. "
              'The dispersion indicates disagreement among prior reviewers without establishing controversy or harm.')
    rep.bullets([
        ('Reviewer history: ',f"{c['n_history']} ratings, mean {c['history_mean_stars']:.2f} stars. Recent records: {h}."),
        ('Item profile before test: ',f"{c['item_train_ratings']} ratings; shrunk mean {c['item_mean_rating']:.2f}; SD {c['item_rating_std']:.2f}."),
        ('Model scores and retrieval: ',f"hybrid score {c['hybrid_probability']:.3f}; kNN rank {c['knn_rank']}, attention rank {c['deep_rank']}, "
         f"popularity rank {c['pop_rank']}; retrieved by {c['n_sources']} sources."),
    ])
    if key=='A_success':
        fig('07_shap_force_case_A','SHAP for the positive case, in model log-odds.',6.4)
    elif key=='B_failure':
        rep.p('Recent dissatisfaction could be tested as an additional feature. These records alone cannot '
              'show whether such a feature would have prevented the poor recommendation.')
        fig('07_shap_force_case_B','SHAP for the selected one-star case.',6.4)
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
    ('Catastrophic harm','Not measured','No incident, safety, or financial-loss records; frequency and impact cannot be estimated.'),
    ('No-model overlap',pct(cat['share_users_missed_by_every_model'])+' of warm users','No top-10 overlap from any compared model.'),
    ('List/score integrity',f'{errors} detected violations','All-user lists; raw-score checks sampled on 500 users.')
],columns=['Failure or risk','Observed measure','Interpretation']),'Failure taxonomy; measures use distinct denominators.',widths=[1.4,2.1,3])
rep.p('Outside-core coverage is the clearest operational gap. Concentration and narrowness warrant monitoring, '
      'but their trust, revenue, and long-term impact are unmeasured. One-star overlap is not a verified '
      'catastrophic failure. Integrity checks do not test latency, outages, stock, or prohibited products. '
      'Rating-range checks follow clipping and cannot establish that raw predictions were in range.')
rep.p('A production incident record should identify the model version, event time, affected users, failure '
      'category, severity, and recovery action. Use eligible users, impressions, or requests as the stated '
      'denominator for each rate; record measured returns, complaints, losses, and downtime where available. '
      'These records are required to quantify operational and catastrophic impact. No zero-incidence claim '
      'can be drawn from their absence here.')
rep.h('8. Interpretability and fairness (Step 7)')
rep.h('8.1 SHAP and LIME',2)
fig('07_shap_summary','SHAP contributions for hybrid candidates, in model log-odds.',5.8)
top=list(R['shap_importance'].items())[:5]
rep.p('Mean absolute SHAP values are largest for '+', '.join(f'{k} ({v:.3f})' for k,v in top)+'. '
      'Tree SHAP expresses the score as contributions around an explainer baseline (Lundberg & Lee, 2017). '
      'Here the summary includes up to the first 1,000 positive candidates and 3,000 sampled unobserved '
      'candidates. The extra positive examples make it useful for inspecting recovered items, but the resulting '
      'importance ranking need not represent the full catalog. Correlated ranks, scores, and source counts '
      'also share information, limiting causal interpretations.')
fig('07_shap_dependence','SHAP dependence for the leading feature.',4.8)
fig('07_lime_case_A','LIME local surrogate for Case A.',5.5)
ag=R['shap_lime_agreement']
rep.p(f"LIME perturbs inputs to fit a local surrogate (Ribeiro et al., 2016). Across 30 sampled positive candidates, "
      f"top-five feature overlap with SHAP averages {pct(ag['mean_top5_overlap'])}, with rank correlation "
      f"{ag['mean_spearman']:.3f}. SHAP explains raw log-odds; LIME approximates class probabilities. Independent "
      'perturbations can create implausible rank/score combinations. Agreement does not establish fidelity, '
      'repeated-seed stability, or user trust.')
rep.p('The local explanation shown for Case A includes a different response scale from its SHAP force plot. '
      'Compare the influential features and their directions with that distinction in mind. Before presenting '
      'either explanation to shoppers, test local approximation error on plausible held-out perturbations '
      'and repeat the analysis with multiple seeds; neither check has been completed here.')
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
rep.p('The deep model still contributes candidates and source-count information after its explicit score and '
      'rank features are removed. A cheaper pipeline remains worth testing, but this ablation has not evaluated '
      'one. That test must rebuild retrieval and source counts, then judge the new pipeline against a chosen '
      'non-inferiority margin on fresh evidence.')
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
rep.p('The rated-item reference carries its own unknown exposure history. It offers a comparison for catalog '
      'concentration, not a neutral measure of demand. Seller fairness also needs provider identities, item '
      'availability, and a stated exposure objective; popularity deciles supply none of those by themselves.')
rep.p('A demographic audit needs appropriately collected group labels and a stated fairness objective. '
      'Evaluate eligibility, error or relevance, and exposure by group, reporting sample sizes, uncertainty, '
      'and intersectional results where supported. Compare within relevant activity levels and avoid '
      'conclusions from sparse groups. This would complement the behavioural audit; no demographic parity '
      'or equal-performance result is claimed.')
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
rep.bullets([
    'Deep rank and score lead the SHAP summary, while the fixed-pool ablation leaves their generator active. '
    'Test generator removal with rebuilt retrieval before making a cost-saving decision.',
    'Item recency and recent popularity appear among the larger SHAP contributions. Check their behaviour '
    'across later time windows before using them to set refresh or retraining schedules.',
    'Combine future survey relevance and explanation-comprehension answers with each respondent\'s ranking '
    'outcomes. Report disagreements as well as agreement; neither the current star-overlap table nor '
    'SHAP/LIME agreement measures user satisfaction.'
])
rep.h('9.3 Recommendations',2)
rep.numbered(N.RECOMMENDATIONS)
rep.h('9.4 Stakeholder-specific recommendations',2)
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
rep.p('This submission is not a completed end-to-end execution of every assignment requirement. '
      'The missing empirical components are live A/B testing, collected survey and interview feedback, '
      'thematic and text sentiment findings, clickstream journeys, a true product-content recommender, '
      'business outcomes, demographic fairness, and verified operational or catastrophic impact. '
      'The plans in the main sections describe how to collect that evidence without substituting for it.')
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
    ('2. Preprocessing','Implemented with limits','Training-fitted screen, time split, normalisation demonstration, core/cold-start quantification, and offline popularity fallback; no deployed cold-start solution.'),
    ('3. Models / metrics','Partial','CF, deep, hybrid, rating/ranking/diversity metrics and tests; content is a profile proxy; live business metrics absent.'),
    ('4. A/B testing','Design + offline exercise','Assignment, power, and statistical code executed on historical scores; no user-facing experiment.'),
    ('5. Qualitative','Primary research designed','Section 6 gives Likert and post-purchase questions, a 24-interview plan, thematic/sentiment methods, thumbs logging, and a journey map. Fieldwork and its findings remain absent.'),
    ('6. Cases / failures','Implemented with proxy limits','Rule-selected cases and quantified indicators; catastrophic, trust, and financial impacts unverified.'),
    ('7. Interpretability','Implemented with gaps','SHAP, LIME, permutation, feature ablation, PDP, attention, t-SNE, and exposure audit; demographic fairness and user effectiveness unmeasured.'),
    ('8. Reporting','Available evidence documented','Results, uncertainty, limitations, recommendations, and reproduction provided; rubric alignment unverified.')
],columns=['Assignment step','Status','Evidence or outstanding requirement'])
table(audit,'Requirement audit. A plan is not counted as completed empirical research.',widths=[1.1,1.6,3.8])
audit.to_csv(RES/'assignment_requirement_audit.csv',index=False)
detailed_audit=pd.DataFrame(CRITERIA,columns=AUDIT_COLUMNS)
detailed_audit.to_csv(RES/'assignment_criterion_audit.csv',index=False)
rep.p(f'A criterion-level audit covers {len(detailed_audit)} requirements from the supplied instructions in '
      'reports/results/assignment_criterion_audit.csv. Each entry names the report section and distinguishes '
      'executed offline work, partial evidence, proposed methods, and missing measurements. No complete '
      'rubric score or end-to-end compliance claim is made.')
rep.h('11. Conclusion')
for p in N.CONCLUSION: rep.p(p)
rep.h('References')
refs=[
    'Braun, V., & Clarke, V. (2006). Using thematic analysis in psychology. Qualitative Research in Psychology, 3(2), 77-101. https://doi.org/10.1191/1478088706qp063oa',
    'Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65-70.',
    'Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. ACM Transactions on Information Systems, 20(4), 422-446. https://doi.org/10.1145/582415.582418',
    'Jain, S., & Wallace, B. C. (2019). Attention is not explanation. NAACL-HLT, 3543-3556. https://aclanthology.org/N19-1357/',
    'Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 30. https://arxiv.org/abs/1705.07874',
    'McAuley, J. (n.d.). Amazon product data. University of California, San Diego. https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html',
    'Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. KDD. https://arxiv.org/abs/1602.04938',
    'scikit-learn developers. (n.d.). Partial dependence and individual conditional expectation plots. https://scikit-learn.org/stable/modules/partial_dependence.html',
    'skillsmuggler. (n.d.). Amazon ratings (Beauty products) [Data set]. Kaggle. https://www.kaggle.com/datasets/skillsmuggler/amazon-ratings',
    'van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. Journal of Machine Learning Research, 9(86), 2579-2605. https://www.jmlr.org/papers/v9/vandermaaten08a.html'
]
for ref in refs:
    p=doc.add_paragraph(ref); p.paragraph_format.left_indent=Pt(18); p.paragraph_format.first_line_indent=Pt(-18)
    for run in p.runs: run.font.size=Pt(9.5)
rep.save(ROOT/'reports/Case_Study_Part2_Report.docx')
print(f'Rebuilt reviewed report: {rep.fig_n} figures; {rep.tab_n} tables.')
