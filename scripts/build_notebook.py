"""Generate notebooks/Case_Study_Part2_Evaluation.ipynb from cell definitions.

Run:  python scripts/build_notebook.py
Then: jupyter nbconvert --to notebook --execute --inplace notebooks/Case_Study_Part2_Evaluation.ipynb
"""
from pathlib import Path

import nbformat as nbf
from notebook_layout import with_code_headings

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s: str) -> None:
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# =============================================================================== 0. intro
md(r"""
# Case Study Part 2: Comprehensive Model Evaluation & Interpretability
## E-commerce Product Recommendation System (Amazon Beauty ratings)

This notebook evaluates six recommendation approaches against a popularity baseline on the
assignment dataset ([Kaggle: skillsmuggler/amazon-ratings](https://www.kaggle.com/datasets/skillsmuggler/amazon-ratings),
file `ratings_Beauty.csv`). It covers quantitative evaluation with statistical testing, an
offline experiment-analysis exercise, behavioural feedback summaries, qualitative research design, case studies, failure indicators,
interpretability (SHAP, LIME, permutation importance, ablation, attention, embeddings, PDP)
and bias/fairness.

**Data integrity policy.** Only the assignment dataset is used. No synthetic users, ratings,
prices, survey answers or interview transcripts are created. The dataset holds four columns
(`UserId, ProductId, Rating, Timestamp`). Wherever the assignment asks for a signal the data
does not contain (prices/revenue, clicks, demographics, free-text feedback), the notebook
either uses a clearly labelled proxy computed from the real ratings or states that the
analysis cannot be performed and what data would be needed.

| Notebook section | Assignment step |
|---|---|
| 1 | Data collection & data audit |
| 2 | Preprocessing (bots, normalisation, cold start, temporal split) |
| 3 | Model development & quantitative evaluation + hypothesis testing |
| 4 | A/B testing (power, stratification, SRM, chi-square / t-tests, temporal) |
| 5 | Behavioural summaries, provisional segments, lifecycle proxy, and qualitative research plan |
| 6 | Case studies & failure-mode analysis |
| 7 | Interpretability, bias & fairness |
| 8 | Synthesis & export of results |
""")

code(r"""
import os, sys, json, time, warnings, hashlib
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from scipy import stats

from recsys_eval.config import Config, RESULT_DIR, ARTIFACT_DIR, ensure_dirs
from recsys_eval import data as D, models as M, hybrid as H, metrics as X
from recsys_eval import stats_tests as ST, abtest as AB, pipeline as P, viz as V

cfg = Config()
torch.set_num_threads(min(8, os.cpu_count() or 1))
ensure_dirs()
V.setup()
np.random.seed(cfg.seed)
torch.manual_seed(cfg.seed)
pd.set_option("display.precision", 4)
pd.set_option("display.width", 160)

SMOKE = os.environ.get("RECSYS_SMOKE") == "1"   # fast end-to-end check on a user subset
EPOCHS = dict(mf_epochs=3, deep_epochs=1) if SMOKE else dict(mf_epochs=25, deep_epochs=6)
R = {"protocol": {"version": "reviewed-2026-12-01", "bot_screen": "fitted before validation cutoff",
                  "ab_status": "offline analysis exercise; no delivered recommendations",
                  "accuracy_inference": "user clusters", "ranking_target": "all logged ratings; positive-only sensitivity"}}
T0 = time.time()

def anon(uid: str) -> str:
    # Reviewer IDs are pseudonymous already; hash them again before display.
    return "U-" + hashlib.sha1(str(uid).encode()).hexdigest()[:8]

def save_table(df: pd.DataFrame, name: str) -> pd.DataFrame:
    df.to_csv(RESULT_DIR / f"{name}.csv", index=False)
    return df

print("torch", torch.__version__, "| threads", torch.get_num_threads())
""")

# =============================================================================== 1. data
md(r"""
## 1. Data collection

The dataset is downloaded with `kagglehub` on first run and cached in `data/`.
""")

code(r"""
raw = D.load_raw()
print(raw.shape)
display(raw.head())
raw_info = {
    "rows": len(raw),
    "users": raw["user"].nunique(),
    "items": raw["item"].nunique(),
    "first_date": str(pd.to_datetime(raw["ts"].min(), unit="s").date()),
    "last_date": str(pd.to_datetime(raw["ts"].max(), unit="s").date()),
    "density": len(raw) / (raw["user"].nunique() * raw["item"].nunique()),
    "missing_values": int(raw.isna().sum().sum()),
    "rating_distribution": raw["rating"].value_counts().sort_index().astype(int).to_dict(),
    "mean_rating": float(raw["rating"].mean()),
    "share_single_rating_users": float((raw["user"].value_counts() == 1).mean()),
    "share_single_rating_items": float((raw["item"].value_counts() == 1).mean()),
}
R["raw"] = raw_info
raw_info
""")

md(r"""
### 1.1 Data availability audit

The assignment lists signals an ideal dataset would contain. The table records what this
dataset actually provides and how each gap is handled. This shapes every later section.
""")

code(r"""
availability = pd.DataFrame([
    ("Explicit ratings (1-5)", "Available", "Used directly (RMSE/MAE, thumbs-up/down proxy)"),
    ("Timestamps", "Available (day granularity)", "Temporal split, drift and weekly A/B analysis"),
    ("Purchases", "Not available", "A rating implies the reviewer engaged with the product; used as an implicit interaction"),
    ("Clicks / impressions / clickstream", "Not available", "CTR cannot be measured; hit-rate of later-rated items used as an engagement proxy"),
    ("Prices / revenue", "Not available", "Revenue cannot be computed; satisfied-conversion proxy reported per 1,000 users"),
    ("Product metadata (category, text)", "Not available", "Content-proxy model uses item attributes derivable from ratings"),
    ("User profiles / demographics", "Not available", "Fairness assessed across behavioural user groups and item popularity tiers"),
    ("Survey / interview / open-ended text", "Not available", "Instruments designed (report appendix); no responses fabricated"),
], columns=["Signal", "Status in dataset", "Handling in this study"])
save_table(availability, "data_availability")
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
rd = raw["rating"].value_counts().sort_index()
axes[0].bar(rd.index.astype(int).astype(str), rd.values / 1e6, color=V.CATEGORICAL[0], width=0.6)
axes[0].set(title="Rating distribution", xlabel="Rating", ylabel="Ratings (millions)")
yearly = pd.to_datetime(raw["ts"], unit="s").dt.year.value_counts().sort_index()
axes[1].plot(yearly.index, yearly.values / 1e3, color=V.CATEGORICAL[0], marker="o", ms=4)
axes[1].set(title="Ratings per year", xlabel="Year", ylabel="Ratings (thousands)")
ic = np.sort(raw["item"].value_counts().to_numpy())[::-1]
axes[2].plot(np.arange(1, len(ic) + 1), np.cumsum(ic) / ic.sum(), color=V.CATEGORICAL[0])
axes[2].set(title="Long tail: cumulative share of ratings", xlabel="Items ranked by popularity", ylabel="Cumulative share", xscale="log")
fig.tight_layout(); V.save(fig, "01_eda_overview"); plt.show()
top1 = int(len(ic) * 0.01)
R["raw"]["share_ratings_top1pct_items"] = float(ic[:top1].sum() / ic.sum())
print(f"Top 1% of items receive {R['raw']['share_ratings_top1pct_items']:.1%} of all ratings")
""")

# =============================================================================== 2. preprocessing
md(r"""
## 2. Preprocessing

1. **Schema validation & de-duplication**: missing values, out-of-range ratings, duplicate
   (user, item) pairs (earliest kept so later observations cannot erase training rows).
2. **Bot / abuse screen**: timestamps are day-level, so bot-like behaviour is defined as
   ≥20 ratings by one account on a single day, or bursts of ≥10 ratings/day from an account
   that never varies its rating. These thresholds sit above the 99.9th percentile of
   ratings per user-day. The screen is fitted only before the validation cut-off and
   then frozen; flagged accounts are suspected automation, not verified bots.
3. **Normalisation**: ratings scaled to [0, 1], per-user mean-centred, and binarised
   (≥4 = positive / thumbs-up, ≤2 = negative / thumbs-down). The implicit signal is the
   interaction itself.
4. **Temporal split**: global time cut-offs at the 80th / 90th percentile of interaction
   time. The k-core filter (users ≥3, items ≥5) is applied **to the training window only**,
   with temporal boundaries fixed before screening accounts.
5. **Cold start**: users/items in the validation/test windows that are absent from the
   training core are flagged and quantified, not silently dropped.
""")

code(r"""
import gc
df, audit = D.clean(raw, cfg)
del raw; gc.collect()          # free memory: the raw frame is no longer needed
R["cleaning"] = audit
pd.Series(audit).to_frame("count")
""")

code(r"""
per_day = df.assign(day=df["ts"] // 86400).groupby(["user", "day"]).size()
print("ratings per user-day quantiles (after cleaning):", per_day.quantile([0.5, 0.99, 0.999, 1.0]).to_dict())
# interaction-stream statistics (used in Section 5) computed now so the full frame can be freed
sess = df.assign(day=df["ts"] // 86400).groupby(["user", "day"]).size()
gaps = df.sort_values("ts").groupby("user")["ts"].diff().dropna() / 86400
stream = {"sessions(user-days)": int(len(sess)), "mean_ratings_per_session": float(sess.mean()),
          "share_multi_item_sessions": float((sess > 1).mean()),
          "median_days_between_ratings_returning_users": float(gaps.median()),
          "share_returning_within_30_days": float((gaps <= 30).mean()),
          "share_users_single_session": float((sess.groupby(level=0).size() == 1).mean())}
weekly_counts = pd.to_datetime(df.loc[df["ts"] >= df["ts"].quantile(0.6), "ts"], unit="s").dt.to_period("W").value_counts().sort_index()
del sess, gaps, per_day
ds = D.build_dataset(df, cfg)
ds.full_train_window = None    # only needed for split statistics
del df; gc.collect()
if SMOKE:
    for _a in ("train", "val", "test"):
        setattr(ds, _a, getattr(ds, _a).query("u < 6000").reset_index(drop=True))
nU, nI = ds.n_users, ds.n_items
R["split"] = ds.stats
pd.Series(ds.stats).to_frame("value")
""")

code(r"""
train_n = D.add_normalised_ratings(ds.train, cfg)
display(train_n[["rating", "rating_01", "rating_centered", "implicit", "positive"]].describe().T)
R["split"]["train_positive_share"] = float(train_n["positive"].mean())

cold = pd.DataFrame({
    w: {
        "window interactions": ds.stats[f"{w}_window_rows"],
        "cold user (not in train core)": ds.stats[f"{w}_share_cold_user_rows"],
        "cold item (not in train core)": ds.stats[f"{w}_share_cold_item_rows"],
        "warm user + cold item": ds.stats[f"{w}_share_warm_user_cold_item_rows"],
        "fully warm (evaluable)": ds.stats[f"{w}_share_fully_warm_rows"],
    } for w in ("val", "test")
})
cold
""")

code(r"""
fig, ax = plt.subplots(figsize=(11, 3.2))
daily = weekly_counts
ax.plot(daily.index.to_timestamp(), daily.values / 1e3, color=V.TEXT_2, lw=1.5)
for t, lab in ((ds.t_val, "validation start"), (ds.t_test, "test start")):
    ax.axvline(pd.to_datetime(t, unit="s"), color=V.CATEGORICAL[1], lw=1.5, ls="--")
    ax.text(pd.to_datetime(t, unit="s"), ax.get_ylim()[1] * 0.95, " " + lab, color=V.TEXT, va="top")
ax.set(title="Weekly ratings and temporal split boundaries (last 40% of history)", ylabel="Ratings (thousands)")
V.save(fig, "02_temporal_split"); plt.show()
""")

# =============================================================================== 3. models
md(r"""
## 3. Model development & quantitative evaluation

| Model | Family | Signal used |
|---|---|---|
| Popularity | non-personalised baseline (**A/B control**) | interaction counts |
| Bias baseline | statistical baseline | μ + b_u + b_i (regularised ALS) |
| Item-kNN CF | collaborative filtering (memory-based) | shrunk cosine item-item similarity |
| Matrix factorisation | collaborative filtering (latent factor) | explicit ratings, biased MF |
| Content-proxy (GBM) | profile-based proxy; no true content model | user/item rating-derived attributes, no IDs |
| Attentive neural (DL) | deep learning | attention over the user's last 20 items, multi-task softmax + rating head |
| Hybrid LTR (GBM) | hybrid learning-to-rank (**A/B treatment**) | all of the above as features |

**Chronological fitting protocol.** The account screen and k-core use only pre-validation history.
The base models are fitted on *train*. The learned models
(content-proxy, hybrid) are fitted on *validation-window* labels using features computed
only from *train*. For the *test* evaluation the base models are refitted on train+validation
with the same hyper-parameters, features are recomputed at the test cut-off, and the
already-trained learned models are applied. Items a user already rated are never
recommended. Popularity, bias, kNN, MF and DL rank the **full catalogue**; the GBM models
re-rank a candidate pool (top-50 from popularity, kNN, MF and DL).
""")

code(r"""
print("Fitting base models on TRAIN ...")
base_val = P.fit_base_models(ds.train, nU, nI, **EPOCHS, cache=None if SMOKE else ARTIFACT_DIR / "base_models_val.pkl")
seen_val = P.seen_items(ds.train)
val_users = np.sort(ds.val["u"].unique())
recs_val, cand_val = H.generate(P.models_only(base_val), val_users, seen_val, cfg.eval.n_candidates_per_source, 20)
uf_val, if_val = H.user_item_profiles(ds.train, nU, nI, ds.t_val)
cand_val = H.attach_profiles(cand_val, uf_val, if_val)
val_pairs = set(zip(ds.val["u"], ds.val["i"]))
cand_val["y"] = [(u, i) in val_pairs for u, i in zip(cand_val["u"], cand_val["i"])]
R["val_candidates"] = {
    "rows": len(cand_val), "positives": int(cand_val["y"].sum()),
    "candidate_recall": float(cand_val["y"].sum() / len(ds.val)),
    "mean_pool_size": float(cand_val.groupby("u").size().mean()),
}
print(R["val_candidates"])
""")

code(r"""
# Learned models trained on validation-window labels (features strictly from TRAIN)
hybrid = H.HybridRanker().fit(cand_val, cand_val["y"].astype(int).to_numpy())
X_content_val = H.attach_profiles(ds.val[["u", "i", "rating"]].copy(), uf_val, if_val)
content = H.ContentProxyModel().fit(X_content_val, ds.val["rating"].to_numpy())
print("hybrid boosting iterations:", hybrid.model.n_iter_, "| content-proxy iterations:", content.model.n_iter_)

# Validation-window sanity metrics for base models (used later for power analysis)
truth_val, pos_val, _ = X.truth_sets(ds.val)
val_rank = {P.BASE_NAMES[k]: X.per_user_ranking(v, truth_val, 10, pos_val) for k, v in recs_val.items()}
pd.DataFrame({m: d[["hit", "ndcg", "pos_hit"]].mean() for m, d in val_rank.items()}).T
""")

code(r"""
del base_val; gc.collect()     # validation-stage models are no longer needed
print("Refitting base models on TRAIN + VALIDATION for the test period ...")
trval = pd.concat([ds.train, ds.val], ignore_index=True)
base_test = P.fit_base_models(trval, nU, nI, **EPOCHS, cache=None if SMOKE else ARTIFACT_DIR / "base_models_test.pkl")
R["fit_seconds"] = {P.BASE_NAMES[k]: round(v, 1) for k, v in base_test["_timings"].items()}
seen_test = P.seen_items(trval)
test_users = np.sort(ds.test["u"].unique())
recs_test, cand_test = H.generate(P.models_only(base_test), test_users, seen_test, cfg.eval.n_candidates_per_source, 20)
uf_te, if_te = H.user_item_profiles(trval, nU, nI, ds.t_test)
cand_test = H.attach_profiles(cand_test, uf_te, if_te)
test_pairs = set(zip(ds.test["u"], ds.test["i"]))
cand_test["y"] = [(u, i) in test_pairs for u, i in zip(cand_test["u"], cand_test["i"])]
cand_test["p_hybrid"] = hybrid.predict_proba(cand_test)
cand_test["p_content"] = content.predict(cand_test)

RECS = {P.BASE_NAMES[k]: v for k, v in recs_test.items()}
RECS["Content-proxy (GBM)"] = H.rank_candidates(cand_test, cand_test["p_content"].to_numpy(), 20)
RECS["Hybrid LTR (GBM)"] = H.rank_candidates(cand_test, cand_test["p_hybrid"].to_numpy(), 20)
RECS = {m: RECS[m] for m in V.MODEL_ORDER}
R["test_candidates"] = {
    "rows": len(cand_test), "positives": int(cand_test["y"].sum()),
    "candidate_recall": float(cand_test["y"].sum() / len(ds.test)),
    "n_test_users": int(len(test_users)),
}
print(R["test_candidates"])
""")

md("### 3.1 Rating-prediction accuracy (RMSE, MAE) on the test window")

code(r"""
tu, ti, ty = ds.test["u"].to_numpy(), ds.test["i"].to_numpy(), ds.test["rating"].to_numpy()
X_content_te = H.attach_profiles(ds.test[["u", "i"]].copy(), uf_te, if_te)
preds = {
    "Global mean": np.full(len(ty), trval["rating"].mean()),
    "Bias baseline": base_test["bias"].predict(tu, ti),
    "Item-kNN CF": base_test["knn"].predict(tu, ti),
    "Matrix factorisation": base_test["mf"].predict(tu, ti),
    "Content-proxy (GBM)": content.predict(X_content_te),
    "Attentive neural (DL)": base_test["deep"].predict(tu, ti),
}
acc_rows = []
for m, p in preds.items():
    se = (ty - p) ** 2
    lo, hi = ST.cluster_ratio_ci(se, tu, cfg.eval.n_bootstrap)
    acc_rows.append({"model": m, "RMSE": X.rmse(ty, p), "RMSE_ci_low": np.sqrt(lo), "RMSE_ci_high": np.sqrt(hi),
                     "MAE": X.mae(ty, p), "n_ratings": len(ty),
                     "n_pred_out_of_range_after_clip": int(((p < 1) | (p > 5)).sum())})
acc = save_table(pd.DataFrame(acc_rows), "accuracy_rmse_mae")
R["accuracy"] = acc.to_dict(orient="records")
acc
""")

code(r"""
# Paired per-user mean squared errors: repeated ratings from one user are not independent.
se_wide = pd.DataFrame({m: (ty - p) ** 2 for m, p in preds.items()})
se_wide = se_wide.assign(u=tu).groupby("u").mean()
acc_tests = ST.paired_comparisons(se_wide, reference="Bias baseline", n_boot=cfg.eval.n_bootstrap)
R["accuracy_tests"] = acc_tests.to_dict(orient="records")
save_table(acc_tests, "accuracy_paired_tests")[["model", "mean_diff", "diff_ci_low", "diff_ci_high", "t_p_holm", "wilcoxon_p_holm", "significant_holm"]]
""")

md("### 3.2 Ranking metrics (Precision@K, Recall@K, NDCG@K, MAP@K, Hit@K)\n\n"
   "The main target is any later rating, including a low rating. Positive-only sensitivity uses stars >=4. "
   "Unobserved products are not confirmed dislikes; scores describe recovery of logged items.")

code(r"""
truth_te, pos_te, neg_te = X.truth_sets(ds.test)
PU = {k: {m: X.per_user_ranking(RECS[m], truth_te, k, pos_te, neg_te) for m in V.MODEL_ORDER} for k in cfg.eval.k_list}
rank_rows = []
for k in cfg.eval.k_list:
    for m in V.MODEL_ORDER:
        d = PU[k][m]
        rank_rows.append({"K": k, "model": m, **d[["precision", "recall", "ndcg", "map", "hit"]].mean().to_dict()})
ranking = save_table(pd.DataFrame(rank_rows), "ranking_metrics")
R["ranking"] = ranking.to_dict(orient="records")
# Satisfaction-oriented sensitivity: only ratings >=4 are relevant. Restrict every model
# to the SAME users with at least one positive rating; do not treat a one-star rating as a like.
positive_truth = {u: items for u, items in pos_te.items() if items}
positive_ranking = pd.DataFrame([
    {"K": k, "model": m, "n_users": len(positive_truth),
     **X.per_user_ranking(RECS[m], positive_truth, k)[["precision", "recall", "ndcg", "map", "hit"]].mean().to_dict()}
    for k in cfg.eval.k_list for m in V.MODEL_ORDER
])
R["positive_ranking"] = positive_ranking.to_dict(orient="records")
save_table(positive_ranking, "ranking_positive_only")
ranking[ranking["K"] == 10].set_index("model").drop(columns="K")
""")

code(r"""
ndcg10 = pd.DataFrame({m: PU[10][m]["ndcg"].to_numpy() for m in V.MODEL_ORDER})
hit10 = pd.DataFrame({m: PU[10][m]["hit"].to_numpy() for m in V.MODEL_ORDER})
ci = ST.summarise(ndcg10, cfg.eval.n_bootstrap)
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
y = np.arange(len(ci))
axes[0].hlines(y, ci["ci_low"], ci["ci_high"], color=[V.MODEL_COLORS[m] for m in ci["model"]], lw=2)
axes[0].scatter(ci["mean"], y, color=[V.MODEL_COLORS[m] for m in ci["model"]], s=40, zorder=3)
axes[0].set_yticks(y, ci["model"]); axes[0].invert_yaxis()
axes[0].set(title="NDCG@10 with 95% bootstrap CI (test users)", xlabel="NDCG@10")
for k_, mk in zip(cfg.eval.k_list, ("o", "s", "^")):
    sub = ranking[ranking["K"] == k_]
    axes[1].plot(sub["model"], sub["recall"], marker=mk, ms=6, lw=1, label=f"Recall@{k_}", color=V.CATEGORICAL[list(cfg.eval.k_list).index(k_)])
axes[1].set(title="Recall@K by model", ylabel="Recall"); axes[1].legend()
axes[1].tick_params(axis="x", rotation=30)
for lbl in axes[1].get_xticklabels(): lbl.set_ha("right")
fig.tight_layout(); V.save(fig, "03_ranking_ci"); plt.show()
R["ndcg10_ci"] = ci.to_dict(orient="records")
""")

md("### 3.3 Beyond-accuracy: coverage, diversity, novelty, popularity bias")

code(r"""
item_pop = np.bincount(trval["i"], minlength=nI).astype(float)
item_sim = X.item_cosine(base_test["knn"].X)
long_tail = np.zeros(nI, dtype=bool)
long_tail[np.argsort(item_pop, kind="stable")[:int(0.8 * nI)]] = True
BA = {m: X.per_user_beyond_accuracy(RECS[m], item_pop, item_sim, 10, long_tail) for m in V.MODEL_ORDER}
ba_rows = []
for m in V.MODEL_ORDER:
    ba_rows.append({"model": m, **BA[m][["novelty", "ild", "mean_pop", "long_tail_share"]].mean().to_dict(),
                    "catalog_coverage": X.catalog_coverage(RECS[m], nI, 10),
                    "gini_exposure": X.gini_exposure(RECS[m], nI, 10)})
beyond = save_table(pd.DataFrame(ba_rows), "beyond_accuracy")
# reference: what users actually consumed in the test window
actual = ds.test.groupby("u")["i"].apply(np.array).to_dict()
ref = X.per_user_beyond_accuracy({u: v for u, v in actual.items() if len(v) > 1}, item_pop, item_sim, 10, long_tail)
R["beyond_accuracy"] = beyond.to_dict(orient="records")
R["actual_consumption_reference"] = {"mean_pop": float(ds.test["i"].map(pd.Series(item_pop)).mean()),
                                     "long_tail_share": float(long_tail[ds.test["i"]].mean()),
                                     "novelty": float((-np.log2((item_pop + 1) / (item_pop.sum() + nI)))[ds.test["i"]].mean()),
                                     "weighting": "interaction weighted across all warm test ratings"}
display(beyond.set_index("model"))
R["actual_consumption_reference"]
""")

md("### 3.4 Business-impact proxies")

code(r"""
biz_rows = []
for m in V.MODEL_ORDER:
    d = PU[10][m]
    biz_rows.append({"model": m,
                     "engagement_proxy_hit@10": d["hit"].mean(),
                     "satisfied_conversion_proxy": d["pos_hit"].mean(),
                     "negative_exposure_rate": d["neg_hit"].mean(),
                     "satisfied_conversions_per_1000_users": 1000 * d["pos_hit"].mean()})
biz = pd.DataFrame(biz_rows)
base_conv = biz.loc[biz["model"] == "Popularity", "satisfied_conversion_proxy"].item()
biz["relative_lift_vs_popularity"] = biz["satisfied_conversion_proxy"] / base_conv - 1 if base_conv > 0 else np.nan
save_table(biz, "business_proxies")
R["business"] = biz.to_dict(orient="records")
print("Revenue is NOT computed: the dataset has no prices or order values.")
biz
""")

md("### 3.5 Statistical hypothesis testing across models")

code(r"""
omni_ndcg = ST.omnibus(ndcg10)
omni_hit = ST.omnibus(hit10)
R["omnibus"] = {"ndcg@10": omni_ndcg, "hit@10": omni_hit}
pd.DataFrame(R["omnibus"])
""")

code(r"""
vs_control = ST.paired_comparisons(ndcg10, reference="Popularity", n_boot=cfg.eval.n_bootstrap)
vs_hybrid = ST.paired_comparisons(ndcg10, reference="Hybrid LTR (GBM)", n_boot=cfg.eval.n_bootstrap)
pairs = ST.all_pairs(ndcg10)
save_table(vs_control, "ndcg_tests_vs_popularity"); save_table(vs_hybrid, "ndcg_tests_vs_hybrid"); save_table(pairs, "ndcg_all_pairs_holm")
R["tests_vs_control"] = vs_control.to_dict(orient="records")
R["tests_vs_hybrid"] = vs_hybrid.to_dict(orient="records")
R["all_pairs"] = pairs.to_dict(orient="records")
cols = ["model", "mean_model", "mean_reference", "mean_diff", "diff_ci_low", "diff_ci_high", "cohens_dz", "t_p_holm", "wilcoxon_p_holm", "significant_holm"]
display(vs_control[cols]); display(vs_hybrid[cols])
""")

code(r"""
mat = pd.DataFrame(np.nan, index=V.MODEL_ORDER, columns=V.MODEL_ORDER)
for _, r in pairs.iterrows():
    mat.loc[r["model_a"], r["model_b"]] = mat.loc[r["model_b"], r["model_a"]] = -np.log10(max(r["p_holm"], 1e-300))
fig, ax = plt.subplots(figsize=(7.5, 6))
sns.heatmap(mat.clip(upper=20), cmap=V.SEQ_CMAP, annot=pairs.pipe(lambda _: mat.round(1)), fmt="", ax=ax,
            cbar_kws={"label": "-log10(Holm-adjusted p), capped at 20"}, linewidths=2, linecolor="white")
ax.set_title("Pairwise Wilcoxon tests on NDCG@10 (Holm-corrected)")
fig.tight_layout(); V.save(fig, "03_pairwise_tests"); plt.show()
""")

# =============================================================================== 4. A/B
md(r"""
## 4. A/B testing (offline replay)

**Offline experiment-analysis exercise.** No timestamped preregistration is available.
* *Unit*: user active in the test window (warm, evaluable).
* *Control*: Popularity (current baseline). *Treatment*: Hybrid LTR.
* *Assignment*: seeded random 50/50 split **within strata** (activity tercile × rating-tendency group).
* *Primary metric*: engagement proxy Hit@10 (user later rated ≥1 of the 10 recommended items), compared with a chi-square test for proportions.
* *Secondary*: NDCG@10 and Recall@10 (Welch t-test + Mann-Whitney), satisfied-conversion proxy (chi-square). Holm correction across the secondary family.
* *Guardrails*: negative-exposure rate (recommended item later rated ≤2), novelty, long-tail share.
* *Power*: the control rate is taken from the **validation window** (a pre-period, not the test data).
* *Duration*: the historical window spans ~10 weeks; weekly summaries are exploratory.

Limitation: this is an offline replay on logged ratings. Users did not actually see these
recommendations. Exposure logs and logging propensities are absent, so this is not an
unbiased counterfactual evaluation. The active-user cohort is selected retrospectively;
an online intention-to-treat cohort must be defined before outcomes occur. Live testing
is required before launch (see report).
""")

code(r"""
p0 = float(val_rank["Popularity"]["hit"].mean())
lifts = [0.05, 0.10, 0.20, 0.30, 0.50]
power_tab = pd.DataFrame({"relative_lift": lifts,
                          "required_users_per_arm": [AB.required_n_proportion(p0, l) for l in lifts]})
power_tab["required_weeks_at_observed_traffic"] = power_tab["required_users_per_arm"] * 2 / (len(test_users) / ((ds.t_end - ds.t_test) / 604800))
R["power"] = {"baseline_hit_rate_validation": p0, "table": power_tab.to_dict(orient="records")}
print(f"Baseline (control) Hit@10 in validation window: {p0:.4f}")
power_tab
""")

code(r"""
users_df = pd.DataFrame({"u": test_users})
users_df["n_hist"] = users_df["u"].map(trval.groupby("u").size())
users_df["mean_r"] = users_df["u"].map(trval.groupby("u")["rating"].mean())
users_df["activity"] = pd.qcut(users_df["n_hist"].rank(method="first"), 3, labels=["low", "mid", "high"])
users_df["tendency"] = np.where(users_df["mean_r"] >= 4.5, "lenient", "critical/moderate")
users_df["stratum"] = users_df["activity"].astype(str) + " | " + users_df["tendency"]
users_df["arm"] = AB.stratified_assignment(users_df["stratum"], seed=cfg.seed).to_numpy()
n_c, n_t = (users_df["arm"] == "control").sum(), (users_df["arm"] == "treatment").sum()
srm = AB.srm_check(int(n_c), int(n_t))
mde_abs = AB.mde_proportion(p0, int(min(n_c, n_t)))
R["ab_design"] = {"srm": srm, "mde_abs": mde_abs, "mde_rel": mde_abs / p0,
                  "strata_counts": users_df.groupby(["stratum", "arm"]).size().unstack().to_dict()}
print("SRM check:", srm)
print(f"Minimum detectable effect with {min(n_c, n_t)} users/arm: +{mde_abs:.4f} absolute ({mde_abs / p0:.1%} relative)")
users_df.groupby(["stratum", "arm"]).size().unstack()
""")

code(r"""
# Covariate balance check (pre-period covariates)
bal = users_df.groupby("arm")[["n_hist", "mean_r"]].agg(["mean", "std"])
bal_p = {c: float(stats.ttest_ind(users_df.loc[users_df.arm == "treatment", c], users_df.loc[users_df.arm == "control", c], equal_var=False).pvalue) for c in ("n_hist", "mean_r")}
R["ab_design"]["balance_p"] = bal_p
display(bal); bal_p
""")

code(r"""
def arm_outcomes(arm_model: dict, k: int = 10) -> pd.DataFrame:
    rows = []
    for arm, model in arm_model.items():
        us = set(users_df.loc[users_df["arm"] == arm, "u"])
        d = PU[k][model]
        d = d[d["u"].isin(us)].copy()
        d = d.merge(BA[model][["u", "novelty", "long_tail_share"]], on="u", how="left")
        d["arm"] = arm
        rows.append(d)
    return pd.concat(rows, ignore_index=True)

ab = arm_outcomes({"control": "Popularity", "treatment": "Hybrid LTR (GBM)"})
c, t = ab[ab.arm == "control"], ab[ab.arm == "treatment"]
primary = AB.proportion_test(int(c["hit"].sum()), len(c), int(t["hit"].sum()), len(t))
secondary = {
    "satisfied_conversion": AB.proportion_test(int(c["pos_hit"].sum()), len(c), int(t["pos_hit"].sum()), len(t)),
    "ndcg@10": AB.continuous_test(c["ndcg"], t["ndcg"]),
    "recall@10": AB.continuous_test(c["recall"], t["recall"]),
}
sec_p = [secondary["satisfied_conversion"]["p_chi2"], secondary["ndcg@10"]["p_welch"], secondary["recall@10"]["p_welch"]]
from statsmodels.stats.multitest import multipletests
for name, p_adj in zip(secondary, multipletests(sec_p, method="holm")[1]):
    secondary[name]["p_holm"] = float(p_adj)
guardrails = {
    "negative_exposure": AB.proportion_test(int(c["neg_hit"].sum()), len(c), int(t["neg_hit"].sum()), len(t)),
    "novelty": AB.continuous_test(c["novelty"], t["novelty"]),
    "long_tail_share": AB.continuous_test(c["long_tail_share"], t["long_tail_share"]),
}
# Observed post-hoc power adds no information beyond the effect estimate and its CI.
R["ab_results"] = {"primary_hit@10": primary, "secondary": secondary, "guardrails": guardrails}
pd.DataFrame({"primary: hit@10": primary, **{f"secondary: {k}": v for k, v in secondary.items()}, **{f"guardrail: {k}": v for k, v in guardrails.items()}}).T
""")

code(r"""
# Reliability check: 1,000 A/A tests (re-randomised splits, both arms = control model)
rng = np.random.default_rng(cfg.seed)
pop_hits = PU[10]["Popularity"].set_index("u").loc[users_df["u"], "hit"].to_numpy()
aa_p = []
for _ in range(1000):
    g = AB.stratified_assignment(users_df["stratum"], seed=int(rng.integers(1e9))).to_numpy() == "treatment"
    a, b = pop_hits[g], pop_hits[~g]
    aa_p.append(AB.proportion_test(int(b.sum()), len(b), int(a.sum()), len(a))["p_chi2"])
aa_p = np.array(aa_p)
false_positives = int((aa_p < 0.05).sum())
from statsmodels.stats.proportion import proportion_confint
aa_lo, aa_hi = proportion_confint(false_positives, len(aa_p), method="wilson")
R["aa_test"] = {"n_simulations": len(aa_p), "false_positive_rate": false_positives / len(aa_p),
                "false_positive_ci_low": float(aa_lo), "false_positive_ci_high": float(aa_hi),
                "calibration_p": float(stats.binomtest(false_positives, len(aa_p), p=0.05).pvalue),
                "note": "Discrete p-values need not be continuous-uniform; a KS uniformity test is omitted."}
R["aa_test"]
""")

code(r"""
# Temporal analysis: weekly outcomes (recommendations fixed at test start; outcome = items rated that week)
test_w = ds.test.assign(week=((ds.test["ts"] - ds.t_test) // 604800).astype(int))
arm_of = users_df.set_index("u")["arm"]
rec_sets = {"control": {u: set(RECS["Popularity"][u][:10]) for u in test_users},
            "treatment": {u: set(RECS["Hybrid LTR (GBM)"][u][:10]) for u in test_users}}
wk_rows = []
for (w, u), g in test_w.groupby(["week", "u"]):
    arm = arm_of[u]
    wk_rows.append({"week": w, "u": u, "arm": arm, "hit": float(len(set(g["i"]) & rec_sets[arm][u]) > 0)})
wk = pd.DataFrame(wk_rows)
weekly = wk.groupby(["week", "arm"])["hit"].agg(["mean", "count", "sum"]).reset_index()
from statsmodels.stats.proportion import proportion_confint
weekly[["lo", "hi"]] = np.array([proportion_confint(s, n, method="wilson") for s, n in zip(weekly["sum"], weekly["count"])])
weekly_p = wk.groupby("week")[["arm", "hit"]].apply(lambda g: AB.proportion_test(int(g[g.arm == "control"]["hit"].sum()), int((g.arm == "control").sum()),
                                                           int(g[g.arm == "treatment"]["hit"].sum()), int((g.arm == "treatment").sum()))["p_chi2"])
# cumulative ("peeking") p-value - illustrates why fixed-horizon analysis is used
cum_p = []
for w in sorted(wk["week"].unique()):
    g = wk[wk["week"] <= w].groupby(["u", "arm"])["hit"].max().reset_index()
    cc, tt = g[g.arm == "control"], g[g.arm == "treatment"]
    cum_p.append({"week": w, "p": AB.proportion_test(int(cc.hit.sum()), len(cc), int(tt.hit.sum()), len(tt))["p_chi2"],
                  "lift": tt.hit.mean() - cc.hit.mean()})
cum_p = pd.DataFrame(cum_p)
R["ab_weekly"] = {"weekly": weekly.to_dict(orient="records"), "weekly_p": weekly_p.to_dict(), "cumulative": cum_p.to_dict(orient="records")}

fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
for arm, col in V.ARM_COLORS.items():
    s = weekly[weekly.arm == arm]
    axes[0].fill_between(s["week"] + 1, s["lo"], s["hi"], color=col, alpha=0.15, lw=0)
    axes[0].plot(s["week"] + 1, s["mean"], marker="o", ms=5, color=col, label=f"{arm} ({'Popularity' if arm == 'control' else 'Hybrid'})")
axes[0].set(title="Weekly hit rate among users active that week (95% Wilson CI)", xlabel="Test week", ylabel="Hit rate"); axes[0].legend()
axes[1].plot(cum_p["week"] + 1, cum_p["p"], marker="o", ms=5, color=V.CATEGORICAL[0])
axes[1].axhline(0.05, color=V.CATEGORICAL[7], ls="--", lw=1.5); axes[1].text(1, 0.055, "alpha = 0.05", color=V.TEXT)
axes[1].set(title="Cumulative p-value (primary metric) if checked weekly", xlabel="Test week", ylabel="p-value (log)", yscale="log")
fig.tight_layout(); V.save(fig, "04_ab_weekly"); plt.show()
weekly.pivot(index="week", columns="arm", values=["mean", "count"])
""")

code(r"""
# Exploratory arm differences by activity; these are not causal treatment effects.
hte = []
for s, g in ab.merge(users_df[["u", "stratum", "activity"]], on="u").groupby("activity", observed=True):
    cc, tt = g[g.arm == "control"], g[g.arm == "treatment"]
    r = AB.proportion_test(int(cc.hit.sum()), len(cc), int(tt.hit.sum()), len(tt))
    hte.append({"activity_tercile": s, "n_control": len(cc), "n_treatment": len(tt), **{k: r[k] for k in ("rate_control", "rate_treatment", "abs_diff", "diff_ci_low", "diff_ci_high", "p_chi2")}})
hte = pd.DataFrame(hte)
hte["p_holm"] = multipletests(hte["p_chi2"], method="holm")[1]
R["ab_hte"] = hte.to_dict(orient="records")
save_table(hte, "ab_heterogeneous_effects")
""")

# =============================================================================== 5. qualitative
md(r"""
## 5. Behavioural feedback and qualitative research design

No survey, interview or free-text data exists in the dataset, and none is invented here. The
research instrument templates are retained in `scripts/report_appendix.py`: an in-app survey,
post-purchase questionnaire, interview guide, thematic-analysis prompts, and sentiment plan.
They are proposals; no participant responses have been collected.

What the data *does* support:
1. **Explicit-feedback mechanism (thumbs up/down)**: the user's later star rating of a recommended item, mapped to 👍 (4-5), neutral (3), 👎 (1-2).
2. **Interaction-stream analysis**: day-level rating sequences; user-days are not browsing sessions.
3. **Provisional behavioural segments**: clustering does not establish customer personas.
4. **Lifecycle proxy**: quality by prior-rating count, not an observed shopping journey.
""")

code(r"""
fb_rows = []
for m in V.MODEL_ORDER:
    rated = [(u, i) for u in test_users for i in RECS[m][u][:10] if (u, i) in test_pairs]
    if not rated:
        fb_rows.append({"model": m, "rated_recommendations": 0}); continue
    rr = ds.test.set_index(["u", "i"]).loc[rated, "rating"]
    fb_rows.append({"model": m, "rated_recommendations": len(rr), "thumbs_up_share": (rr >= 4).mean(),
                    "neutral_share": (rr == 3).mean(), "thumbs_down_share": (rr <= 2).mean(), "mean_stars": rr.mean()})
feedback = pd.DataFrame(fb_rows)
base_rates = {"thumbs_up_share": float((ds.test.rating >= 4).mean()), "neutral_share": float((ds.test.rating == 3).mean()),
              "thumbs_down_share": float((ds.test.rating <= 2).mean()), "mean_stars": float(ds.test.rating.mean())}
R["explicit_feedback"] = {"by_model": feedback.to_dict(orient="records"), "test_base_rates": base_rates}
save_table(feedback, "explicit_feedback_proxy"); display(feedback); base_rates
""")

code(r"""
# Interaction-stream ("clickstream" proxy) analysis on the full cleaned data (computed in Section 2)
R["stream"] = stream
stream
""")

code(r"""
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
pf = uf_te.loc[test_users, ["user_n_ratings", "user_mean_rating", "user_rating_std", "user_hist_logpop_mean", "user_tenure_days", "user_days_since_last"]].copy()
pf["user_n_ratings"] = np.log1p(pf["user_n_ratings"]); pf["user_tenure_days"] = np.log1p(pf["user_tenure_days"]); pf["user_days_since_last"] = np.log1p(pf["user_days_since_last"])
Z = StandardScaler().fit_transform(pf)
sil = {k: silhouette_score(Z, KMeans(k, n_init=10, random_state=cfg.seed).fit_predict(Z), sample_size=3000, random_state=cfg.seed) for k in range(3, 7)}
k_best = max(sil, key=sil.get)
km = KMeans(k_best, n_init=10, random_state=cfg.seed).fit(Z)
prof = uf_te.loc[test_users, ["user_n_ratings", "user_mean_rating", "user_rating_std", "user_hist_logpop_mean", "user_tenure_days", "user_days_since_last"]].assign(persona=km.labels_)
summary = prof.groupby("persona").median().assign(n_users=prof.groupby("persona").size(), share=prof.groupby("persona").size() / len(prof))
print("silhouette by k:", {k: round(v, 3) for k, v in sil.items()}, "-> k =", k_best)

def name_persona(r, overall):
    # Rule-based labels from cluster medians ("reviewer": a rating does not prove a purchase)
    volume = ("Power reviewer" if r.user_n_ratings >= overall.user_n_ratings * 2
              else ("Occasional reviewer" if r.user_n_ratings <= overall.user_n_ratings else "Regular reviewer"))
    tone = ("critical" if r.user_mean_rating < overall.user_mean_rating - 0.4
            else ("enthusiast" if r.user_mean_rating >= 4.7 else "balanced"))
    taste = "mainstream taste" if r.user_hist_logpop_mean >= overall.user_hist_logpop_mean else "niche taste"
    recency = ("recently active (<= 60 days)" if r.user_days_since_last <= 60
               else ("lapsed (> 180 days)" if r.user_days_since_last > 180 else "intermittent (60-180 days)"))
    return f"{volume}, {tone}, {taste}, {recency}"

overall = prof.drop(columns="persona").median()
summary["persona_name"] = [name_persona(r, overall) for _, r in summary.iterrows()]
users_df["persona"] = users_df["u"].map(pd.Series(km.labels_, index=test_users))
pers_perf = []
for p_, g in users_df.groupby("persona"):
    row = {"persona": p_, "persona_name": summary.loc[p_, "persona_name"], "n_users": len(g)}
    for m in ("Popularity", "Item-kNN CF", "Attentive neural (DL)", "Hybrid LTR (GBM)"):
        d = PU[10][m].set_index("u").loc[g["u"]]
        row[f"ndcg_{m}"] = d["ndcg"].mean(); row[f"hit_{m}"] = d["hit"].mean()
    pers_perf.append(row)
pers_perf = pd.DataFrame(pers_perf)
R["personas"] = {"silhouette": sil, "k": k_best, "profiles": summary.reset_index().to_dict(orient="records"), "performance": pers_perf.to_dict(orient="records")}
save_table(summary.reset_index(), "personas"); save_table(pers_perf, "persona_performance")
display(summary); pers_perf
""")

code(r"""
# User-journey mapping: lifecycle stage = number of prior ratings at the test cut-off
stage_bins = [0, 4, 9, 19, np.inf]; stage_labels = ["3-4 ratings (onboarding)", "5-9 (developing)", "10-19 (established)", "20+ (loyal)"]
users_df["stage"] = pd.cut(users_df["n_hist"], stage_bins, labels=stage_labels)
journey = []
for st, g in users_df.groupby("stage", observed=True):
    row = {"stage": st, "n_users": len(g)}
    for m in V.MODEL_ORDER:
        row[m] = PU[10][m].set_index("u").loc[g["u"], "ndcg"].mean()
    journey.append(row)
journey = pd.DataFrame(journey)
R["journey"] = journey.to_dict(orient="records")
fig, ax = plt.subplots(figsize=(11, 3.8))
for m in V.MODEL_ORDER:
    ax.plot(journey["stage"].astype(str), journey[m], marker="o", ms=5, color=V.MODEL_COLORS[m], label=m)
ax.set(title="Ranking quality by prior-rating count", ylabel="NDCG@10", xlabel="History stage (prior ratings)")
ax.legend(ncol=2, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
fig.tight_layout(); V.save(fig, "05_user_journey"); plt.show()
save_table(journey, "user_journey")
""")

# =============================================================================== 6. case studies
md(r"""
## 6. Case studies & failure-mode analysis

Case studies are selected **by rule** (not by hand) from the treatment model's real test
outcomes so the selection is reproducible: (A) success = highest-confidence positive hit;
(B) failure = recommended item later rated 1★; (C) edge case = user with the shortest
history who still received a hit; (D) controversial = recommended item with the most
polarised rating distribution. User IDs are hashed before display.
""")

code(r"""
c_h = cand_test.copy()
c_h["rank"] = c_h.groupby("u")["p_hybrid"].rank(ascending=False, method="first")
top10 = c_h[c_h["rank"] <= 10].merge(ds.test[["u", "i", "rating"]], on=["u", "i"], how="left")
cases = {}
succ = top10[top10["rating"] >= 4].sort_values("p_hybrid", ascending=False).iloc[0]
cases["A_success"] = succ
fail = top10[top10["rating"] == 1].sort_values("p_hybrid", ascending=False)
cases["B_failure"] = fail.iloc[0] if len(fail) else None
used_users = {int(succ["u"])} | ({int(fail.iloc[0]["u"])} if len(fail) else set())
edge = top10[top10["rating"].notna() & ~top10["u"].isin(used_users)].sort_values(
    ["user_n_ratings", "p_hybrid"], ascending=[True, False])
cases["C_edge_short_history"] = edge.iloc[0]
contro = top10[(top10["item_rating_std"] > 0) & (top10["item_log_pop"] > np.log1p(30))].sort_values("item_rating_std", ascending=False)
cases["D_controversial"] = contro.iloc[0]
item_ids = ds.item_ids

def history(u):
    h = trval[trval.u == u].sort_values("ts")
    return pd.DataFrame({"date": pd.to_datetime(h["ts"], unit="s").dt.date, "product": item_ids[h["i"]], "stars": h["rating"].astype(int)})

case_records = {}
for key, r in cases.items():
    if r is None:
        continue
    u, i = int(r["u"]), int(r["i"])
    hist = history(u)
    history_file = f"case_history_{key}.csv"
    slate_file = f"case_top10_{key}.csv"
    hist.to_csv(RESULT_DIR / history_file, index=False)
    slate = c_h[(c_h.u == u) & (c_h["rank"] <= 10)].sort_values("rank")[[
        "i", "rank", "p_hybrid", "knn_rank", "deep_rank", "pop_rank"
    ]].copy()
    slate["product"] = item_ids[slate["i"]]
    slate["observed_test_stars"] = slate["i"].map(ds.test[ds.test.u == u].set_index("i")["rating"])
    slate.to_csv(RESULT_DIR / slate_file, index=False)
    rec = {"user": anon(ds.user_ids[u]), "n_history": len(hist), "history_mean_stars": float(hist["stars"].mean()),
           "recommended_product": item_ids[i], "hybrid_rank": int(r["rank"]), "hybrid_probability": float(r["p_hybrid"]),
           "outcome_stars": None if pd.isna(r["rating"]) else int(r["rating"]),
           "item_train_ratings": int(round(np.expm1(r["item_log_pop"]))), "item_mean_rating": float(r["item_mean_rating_shrunk"]),
           "item_rating_std": float(r["item_rating_std"]), "knn_rank": int(r["knn_rank"]), "deep_rank": int(r["deep_rank"]),
           "pop_rank": int(r["pop_rank"]), "n_sources": int(r["n_sources"]),
           "history_tail": hist.tail(5).astype(str).to_dict(orient="records"),
           "full_history_file": history_file, "top10_file": slate_file}
    case_records[key] = rec
    print(f"\n=== {key} ==="); print({k: v for k, v in rec.items() if k != "history_tail"}); display(hist.tail(5))
R["case_studies"] = case_records
""")

code(r"""
# ---------- Failure-mode taxonomy: frequency and impact ----------
fm = {}
# 1. Cold-start (user): interactions in the test window by users unknown to the model
cold_users_test = ds.test_all[~ds.test_all["user_warm"]]
pop_top10 = set(item_ids[np.argsort(-item_pop)[:10]])
cold_hit = cold_users_test.groupby("user")["item"].apply(lambda s: len(set(s) & pop_top10) > 0)
fm["cold_start_user"] = {"share_of_test_interactions": ds.stats["test_share_cold_user_rows"], "n_cold_users": int(cold_hit.size),
                         "popularity_fallback_hit@10": float(cold_hit.mean()),
                         "note": "outside this fixed training core; popularity is the fallback evaluated here, not the only possible method"}
# 2. Cold-start (item): interactions with items outside the catalogue the models know
fm["cold_start_item"] = {"share_of_test_interactions": ds.stats["test_share_cold_item_rows"],
                         "share_warm_user_cold_item": ds.stats["test_share_warm_user_cold_item_rows"]}
# 3. Popularity bias
fm["popularity_bias"] = {m: {"mean_pop_recs": float(BA[m]["mean_pop"].mean()),
                             "ratio_vs_consumed": float(BA[m]["mean_pop"].mean() / R["actual_consumption_reference"]["mean_pop"]),
                             "long_tail_share": float(BA[m]["long_tail_share"].mean())} for m in V.MODEL_ORDER}
# 4. Filter bubble: similarity of recommendations to the user's own history vs similarity of what they actually rated next
def hist_sim(recs_u, u):
    h = seen_test.get(u, np.empty(0, int))
    if len(h) == 0 or len(recs_u) == 0: return np.nan
    return float(item_sim.block(recs_u, h).max(axis=1).mean())
actual_sim = np.nanmean([hist_sim(np.array(list(truth_te[u])), u) for u in test_users])
fm["filter_bubble"] = {"actual_next_items_similarity_to_history": float(actual_sim),
                       **{m: float(np.nanmean([hist_sim(RECS[m][u][:10], u) for u in test_users])) for m in V.MODEL_ORDER}}
# 5. Temporal drift: popularity shift between the training window and the test window
pop_train = pd.Series(np.bincount(ds.train["i"], minlength=nI))
pop_test_all = ds.test_all[ds.test_all.item_warm].groupby("item").size().reindex(item_ids, fill_value=0).to_numpy()
top100_train = set(np.argsort(-pop_train.to_numpy())[:100]); top100_test = set(np.argsort(-pop_test_all)[:100])
fm["temporal_drift"] = {"spearman_item_pop_train_vs_test": float(stats.spearmanr(pop_train, pop_test_all).statistic),
                        "top100_overlap_train_vs_test": len(top100_train & top100_test) / 100,
                        "weekly_hit_rate_treatment": weekly[weekly.arm == "treatment"]["mean"].round(4).tolist()}
# 6. Catastrophic failures: recommending an item the user then rates 1 star; users no model can serve
one_star = ds.test[ds.test.rating == 1].groupby("u")["i"].apply(set).to_dict()
fm["catastrophic"] = {m: float(np.mean([len(set(RECS[m][u][:10]) & one_star.get(u, set())) > 0 for u in test_users])) for m in V.MODEL_ORDER}
all_miss = np.all(np.stack([PU[10][m]["hit"].to_numpy() == 0 for m in V.MODEL_ORDER]), axis=0)
fm["catastrophic"]["share_users_missed_by_every_model"] = float(all_miss.mean())
# 7. System errors (integrity checks on every recommendation list)
sys_err = {}
for m in V.MODEL_ORDER:
    lists = RECS[m]
    sys_err[m] = {"empty_or_short_lists": int(sum(len(v) < 10 for v in lists.values())),
                  "duplicate_items": int(sum(len(set(v[:10])) < len(v[:10]) for v in lists.values())),
                  "already_seen_items_recommended": int(sum(len(set(v[:10]) & set(seen_test.get(u, []))) for u, v in lists.items())),
                  "users_missing": int(len(set(test_users) - set(lists)))}
nonfinite = {k: int((~np.isfinite(base_test[k].score(test_users[:500]))).sum()) for k in ("pop", "knn", "mf", "deep")}
fm["system_errors"] = {"list_integrity": sys_err, "non_finite_scores_sample500": nonfinite,
                       "rating_preds_out_of_range_after_clip": {r["model"]: r["n_pred_out_of_range_after_clip"] for r in R["accuracy"]}}
R["failure_modes"] = fm
pd.DataFrame(fm["popularity_bias"]).T
""")

code(r"""
print("Filter bubble:", json.dumps(fm["filter_bubble"], indent=1))
print("Catastrophic:", json.dumps(fm["catastrophic"], indent=1))
print("Temporal drift:", fm["temporal_drift"])
print("System errors:", json.dumps(fm["system_errors"], indent=1))
""")

# =============================================================================== 7. interpretability
md(r"""
## 7. Model interpretability

The hybrid learning-to-rank model (treatment) is explained with SHAP (TreeExplainer: exact
Shapley values for tree ensembles), LIME (local surrogate from perturbed inputs),
permutation importance, and feature-group ablation. The deep model is inspected through its
attention weights and embedding space, and the hybrid's marginal effects through partial
dependence plots.
""")

code(r"""
import shap
rng = np.random.default_rng(cfg.seed)
pos_idx = np.flatnonzero(cand_test["y"].to_numpy())
neg_idx = rng.choice(np.flatnonzero(~cand_test["y"].to_numpy()), size=3000, replace=False)
sample_idx = np.concatenate([pos_idx[:1000], neg_idx])
Xs = cand_test.iloc[sample_idx][H.HYBRID_FEATURES].reset_index(drop=True)
explainer = shap.TreeExplainer(hybrid.model)
shap_vals = explainer.shap_values(Xs)
shap_imp = pd.Series(np.abs(shap_vals).mean(0), index=H.HYBRID_FEATURES).sort_values(ascending=False)
R["shap_importance"] = shap_imp.to_dict()
shap.summary_plot(shap_vals, Xs, show=False, max_display=15, plot_size=(9, 6))
plt.title("SHAP summary (hybrid ranker, log-odds contributions)"); V.save(plt.gcf(), "07_shap_summary"); plt.show()
""")

code(r"""
# Force plot for case A (successful recommendation)
ca = cases["A_success"]
row = cand_test[(cand_test.u == ca["u"]) & (cand_test.i == ca["i"])][H.HYBRID_FEATURES]
sv = explainer.shap_values(row)
shap.force_plot(explainer.expected_value, sv[0], row.iloc[0].round(3), matplotlib=True, show=False, figsize=(16, 3), text_rotation=15)
V.save(plt.gcf(), "07_shap_force_case_A"); plt.show()
R["case_A_shap"] = dict(sorted(zip(H.HYBRID_FEATURES, sv[0].tolist()), key=lambda x: -abs(x[1]))[:8])
R["case_A_shap"]
""")

code(r"""
if cases.get("B_failure") is not None:
    cb = cases["B_failure"]
    row_b = cand_test[(cand_test.u == cb["u"]) & (cand_test.i == cb["i"])][H.HYBRID_FEATURES]
    sv_b = explainer.shap_values(row_b)
    shap.force_plot(explainer.expected_value, sv_b[0], row_b.iloc[0].round(3), matplotlib=True, show=False, figsize=(16, 3), text_rotation=15)
    V.save(plt.gcf(), "07_shap_force_case_B"); plt.show()
    R["case_B_shap"] = dict(sorted(zip(H.HYBRID_FEATURES, sv_b[0].tolist()), key=lambda x: -abs(x[1]))[:8])
    print(R["case_B_shap"])
""")

code(r"""
top_feat = shap_imp.index[0]
shap.dependence_plot(top_feat, shap_vals, Xs, show=False, interaction_index=None)
plt.title(f"SHAP dependence: {top_feat}"); V.save(plt.gcf(), "07_shap_dependence"); plt.show()
""")

code(r"""
from lime.lime_tabular import LimeTabularExplainer
bg = cand_val[H.HYBRID_FEATURES].sample(5000, random_state=cfg.seed).to_numpy()
predict_fn = lambda a: hybrid.model.predict_proba(pd.DataFrame(a, columns=H.HYBRID_FEATURES))
lime_exp = LimeTabularExplainer(bg, feature_names=H.HYBRID_FEATURES, class_names=["no interaction", "interaction"],
                                mode="classification", discretize_continuous=True, random_state=cfg.seed)
ex = lime_exp.explain_instance(row.iloc[0].to_numpy(), predict_fn, num_features=10, num_samples=3000)
fig = ex.as_pyplot_figure(); fig.set_size_inches(9, 4.5); plt.title("LIME local explanation - case A")
plt.tight_layout(); V.save(fig, "07_lime_case_A"); plt.show()
R["case_A_lime"] = ex.as_list()

# Agreement between SHAP and LIME on 30 random positive candidates (top-5 feature overlap + rank correlation)
agree = []
for j in rng.choice(pos_idx, 30, replace=False):
    x = cand_test.iloc[[j]][H.HYBRID_FEATURES]
    s_rank = pd.Series(np.abs(explainer.shap_values(x)[0]), index=H.HYBRID_FEATURES)
    e = lime_exp.explain_instance(x.iloc[0].to_numpy(), predict_fn, num_features=len(H.HYBRID_FEATURES), num_samples=2000)
    l_rank = pd.Series(0.0, index=H.HYBRID_FEATURES)
    for fid, w in e.as_map()[1]:
        l_rank.iloc[fid] = abs(w)
    agree.append({"top5_overlap": len(set(s_rank.nlargest(5).index) & set(l_rank.nlargest(5).index)) / 5,
                  "spearman": stats.spearmanr(s_rank, l_rank).statistic})
agree = pd.DataFrame(agree)
R["shap_lime_agreement"] = {"mean_top5_overlap": float(agree.top5_overlap.mean()), "mean_spearman": float(agree.spearman.mean())}
R["shap_lime_agreement"]
""")

code(r"""
from sklearn.inspection import permutation_importance
pi_idx = np.concatenate([pos_idx, rng.choice(np.flatnonzero(~cand_test["y"].to_numpy()), 20000, replace=False)])
Xp, yp = cand_test.iloc[pi_idx][H.HYBRID_FEATURES], cand_test.iloc[pi_idx]["y"].astype(int)
pi = permutation_importance(hybrid.model, Xp, yp, scoring="average_precision", n_repeats=5, random_state=cfg.seed, n_jobs=1)
perm = pd.DataFrame({"feature": H.HYBRID_FEATURES, "importance_mean": pi.importances_mean, "importance_std": pi.importances_std}).sort_values("importance_mean", ascending=False)
R["permutation_importance"] = perm.to_dict(orient="records")
fig, ax = plt.subplots(figsize=(8, 5))
top = perm.head(12)[::-1]
ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color=V.CATEGORICAL[0], height=0.6, error_kw={"ecolor": V.TEXT_2, "lw": 1})
ax.set(title="Permutation importance (drop in average precision, test candidates)", xlabel="Decrease in AP")
fig.tight_layout(); V.save(fig, "07_permutation_importance"); plt.show()
save_table(perm, "permutation_importance")
""")

code(r"""
# Feature ablation with the full candidate pool held FIXED. This does not remove a
# candidate generator: n_sources and the pool still contain information from that model.
abl_rows, abl_ndcg = [], {}
full_ndcg = PU[10]["Hybrid LTR (GBM)"].set_index("u")["ndcg"]
for grp, feats in H.FEATURE_GROUPS.items():
    keep = [f for f in H.HYBRID_FEATURES if f not in feats]
    m_ab = H.HybridRanker(features=keep).fit(cand_val, cand_val["y"].astype(int).to_numpy())
    r_ab = H.rank_candidates(cand_test, m_ab.predict_proba(cand_test), 10)
    d = X.per_user_ranking(r_ab, truth_te, 10).set_index("u")["ndcg"].reindex(full_ndcg.index)
    diff = d - full_ndcg
    abl_rows.append({"removed_group": grp, "n_features_removed": len(feats), "ndcg@10": d.mean(),
                     "delta_vs_full": diff.mean(),
                     "diff_ci_low": ST.bootstrap_ci(diff.to_numpy(), cfg.eval.n_bootstrap)[0],
                     "diff_ci_high": ST.bootstrap_ci(diff.to_numpy(), cfg.eval.n_bootstrap)[1],
                     "wilcoxon_p": float(stats.wilcoxon(d, full_ndcg).pvalue) if (diff != 0).any() else 1.0})
ablation = pd.DataFrame(abl_rows)
ablation["p_holm"] = multipletests(ablation["wilcoxon_p"], method="holm")[1]
ablation = ablation.sort_values("delta_vs_full")
R["ablation"] = {"full_ndcg@10": float(full_ndcg.mean()), "candidate_pool_fixed": True,
                 "rows": ablation.to_dict(orient="records")}
save_table(ablation, "ablation")
""")

code(r"""
from sklearn.inspection import PartialDependenceDisplay
pdp_feats = [f for f in shap_imp.index[:4]]
fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
PartialDependenceDisplay.from_estimator(hybrid.model, Xs, pdp_feats, ax=ax, kind="average", grid_resolution=30,
                                        response_method="decision_function", method="brute",
                                        line_kw={"color": V.CATEGORICAL[0], "lw": 2})
fig.suptitle("Partial dependence of interaction log-odds on the four leading features", x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); V.save(fig, "07_pdp"); plt.show()
""")

code(r"""
# Attention heatmap: deep model weights over the last 20 history positions
deep = base_test["deep"]
sample_users = rng.choice(test_users[[len(seen_test[u]) >= 10 for u in test_users]], 15, replace=False)
att = np.full((len(sample_users), deep.max_len), np.nan)
for r_, u in enumerate(sample_users):
    _, a = deep.attention(int(u))
    att[r_, -len(a):] = a
fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
sns.heatmap(att, ax=axes[0], cmap=V.SEQ_CMAP, cbar_kws={"label": "attention weight"},
            xticklabels=[f"t-{deep.max_len - 1 - j}" if j % 3 == 1 else "" for j in range(deep.max_len)],
            yticklabels=[anon(ds.user_ids[u]) for u in sample_users])
axes[0].set(title="Attention over history (15 sampled users; right = most recent)", xlabel="History position")
# mean attention by recency across all users with >= 20 history items
long_users = [u for u in test_users if len(seen_test[u]) >= deep.max_len]
mean_att = np.mean([deep.attention(int(u))[1] for u in long_users], axis=0)
axes[1].bar(np.arange(deep.max_len), mean_att, color=V.CATEGORICAL[0], width=0.7)
axes[1].set(title=f"Mean attention by position (n={len(long_users)} users)", xlabel="Position (19 = most recent)", ylabel="Mean weight")
fig.tight_layout(); V.save(fig, "07_attention"); plt.show()
R["attention"] = {"n_users": len(long_users), "mean_weight_last5": float(mean_att[-5:].sum()), "mean_weight_first5": float(mean_att[:5].sum()),
                  "uniform_reference_5": 5 / deep.max_len}
R["attention"]
""")

code(r"""
from sklearn.manifold import TSNE
top_items = np.argsort(-item_pop)[:3000]
emb_mf = base_test["mf"].item_embeddings[top_items]
emb_dl = deep.net.item_emb.weight.detach().numpy()[top_items]
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, emb, title in ((axes[0], emb_mf, "MF item factors"), (axes[1], emb_dl, "Deep model item embeddings")):
    xy = TSNE(2, random_state=cfg.seed, init="pca", perplexity=30).fit_transform(emb)
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=np.log1p(item_pop[top_items]), cmap="viridis", s=6, alpha=0.8)
    ax.set(title=f"t-SNE of {title} (3,000 most-rated items)", xticks=[], yticks=[]); ax.grid(False)
fig.colorbar(sc, ax=axes, label="log(1 + training ratings)")
V.save(fig, "07_tsne_embeddings"); plt.show()
# quantify: does embedding geometry encode popularity? (correlation of 1st t-SNE-free PCA axis / norm with popularity)
R["embedding_popularity_corr"] = {
    "mf_norm_vs_logpop_spearman": float(stats.spearmanr(np.linalg.norm(emb_mf, axis=1), np.log1p(item_pop[top_items])).statistic),
    "dl_norm_vs_logpop_spearman": float(stats.spearmanr(np.linalg.norm(emb_dl, axis=1), np.log1p(item_pop[top_items])).statistic),
}
R["embedding_popularity_corr"]
""")

md(r"""
### 7.1 Bias & fairness

The dataset contains **no demographic attributes**, so protected-group fairness (gender,
age, region) cannot be measured, and the analysis does not guess demographics from
behaviour. Fairness is assessed on the groups the data supports:
* **User side**: activity level, rating tendency (lenient vs critical raters), tenure.
* **Item side**: exposure share vs. consumption share by popularity decile (provider/item fairness).
* **Popularity bias** and **filter-bubble** metrics (Section 6) per model.
""")

code(r"""
users_df["tenure"] = pd.qcut(users_df["u"].map(uf_te["user_tenure_days"]).rank(method="first"), 3, labels=["short", "medium", "long"])
fair_rows = []
for attr in ("activity", "tendency", "tenure"):
    for m in V.MODEL_ORDER:
        d = PU[10][m].set_index("u")["ndcg"]
        groups = {g: d.loc[gg["u"]].to_numpy() for g, gg in users_df.groupby(attr, observed=True)}
        kw = stats.kruskal(*groups.values())
        means = {g: v.mean() for g, v in groups.items()}
        fair_rows.append({"attribute": attr, "model": m, **{f"ndcg[{g}]": v for g, v in means.items()},
                          "max_min_ratio": max(means.values()) / max(min(means.values()), 1e-9),
                          "kruskal_p": float(kw.pvalue)})
fair = pd.DataFrame(fair_rows)
fair["kruskal_p_holm"] = multipletests(fair["kruskal_p"], method="holm")[1]
R["fairness_users"] = fair.to_dict(orient="records")
save_table(fair, "fairness_user_groups")
fair[fair.model.isin(["Popularity", "Item-kNN CF", "Attentive neural (DL)", "Hybrid LTR (GBM)"])]
""")

code(r"""
# Item exposure by popularity; no seller IDs or demographic fairness are available.
dec = pd.qcut(pd.Series(item_pop).rank(method="first"), 10, labels=False)
consumed_share = ds.test["i"].map(dec).value_counts(normalize=True).reindex(range(10), fill_value=0)
exp_rows = {}
for m in V.MODEL_ORDER:
    allrec = np.concatenate([v[:10] for v in RECS[m].values()])
    exp_rows[m] = pd.Series(dec.to_numpy()[allrec]).value_counts(normalize=True).reindex(range(10), fill_value=0)
exposure = pd.DataFrame(exp_rows); exposure["actual consumption"] = consumed_share
R["exposure_by_decile"] = exposure.to_dict()
fig, ax = plt.subplots(figsize=(11, 4))
show = ["Popularity", "Item-kNN CF", "Attentive neural (DL)", "Hybrid LTR (GBM)"]
w = 0.18
for j, m in enumerate(show):
    ax.bar(np.arange(10) + (j - 1.5) * w, exposure[m], width=w - 0.02, color=V.MODEL_COLORS[m], label=m)
ax.plot(np.arange(10), exposure["actual consumption"], color=V.TEXT, marker="o", ms=5, lw=1.5, label="Actual test consumption")
ax.set(title="Item exposure vs. actual consumption by item-popularity decile", xlabel="Popularity decile (0 = least, 9 = most rated)", ylabel="Share of exposure")
ax.set_xticks(range(10)); ax.legend(ncol=2, fontsize=8)
fig.tight_layout(); V.save(fig, "07_exposure_fairness"); plt.show()
exposure.round(3)
""")

code(r"""
fig, ax = plt.subplots(figsize=(8.5, 5))
nd = ranking[ranking.K == 10].set_index("model")["ndcg"]
nov = beyond.set_index("model")["novelty"]
placed = []   # simple collision avoidance for direct labels
for m in sorted(V.MODEL_ORDER, key=lambda m: (nd[m], nov[m])):
    ax.scatter(nov[m], nd[m], s=70, color=V.MODEL_COLORS[m], edgecolor="white", linewidth=2, zorder=3)
    dy = 4
    while any(abs(nov[m] - x) < 0.9 and abs(nd[m] - y) < 0.0015 and abs(dy - d) < 10 for x, y, d in placed):
        dy -= 11
    placed.append((nov[m], nd[m], dy))
    ax.annotate(m, (nov[m], nd[m]), xytext=(6, dy), textcoords="offset points", fontsize=8.5, color=V.TEXT)
ax.set(title="Accuracy vs. novelty trade-off", xlabel="Novelty (mean self-information, bits)", ylabel="NDCG@10")
fig.tight_layout(); V.save(fig, "08_tradeoff"); plt.show()
""")

# =============================================================================== 8. export
md(r"""
## 8. Synthesis & export

All numbers in the Word report are read from `reports/results/results.json`, written below,
and checked against the tables. Prose and plot labels still require review after each run.
""")

code(r"""
def to_jsonable(o):
    if isinstance(o, dict): return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, float) and not np.isfinite(o): return None
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, (pd.Timestamp,)): return str(o)
    return o
R["runtime_minutes"] = (time.time() - T0) / 60
import importlib.metadata as package_metadata
from dataclasses import asdict
R["provenance"] = {
    "run_date": "2026-12-01", "configuration": asdict(cfg),
    "packages": {p: package_metadata.version(p) for p in (
        "numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "torch", "shap", "lime", "matplotlib", "nbclient")},
    "dataset_sha256": hashlib.sha256((ROOT / "data/ratings_Beauty.csv").read_bytes()).hexdigest(),
    "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted((ROOT / "src/recsys_eval").glob("*.py"))},
}
(RESULT_DIR / ("results_smoke.json" if SMOKE else "results.json")).write_text(json.dumps(to_jsonable(R), indent=1, default=str))
print("saved", RESULT_DIR / "results.json", f"| runtime {R['runtime_minutes']:.1f} min")
""")

nb = nbf.v4.new_notebook()
nb["cells"] = with_code_headings(cells)
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = ROOT / "notebooks" / "Case_Study_Part2_Evaluation.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out, len(nb.cells), "cells")
