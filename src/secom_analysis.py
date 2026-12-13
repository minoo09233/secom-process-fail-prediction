"""SECOM 반도체 공정 데이터 불량 예측 — 4주 프로젝트 재현 스크립트
사용법: python secom_analysis.py <secom.data 경로> <secom_labels.data 경로> <출력 폴더>
"""
import sys, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from sklearn.base import BaseEstimator, TransformerMixin

warnings.filterwarnings("ignore")
SEED = 42
data_path, label_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
R = {}

# ---------- 1주차: EDA ----------
X = pd.read_csv(data_path, sep=r"\s+", header=None)
X.columns = [f"S{i:03d}" for i in range(X.shape[1])]
lab = pd.read_csv(label_path, sep=" ", header=None, names=["y", "dt"], quotechar='"')
y = (lab["y"] == 1).astype(int).values
ts = pd.to_datetime(lab["dt"], format="%d/%m/%Y %H:%M:%S")

miss = X.isna().mean()
nunique = X.nunique(dropna=True)
R["eda"] = {
    "n_samples": int(X.shape[0]), "n_sensors": int(X.shape[1]),
    "n_fail": int(y.sum()), "fail_rate_pct": round(100 * y.mean(), 2),
    "all_pass_baseline_accuracy_pct": round(100 * (1 - y.mean()), 2),
    "missing_cells_pct": round(100 * X.isna().values.mean(), 2),
    "sensors_with_any_missing": int((miss > 0).sum()),
    "sensors_missing_over_50pct": int((miss > 0.5).sum()),
    "constant_sensors": int((nunique <= 1).sum()),
    "period": f"{ts.min():%Y-%m-%d} ~ {ts.max():%Y-%m-%d}",
}
# 월별 불량률
monthly = pd.DataFrame({"m": ts.dt.to_period("M"), "y": y}).groupby("m")["y"].agg(["count", "mean"])
R["eda"]["monthly_fail_rate_pct"] = {str(k): [int(v["count"]), round(100 * v["mean"], 1)] for k, v in monthly.iterrows()}

# ---------- 2주차: 전처리 (train에서만 기준을 정함) ----------
class SensorFilter(BaseEstimator, TransformerMixin):
    """결측 50% 초과·상수·고상관(|r|>0.95) 센서 제거 — 기준은 fit 데이터에서만 계산"""
    def __init__(self, miss_th=0.5, corr_th=0.95):
        self.miss_th, self.corr_th = miss_th, corr_th
    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        keep = X.columns[(X.isna().mean() <= self.miss_th) & (X.nunique(dropna=True) > 1)]
        c = X[keep].corr().abs()
        upper = c.where(np.triu(np.ones(c.shape), 1).astype(bool))
        drop = [col for col in upper.columns if (upper[col] > self.corr_th).any()]
        self.keep_ = [k for k in keep if k not in drop]
        self.n_after_basic_, self.n_after_corr_ = len(keep), len(self.keep_)
        return self
    def transform(self, X):
        return pd.DataFrame(X)[self.keep_]

f_all = SensorFilter().fit(X)
R["preprocess_full_data"] = {
    "after_missing_constant_filter": f_all.n_after_basic_,
    "after_correlation_filter": f_all.n_after_corr_,
}

def make(model):
    steps = [("filt", SensorFilter()), ("imp", SimpleImputer(strategy="median"))]
    if model == "LogReg":
        steps += [("sc", StandardScaler()),
                  ("clf", LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000))]
    elif model == "RandomForest":
        steps += [("clf", RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample",
                                                 min_samples_leaf=3, n_jobs=-1, random_state=SEED))]
    else:
        steps += [("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_depth=3,
                                                          class_weight="balanced", random_state=SEED))]
    return Pipeline(steps)

def metrics(yt, p, th):
    pred = (p >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    return dict(tp=int(tp), fn=int(fn), fp=int(fp), tn=int(tn))

# ---------- 3주차: 모델링 — 5-fold 교차검증 ----------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof = {}
R["cv"] = {}
for name in ["LogReg", "RandomForest", "HistGB"]:
    p_oof = np.zeros(len(y)); aucs, aps = [], []
    for tr, te in skf.split(X, y):
        m = make(name).fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        p_oof[te] = p
        aucs.append(roc_auc_score(y[te], p)); aps.append(average_precision_score(y[te], p))
    oof[name] = p_oof
    R["cv"][name] = {"roc_auc": f"{np.mean(aucs):.3f} ± {np.std(aucs):.3f}",
                     "pr_auc": f"{np.mean(aps):.3f} ± {np.std(aps):.3f}",
                     "pr_auc_random_baseline": round(y.mean(), 3)}

# 누수(leakage) 검증: 전처리를 전체 데이터에 먼저 하고 + 상위 센서를 전체 라벨로 고른 뒤 CV
from sklearn.feature_selection import SelectKBest, f_classif
Xl = SimpleImputer(strategy="median").fit_transform(f_all.transform(X))
Xl = SelectKBest(f_classif, k=20).fit_transform(Xl, y)   # 전체 라벨을 본 선택 = 누수
leak_auc = []
for tr, te in skf.split(Xl, y):
    m = LogisticRegression(class_weight="balanced", max_iter=5000).fit(StandardScaler().fit(Xl[tr]).transform(Xl[tr]), y[tr])
    leak_auc.append(roc_auc_score(y[te], m.predict_proba(StandardScaler().fit(Xl[tr]).transform(Xl[te]))[:, 1]))
pk = []
for tr, te in skf.split(X, y):
    pipe = Pipeline([("filt", SensorFilter()), ("imp", SimpleImputer(strategy="median")),
                     ("k", SelectKBest(f_classif, k=20)), ("sc", StandardScaler()),
                     ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))]).fit(X.iloc[tr], y[tr])
    pk.append(roc_auc_score(y[te], pipe.predict_proba(X.iloc[te])[:, 1]))
R["leakage_check"] = {"leaky_select_then_cv_auc": f"{np.mean(leak_auc):.3f}",
                      "clean_select_inside_cv_auc": f"{np.mean(pk):.3f}"}

# 시간 순 검증: 앞 70%로 학습, 뒤 30%로 평가 (실제 라인처럼 미래 예측)
order = np.argsort(ts.values); cut = int(0.7 * len(y))
tr_i, te_i = order[:cut], order[cut:]
R["time_split"] = {"train_fail_rate_pct": round(100 * y[tr_i].mean(), 1),
                   "test_fail_rate_pct": round(100 * y[te_i].mean(), 1)}
for name in ["LogReg", "RandomForest", "HistGB"]:
    m = make(name).fit(X.iloc[tr_i], y[tr_i])
    p = m.predict_proba(X.iloc[te_i])[:, 1]
    R["time_split"][name] = {"roc_auc": round(roc_auc_score(y[te_i], p), 3),
                             "pr_auc": round(average_precision_score(y[te_i], p), 3)}

# 품질 관점 임계값: 불량 놓침(FN) 비용을 과검(FP)의 10배로 둔 경우
best = max(R["cv"], key=lambda k: float(R["cv"][k]["roc_auc"].split()[0]))
p = oof[best]
R["threshold"] = {"model": best}
R["threshold"]["default_0.5"] = metrics(y, p, 0.5)
costs = []
for th in np.linspace(0.01, 0.99, 99):
    c = metrics(y, p, th); costs.append((10 * c["fn"] + c["fp"], th, c))
cmin = min(costs, key=lambda t: t[0])
R["threshold"]["cost_optimal"] = {"threshold": round(cmin[1], 2), **cmin[2],
                                  "recall_pct": round(100 * cmin[2]["tp"] / y.sum(), 1),
                                  "flagged_pct_of_all": round(100 * (cmin[2]["tp"] + cmin[2]["fp"]) / len(y), 1)}
# 불량 80%를 잡으려면 얼마나 과검해야 하나
for target in [0.5, 0.8]:
    ths = sorted(set(np.round(p, 6)), reverse=True)
    for th in ths:
        c = metrics(y, p, th)
        if c["tp"] / y.sum() >= target:
            R["threshold"][f"recall_{int(target*100)}pct"] = {**c, "flagged_pct_of_all": round(100 * (c["tp"] + c["fp"]) / len(y), 1)}
            break

# ---------- 4주차: 핵심 센서 + 안정성 검증 + SPC ----------
from sklearn.inspection import permutation_importance
tops = []
for k, (tr, te) in enumerate(skf.split(X, y)):
    m = make("RandomForest").fit(X.iloc[tr], y[tr])
    imp = pd.Series(m.named_steps["clf"].feature_importances_, index=m.named_steps["filt"].keep_)
    tops.append(set(imp.nlargest(10).index))
from collections import Counter
cnt = Counter(s for t in tops for s in t)
R["top_sensor_stability"] = {"appears_in_all_5_folds": sorted([s for s, c in cnt.items() if c == 5]),
                             "appears_in_>=3_folds": sorted([s for s, c in cnt.items() if c >= 3]),
                             "unique_sensors_in_any_top10": len(cnt)}
m_full = make("RandomForest").fit(X, y)
imp_full = pd.Series(m_full.named_steps["clf"].feature_importances_, index=m_full.named_steps["filt"].keep_).nlargest(10)
# 단변량 효과: 상위 센서의 불량/양품 중앙값 차이
uni = {}
for s in imp_full.index:
    a, b = X.loc[y == 1, s].dropna(), X.loc[y == 0, s].dropna()
    from scipy.stats import mannwhitneyu
    uni[s] = {"rf_importance": round(float(imp_full[s]), 4), "median_fail": round(float(a.median()), 4),
              "median_pass": round(float(b.median()), 4), "mannwhitney_p": float(f"{mannwhitneyu(a, b).pvalue:.2e}"),
              "missing_pct": round(100 * X[s].isna().mean(), 1)}
R["top10_sensors_full_fit"] = uni

# SPC: 상위 1번 센서, 양품 기준 ±3σ 관리한계 (앞 30% 구간을 기준선으로)
s1 = imp_full.index[0]
ser = X[s1].iloc[order].reset_index(drop=True); yy = y[order]
base = ser.iloc[: int(0.3 * len(ser))][yy[: int(0.3 * len(ser))] == 0].dropna()
mu, sd = base.mean(), base.std()
ucl, lcl = mu + 3 * sd, mu - 3 * sd
ooc = ((ser > ucl) | (ser < lcl))
R["spc"] = {"sensor": s1, "center": round(mu, 4), "UCL": round(ucl, 4), "LCL": round(lcl, 4),
            "out_of_control_points": int(ooc.sum()),
            "fail_rate_when_out_of_control_pct": round(100 * yy[ooc.values].mean(), 1) if ooc.sum() else None,
            "fail_rate_when_in_control_pct": round(100 * yy[(~ooc & ser.notna()).values].mean(), 1)}

# ---------- 그림 ----------
plt.rcParams["font.size"] = 10
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.hist(miss.values * 100, bins=40, color="#4C6EF5")
ax.set_xlabel("Missing ratio per sensor (%)"); ax.set_ylabel("# sensors"); ax.set_title("SECOM: missing values per sensor")
fig.tight_layout(); fig.savefig(out / "fig1_missing.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 3.4))
ax.plot(ser.index, ser.values, ".", ms=3, color="#888", label="pass")
ax.plot(np.where(yy == 1)[0], ser.values[yy == 1], "x", ms=5, color="#E03131", label="fail")
for v, l in [(ucl, "UCL"), (mu, "CL"), (lcl, "LCL")]:
    ax.axhline(v, ls="--" if l != "CL" else "-", color="#1C7ED6", lw=1); ax.text(len(ser), v, f" {l}", va="center", color="#1C7ED6")
ax.set_title(f"Control chart of top sensor {s1} (time order)"); ax.set_xlabel("production order"); ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig(out / "fig2_spc.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.6))
ax.barh(imp_full.index[::-1], imp_full.values[::-1], color="#4C6EF5")
ax.set_title("Top 10 sensors (RandomForest importance)"); fig.tight_layout(); fig.savefig(out / "fig3_top10.png", dpi=150); plt.close(fig)

(out / "results.json").write_text(json.dumps(R, ensure_ascii=False, indent=2, default=str))
print(json.dumps(R, ensure_ascii=False, indent=2, default=str))
