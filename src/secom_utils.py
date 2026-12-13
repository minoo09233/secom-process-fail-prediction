"""노트북에서 같이 쓰는 함수 모음"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix

SEED = 42


def load_secom(data_dir="../data"):
    """센서 데이터 X, 불량 여부 y(불량=1), 측정 시각 ts를 돌려준다."""
    d = Path(data_dir)
    X = pd.read_csv(d / "secom.data", sep=r"\s+", header=None)
    X.columns = [f"S{i:03d}" for i in range(X.shape[1])]
    lab = pd.read_csv(d / "secom_labels.data", sep=" ", header=None, names=["y", "dt"], quotechar='"')
    y = (lab["y"] == 1).astype(int).values
    ts = pd.to_datetime(lab["dt"], format="%d/%m/%Y %H:%M:%S")
    return X, y, ts


class SensorFilter(BaseEstimator, TransformerMixin):
    """결측 비율이 miss_th를 넘거나 값이 하나뿐인 센서, 서로 |r| > corr_th인 중복 센서를 뺀다.
    기준은 fit에 들어온 데이터(학습 데이터)에서만 계산한다."""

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


def make_model(name):
    steps = [("filt", SensorFilter()), ("imp", SimpleImputer(strategy="median"))]
    if name == "LogReg":
        steps += [("sc", StandardScaler()),
                  ("clf", LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000))]
    elif name == "RandomForest":
        steps += [("clf", RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample",
                                                 min_samples_leaf=3, n_jobs=-1, random_state=SEED))]
    elif name == "HistGB":
        steps += [("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_depth=3,
                                                          class_weight="balanced", random_state=SEED))]
    else:
        raise ValueError(name)
    return Pipeline(steps)


def counts(y_true, p, th):
    """판정선 th에서 잡은 불량(tp), 놓친 불량(fn), 과검(fp), 맞게 통과(tn)"""
    tn, fp, fn, tp = confusion_matrix(y_true, (p >= th).astype(int), labels=[0, 1]).ravel()
    return dict(tp=int(tp), fn=int(fn), fp=int(fp), tn=int(tn))
