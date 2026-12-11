import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

warnings.filterwarnings("ignore")

DROP_COLS = [
    "id",
    "Название игры",
    "Платформа",
    "Цена в евро",
    "Цена в фунтах",
    "Бюджет издателя (тыс.)",
]

CAT_COLS = ["Жанр", "Игровой движок"]
NUMERIC_COLS = [
    "Год выпуска",
    "Инди-игра",
    "Размер команды",
    "Цена в долларах",
    "Многопользовательский режим",
    "Ранний доступ",
    "Поддержка контроллеров",
    "Количество поддерживаемых языков",
    "Размер игры (ГБ)",
    "Добавления в список желаемого (тыс.)",
    "Просмотры трейлера (тыс.)",
    "Возрастное ограничение",
]
RAW_SKEWED_COLS = [
    "Размер команды",
    "Размер игры (ГБ)",
    "Добавления в список желаемого (тыс.)",
    "Просмотры трейлера (тыс.)",
]
CONT_FOR_SPLINES = [
    "Год выпуска",
    "Цена в долларах",
    "Количество поддерживаемых языков",
    "log_Размер команды",
    "log_Размер игры (ГБ)",
    "log_Добавления в список желаемого (тыс.)",
    "log_Просмотры трейлера (тыс.)",
]


def preprocess_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).copy()
    if "target" in d.columns:
        d = d.drop(columns=["target"])

    for col in NUMERIC_COLS:
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce").astype(float)

    # Очистка явных аномалий -> NaN
    d.loc[(d["Год выпуска"] < 2012) | (d["Год выпуска"] > 2025), "Год выпуска"] = np.nan
    d.loc[(d["Размер команды"] <= 0) | (d["Размер команды"] > 1000), "Размер команды"] = np.nan
    d.loc[(d["Цена в долларах"] < 0) | (d["Цена в долларах"] > 100), "Цена в долларах"] = np.nan
    d.loc[
        (d["Количество поддерживаемых языков"] <= 0)
        | (d["Количество поддерживаемых языков"] > 50),
        "Количество поддерживаемых языков",
    ] = np.nan
    d.loc[(d["Размер игры (ГБ)"] <= 0) | (d["Размер игры (ГБ)"] > 500), "Размер игры (ГБ)"] = np.nan
    d.loc[
        (d["Добавления в список желаемого (тыс.)"] < 0)
        | (d["Добавления в список желаемого (тыс.)"] > 5000),
        "Добавления в список желаемого (тыс.)",
    ] = np.nan
    d.loc[
        (d["Просмотры трейлера (тыс.)"] < 0)
        | (d["Просмотры трейлера (тыс.)"] > 50000),
        "Просмотры трейлера (тыс.)",
    ] = np.nan

    for col in RAW_SKEWED_COLS:
        d[f"log_{col}"] = np.log1p(d[col])
    d = d.drop(columns=RAW_SKEWED_COLS)

    d["is_free"] = (d["Цена в долларах"] == 0).astype(float)
    d.loc[d["Цена в долларах"].isna(), "is_free"] = np.nan

    d["Жанр"] = d["Жанр"].fillna("Unknown").astype(str)
    d["Игровой движок"] = d["Игровой движок"].fillna("Unknown").astype(str)
    return d


def fit_and_predict_fold(X_tr, y_tr, X_va, X_te, num_cols, cont_idx):
    enc = ColumnTransformer(
        [
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ]
    )
    X_tr_e = enc.fit_transform(X_tr)
    X_va_e = enc.transform(X_va)
    X_te_e = enc.transform(X_te) if X_te is not None else None

    imp = IterativeImputer(estimator=BayesianRidge(), max_iter=15, random_state=42)
    X_tr_i = imp.fit_transform(X_tr_e)
    X_va_i = imp.transform(X_va_e)
    X_te_i = imp.transform(X_te_e) if X_te_e is not None else None

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr_i)
    X_va_s = sc.transform(X_va_i)
    X_te_s = sc.transform(X_te_i) if X_te_i is not None else None

    m_lr = LogisticRegression(C=0.1, max_iter=1000)
    m_lr.fit(X_tr_s, y_tr)

    sp = ColumnTransformer(
        [("spl", SplineTransformer(n_knots=5, degree=3, include_bias=False), cont_idx)],
        remainder="passthrough",
    )
    sc_sp = StandardScaler()
    X_tr_sp = sc_sp.fit_transform(sp.fit_transform(X_tr_i))
    X_va_sp = sc_sp.transform(sp.transform(X_va_i))
    X_te_sp = sc_sp.transform(sp.transform(X_te_i)) if X_te_i is not None else None
    m_sp = LogisticRegression(C=0.05, max_iter=1000)
    m_sp.fit(X_tr_sp, y_tr)

    m_gb = GradientBoostingClassifier(
        n_estimators=220, learning_rate=0.03, max_depth=3, subsample=0.8, random_state=42
    )
    m_gb.fit(X_tr_i, y_tr)

    m_hgb = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.03,
        max_leaf_nodes=12,
        min_samples_leaf=30,
        l2_regularization=5.0,
        random_state=42,
    )
    m_hgb.fit(X_tr_i, y_tr)

    m_rf = RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=5, random_state=42, n_jobs=-1
    )
    m_rf.fit(X_tr_i, y_tr)

    va_out = {
        "LogReg": m_lr.predict_proba(X_va_s)[:, 1],
        "SplineLogReg": m_sp.predict_proba(X_va_sp)[:, 1],
        "GBDT": m_gb.predict_proba(X_va_i)[:, 1],
        "HGB": m_hgb.predict_proba(X_va_i)[:, 1],
        "RandomForest": m_rf.predict_proba(X_va_i)[:, 1],
    }

    te_out = None
    if X_te is not None:
        te_out = {
            "LogReg": m_lr.predict_proba(X_te_s)[:, 1],
            "SplineLogReg": m_sp.predict_proba(X_te_sp)[:, 1],
            "GBDT": m_gb.predict_proba(X_te_i)[:, 1],
            "HGB": m_hgb.predict_proba(X_te_i)[:, 1],
            "RandomForest": m_rf.predict_proba(X_te_i)[:, 1],
        }
    return va_out, te_out


def train_full_pipeline(train_path="train.csv", test_path="test.csv"):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path) if test_path else None

    X = preprocess_features(train)
    y = train["target"].values
    X_test = preprocess_features(test) if test is not None else None

    num_cols = [c for c in X.columns if c not in CAT_COLS]
    cont_idx = [num_cols.index(c) for c in CONT_FOR_SPLINES]

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    names = ["LogReg", "SplineLogReg", "GBDT", "HGB", "RandomForest"]
    oofs = {k: np.zeros(len(X)) for k in names}
    preds = {k: np.zeros(len(X_test)) for k in names} if X_test is not None else None

    for tr_idx, va_idx in skf.split(X, y):
        va_out, te_out = fit_and_predict_fold(
            X.iloc[tr_idx], y[tr_idx], X.iloc[va_idx], X_test, num_cols, cont_idx
        )
        for k in names:
            oofs[k][va_idx] = va_out[k]
            if preds is not None:
                preds[k] += te_out[k] / skf.n_splits

    weights = {"SplineLogReg": 0.50, "LogReg": 0.30, "GBDT": 0.15, "HGB": 0.05}
    oof_blend = sum(w * oofs[k] for k, w in weights.items())

    metrics = {k: round(float(roc_auc_score(y, oofs[k])), 5) for k in names}
    metrics["Ensemble"] = round(float(roc_auc_score(y, oof_blend)), 5)

    thresholds = np.linspace(0.15, 0.85, 71)
    f1s = [f1_score(y, (oof_blend >= t).astype(int)) for t in thresholds]
    best_idx = int(np.argmax(f1s))
    best_threshold = round(float(thresholds[best_idx]), 2)
    best_f1 = round(float(f1s[best_idx]), 4)

    print("=== 10-Fold CV ROC-AUC ===")
    for k, v in metrics.items():
        print(f"  {k:15s}: {v:.5f}")
    print(f"Optimal UI threshold (F1): {best_threshold} (F1={best_f1})")

    if test is not None and preds is not None:
        test_blend = sum(w * preds[k] for k, w in weights.items())
        sub = pd.DataFrame({"id": test["id"], "target": np.clip(test_blend, 0.0, 1.0)})
        sub.to_csv("submission.csv", index=False)
        print(f"Saved submission.csv ({len(sub)} rows, mean={sub['target'].mean():.4f})")

    enc = ColumnTransformer(
        [
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ]
    )
    X_e = enc.fit_transform(X)
    imp = IterativeImputer(estimator=BayesianRidge(), max_iter=15, random_state=42)
    X_i = imp.fit_transform(X_e)
    sc = StandardScaler()
    X_s = sc.fit_transform(X_i)

    m_lr = LogisticRegression(C=0.1, max_iter=1000).fit(X_s, y)

    sp = ColumnTransformer(
        [("spl", SplineTransformer(n_knots=5, degree=3, include_bias=False), cont_idx)],
        remainder="passthrough",
    )
    sc_sp = StandardScaler()
    X_sp = sc_sp.fit_transform(sp.fit_transform(X_i))
    m_sp = LogisticRegression(C=0.05, max_iter=1000).fit(X_sp, y)

    m_gb = GradientBoostingClassifier(
        n_estimators=220, learning_rate=0.03, max_depth=3, subsample=0.8, random_state=42
    ).fit(X_i, y)

    m_hgb = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.03,
        max_leaf_nodes=12,
        min_samples_leaf=30,
        l2_regularization=5.0,
        random_state=42,
    ).fit(X_i, y)

    feature_names = list(num_cols) + list(
        enc.named_transformers_["cat"].get_feature_names_out(CAT_COLS)
    )

    bundle = {
        "enc": enc,
        "imp": imp,
        "sc": sc,
        "sp": sp,
        "sc_sp": sc_sp,
        "m_lr": m_lr,
        "m_sp": m_sp,
        "m_gb": m_gb,
        "m_hgb": m_hgb,
        "weights": weights,
        "feature_names": feature_names,
        "metrics": metrics,
        "threshold": best_threshold,
        "best_f1": best_f1,
        "genres": sorted(train["Жанр"].dropna().unique().tolist()),
        "engines": sorted(train["Игровой движок"].dropna().unique().tolist()),
        "age_ratings": sorted([int(x) for x in train["Возрастное ограничение"].dropna().unique().tolist()]),
    }
    joblib.dump(bundle, "model_bundle.joblib")
    print("Saved model_bundle.joblib")
    return bundle


if __name__ == "__main__":
    train_full_pipeline()