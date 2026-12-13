import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

RANDOM_SEED = 42
N_SPLITS = 10
SEEDS = [42, 777, 2026]

W_COL = "Добавления в список желаемого (тыс.)"
T_COL = "Просмотры трейлера (тыс.)"
P_COL = "Цена в долларах"
B_COL = "Бюджет издателя (тыс.)"

NUMERIC_COLS = [
    "Год выпуска",
    "Инди-игра",
    "Размер команды",
    P_COL,
    "Многопользовательский режим",
    "Ранний доступ",
    "Поддержка контроллеров",
    "Количество поддерживаемых языков",
    "Размер игры (ГБ)",
    W_COL,
    T_COL,
    "Возрастное ограничение",
    B_COL,
]

LOG_COLS = [
    "Размер команды",
    "Размер игры (ГБ)",
    W_COL,
    T_COL,
    B_COL,
]

CAT_COLS = ["Жанр", "Игровой движок"]
DROP_BASE = ["id", "Название игры", "Платформа", "Цена в евро", "Цена в фунтах", "target"]
NOISE_DROP = {"Год выпуска", "Возрастное ограничение", "Название игры"}

MODEL_NAMES = ["LogReg", "SplineLogReg", "CatBoost_d4", "CatBoost_d1"]
ENSEMBLE_WEIGHTS = np.array([0.40, 0.35, 0.13, 0.12], dtype=float)


def to_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def compute_currency_rates(df_all: pd.DataFrame) -> tuple[float, float]:
    u = pd.to_numeric(df_all.get(P_COL, pd.Series(dtype=float)), errors="coerce")
    e = pd.to_numeric(df_all.get("Цена в евро", pd.Series(dtype=float)), errors="coerce")
    g = pd.to_numeric(df_all.get("Цена в фунтах", pd.Series(dtype=float)), errors="coerce")
    vu = (u > 0) & (u <= 100)
    ve = vu & (e > 0) & (e <= 100)
    vg = vu & (g > 0) & (g <= 100)
    rate_eur = float((u[ve] / e[ve]).median()) if ve.any() else 1.09
    rate_gbp = float((u[vg] / g[vg]).median()) if vg.any() else 1.27
    return rate_eur, rate_gbp


def clean_anomalies(
    df: pd.DataFrame,
    rate_eur_usd: float = 1.09,
    rate_gbp_usd: float = 1.27,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    if "Цена в евро" in df.columns:
        eur = pd.to_numeric(df["Цена в евро"], errors="coerce").astype(float)
    else:
        eur = pd.Series(np.nan, index=df.index, dtype=float)

    if "Цена в фунтах" in df.columns:
        gbp = pd.to_numeric(df["Цена в фунтах"], errors="coerce").astype(float)
    else:
        gbp = pd.Series(np.nan, index=df.index, dtype=float)

    d = df.drop(columns=[c for c in DROP_BASE if c in df.columns]).copy()

    for col in NUMERIC_COLS:
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce").astype(float)
        else:
            d[col] = np.nan

    for col in CAT_COLS:
        if col not in d.columns:
            d[col] = "Unknown"

    anom_rules = [
        ("Год выпуска", (d["Год выпуска"] < 2012) | (d["Год выпуска"] > 2025)),
        ("Размер команды", (d["Размер команды"] <= 0) | (d["Размер команды"] > 1000)),
        (P_COL, (d[P_COL] < 0) | (d[P_COL] > 100)),
        (
            "Количество поддерживаемых языков",
            (d["Количество поддерживаемых языков"] <= 0)
            | (d["Количество поддерживаемых языков"] > 50),
        ),
        ("Размер игры (ГБ)", (d["Размер игры (ГБ)"] <= 0) | (d["Размер игры (ГБ)"] > 500)),
        (W_COL, (d[W_COL] < 0) | (d[W_COL] > 5000)),
        (T_COL, (d[T_COL] < 0) | (d[T_COL] > 50000)),
        (B_COL, (d[B_COL] <= 0) | (d[B_COL] > 100000)),
    ]

    n_anom = np.zeros(len(d), dtype=float)
    for col, mask in anom_rules:
        # В исходном пайплайне n_anom считался по 7 базовым колонкам (без бюджета)
        if col != B_COL:
            n_anom += mask.fillna(False).values.astype(float)
        d.loc[mask, col] = np.nan

    need_usd = d[P_COL].isna()
    ok_eur = (eur >= 0) & (eur <= 100)
    d.loc[need_usd & ok_eur, P_COL] = eur[need_usd & ok_eur] * rate_eur_usd

    need_usd = d[P_COL].isna()
    ok_gbp = (gbp >= 0) & (gbp <= 100)
    d.loc[need_usd & ok_gbp, P_COL] = gbp[need_usd & ok_gbp] * rate_gbp_usd

    n_na = d[NUMERIC_COLS].isna().sum(axis=1).values.astype(float)
    return d, n_anom, n_na


def prepare_log_frame(df_clean: pd.DataFrame) -> pd.DataFrame:
    df_log = df_clean[NUMERIC_COLS + CAT_COLS].copy()
    for col in LOG_COLS:
        df_log[col] = np.log(np.clip(df_log[col], 0.05, None))
    df_log["is_free"] = (df_log[P_COL] == 0).astype(float)
    df_log.loc[df_log[P_COL].isna(), "is_free"] = np.nan
    for c in CAT_COLS:
        df_log[c] = df_log[c].fillna("Unknown").astype(str)
    return df_log


def fit_genre_stats(df_imp: pd.DataFrame, genres_arr: np.ndarray) -> dict:
    stats = {}
    for col, short in [(W_COL, "wish"), (T_COL, "trailer"), (P_COL, "price")]:
        s = pd.Series(df_imp[col].values)
        g_series = pd.Series(genres_arr)
        per_genre = {}
        for g_name, grp in s.groupby(g_series):
            vals = np.sort(grp.values.astype(float))
            med = float(np.median(vals))
            std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 1.0
            if std == 0.0 or np.isnan(std):
                std = 1.0
            per_genre[str(g_name)] = {"median": med, "std": std, "sorted": vals}
        all_vals = np.sort(s.values.astype(float))
        g_std_all = float(np.std(all_vals, ddof=1)) if len(all_vals) > 1 else 1.0
        stats[short] = {
            "per_genre": per_genre,
            "global": {
                "median": float(np.median(all_vals)),
                "std": g_std_all if g_std_all > 0 else 1.0,
                "sorted": all_vals,
            },
        }
    return stats


def add_engineered_features(
    df_imp: pd.DataFrame,
    raw_clean: pd.DataFrame,
    genres_arr: np.ndarray,
    n_anom: np.ndarray,
    n_na: np.ndarray,
    genre_stats: dict | None = None,
) -> pd.DataFrame:
    df = df_imp.copy()
    na_w = raw_clean[W_COL].isna().astype(float).values
    na_t = raw_clean[T_COL].isna().astype(float).values
    na_b = raw_clean[B_COL].isna().astype(float).values

    df["na_w"] = na_w
    df["na_t"] = na_t
    df["na_w_x_wish"] = na_w * df[W_COL]
    df["na_t_x_trailer"] = na_t * df[T_COL]
    df["na_b"] = na_b
    df["na_b_x_budget"] = na_b * df[B_COL]
    df["wish_minus_trailer"] = df[W_COL] - df[T_COL]
    df["n_anom"] = n_anom
    df["n_na_total"] = n_na
    df["wish_x_trailer"] = df[W_COL] * df[T_COL]
    df["wish_minus_team"] = df[W_COL] - df["Размер команды"]
    df["price_x_indie"] = df[P_COL] * df["Инди-игра"]
    df["wish_x_free"] = df[W_COL] * df["is_free"]

    if genre_stats is None:
        # Точный расчёт на выборке train+test (воспроизводимость 0.893939)
        for col, short in [(W_COL, "wish"), (T_COL, "trailer"), (P_COL, "price")]:
            s = pd.Series(df[col].values)
            g_med = s.groupby(genres_arr).transform("median")
            g_std = s.groupby(genres_arr).transform("std").replace(0, 1.0).fillna(1.0)
            df[f"{short}_z_genre"] = ((s - g_med) / g_std).values
            df[f"{short}_pct_genre"] = s.groupby(genres_arr).rank(pct=True).values
    else:
        # Инференс на 1 или N новых играх относительно распределений train
        for col, short in [(W_COL, "wish"), (T_COL, "trailer"), (P_COL, "price")]:
            vals = df[col].values.astype(float)
            z_out = np.zeros(len(vals), dtype=float)
            pct_out = np.zeros(len(vals), dtype=float)
            st_map = genre_stats[short]["per_genre"]
            st_glob = genre_stats[short]["global"]
            for i, (v, g_name) in enumerate(zip(vals, genres_arr)):
                info = st_map.get(str(g_name), st_glob)
                z_out[i] = (v - info["median"]) / info["std"]
                arr_sorted = info["sorted"]
                rank_pos = np.searchsorted(arr_sorted, v, side="right")
                pct_out[i] = float(np.clip(rank_pos / max(len(arr_sorted), 1), 0.0, 1.0))
            df[f"{short}_z_genre"] = z_out
            df[f"{short}_pct_genre"] = pct_out

    return df


def build_tree_df(raw_part: pd.DataFrame, imp_part: pd.DataFrame) -> pd.DataFrame:
    t = raw_part.drop(columns=["Год выпуска", "Возрастное ограничение"], errors="ignore").copy()
    t["is_free"] = (t[P_COL] == 0).astype(float)
    t["log_wish_imp"] = imp_part[W_COL].values
    t["log_trailer_imp"] = imp_part[T_COL].values
    t["wish_per_trailer"] = t[W_COL] / (t[T_COL] + 0.5)
    t["log_wish_minus_trailer"] = t["log_wish_imp"] - t["log_trailer_imp"]
    t["wish_per_dev"] = t[W_COL] / (t["Размер команды"] + 1.0)
    t["price_per_gb"] = t[P_COL] / (t["Размер игры (ГБ)"] + 0.5)
    t["na_w"] = raw_part[W_COL].isna().astype(int).values
    t["na_t"] = raw_part[T_COL].isna().astype(int).values
    t["na_b"] = raw_part[B_COL].isna().astype(int).values
    for col in [
        "n_anom",
        "n_na_total",
        "wish_z_genre",
        "wish_pct_genre",
        "trailer_z_genre",
        "price_z_genre",
    ]:
        t[col] = imp_part[col].values
    for c in CAT_COLS:
        t[c] = t[c].fillna("Unknown").astype(str)
    return t


def predict_batch(bundle: dict, df_raw: pd.DataFrame) -> dict:
    """Единый инференс ансамбля pure_CPU_4m для 1 или N игр."""
    df_clean, n_anom, n_na = clean_anomalies(
        df_raw,
        rate_eur_usd=bundle["rate_eur_usd"],
        rate_gbp_usd=bundle["rate_gbp_usd"],
    )
    df_log = prepare_log_frame(df_clean)
    X_enc = bundle["enc"].transform(df_log)
    X_imp = bundle["imp"].transform(X_enc)
    df_imp = pd.DataFrame(X_imp, columns=bundle["feat_names"])
    genres_arr = df_log["Жанр"].values

    df_full = add_engineered_features(
        df_imp,
        df_clean,
        genres_arr,
        n_anom,
        n_na,
        genre_stats=bundle["genre_stats"],
    )

    X_lin = df_full[bundle["signal_cols"]].values
    X_tree = build_tree_df(df_clean, df_full)
    if "tree_cols" in bundle:
        X_tree = X_tree[bundle["tree_cols"]]

    X_s = bundle["sc"].transform(X_lin)
    X_sp = bundle["sc_sp"].transform(bundle["sp"].transform(X_lin))

    p_lr = bundle["m_lr"].predict_proba(X_s)[:, 1]
    p_sp = bundle["m_sp"].predict_proba(X_sp)[:, 1]
    p_cb4 = bundle["m_cb4"].predict_proba(X_tree)[:, 1]
    p_cb1 = bundle["m_cb1"].predict_proba(X_tree)[:, 1]

    L_mat = np.column_stack([to_logit(p_lr), to_logit(p_sp), to_logit(p_cb4), to_logit(p_cb1)])
    mu_l = np.asarray(bundle["mu_l"], dtype=float)
    sd_l = np.asarray(bundle["sd_l"], dtype=float)
    weights = np.asarray(bundle["weights_vec"], dtype=float)

    z = ((L_mat - mu_l) / sd_l @ weights) * float(bundle["z_raw_std"]) + float(bundle["z_raw_mean"])
    prob = np.clip(1.0 / (1.0 + np.exp(-z)), 0.0, 1.0)

    return {
        "prob": prob,
        "models": {
            "LogReg": p_lr,
            "SplineLogReg": p_sp,
            "CatBoost_d4": p_cb4,
            "CatBoost_d1": p_cb1,
        },
        "imputed_wish": np.exp(df_imp[W_COL].values),
        "imputed_trailer": np.exp(df_imp[T_COL].values),
        "n_anom": n_anom,
        "n_na": n_na,
    }


def predict_single(bundle: dict, row_dict: dict) -> dict:
    safe_row = row_dict.copy()
    yr = safe_row.get("Год выпуска")
    if yr is not None and not pd.isna(yr):
        safe_row["Год выпуска"] = min(max(float(yr), 2012.0), 2025.0)
    res = predict_batch(bundle, pd.DataFrame([safe_row]))
    return {
        "prob": float(res["prob"][0]),
        "models": {k: float(v[0]) for k, v in res["models"].items()},
        "imputed_wish": float(res["imputed_wish"][0]),
        "imputed_trailer": float(res["imputed_trailer"][0]),
        "n_anom": int(res["n_anom"][0]),
        "n_na": int(res["n_na"][0]),
    }


def train_full_pipeline(
    train_path: str = "train.csv",
    test_path: str | None = "test.csv",
    save_submission: bool = True,
    bundle_path: str = "model_bundle.joblib",
) -> dict:
    t0 = time.time()
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path) if (test_path and os.path.exists(test_path)) else None
    y = train["target"].values

    all_raw = pd.concat([train, test], ignore_index=True) if test is not None else train.copy()
    rate_eur, rate_gbp = compute_currency_rates(all_raw)

    tr_clean, n_anom_tr, n_na_tr = clean_anomalies(train, rate_eur, rate_gbp)
    n_train = len(tr_clean)

    if test is not None:
        te_clean, n_anom_te, n_na_te = clean_anomalies(test, rate_eur, rate_gbp)
        both_raw = pd.concat([tr_clean, te_clean], ignore_index=True)
        n_anom_all = np.concatenate([n_anom_tr, n_anom_te])
        n_na_all = np.concatenate([n_na_tr, n_na_te])
    else:
        te_clean = None
        both_raw = tr_clean.copy()
        n_anom_all = n_anom_tr
        n_na_all = n_na_tr

    both_log = prepare_log_frame(both_raw)
    num_all = [c for c in both_log.columns if c not in CAT_COLS]

    enc = ColumnTransformer(
        [
            ("num", "passthrough", num_all),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ]
    )
    X_enc = enc.fit_transform(both_log)
    feat_names = num_all + list(enc.named_transformers_["cat"].get_feature_names_out(CAT_COLS))

    imp = IterativeImputer(estimator=BayesianRidge(), max_iter=25, random_state=RANDOM_SEED)
    X_imp = imp.fit_transform(X_enc)
    df_imp = pd.DataFrame(X_imp, columns=feat_names)

    genres_all = both_log["Жанр"].values
    genre_stats = fit_genre_stats(df_imp.iloc[:n_train], genres_all[:n_train])
    df_full = add_engineered_features(
        df_imp, both_raw, genres_all, n_anom_all, n_na_all, genre_stats=None
    )

    signal_cols = [
        c for c in df_full.columns if c not in NOISE_DROP and not c.startswith("Игровой движок_")
    ]

    X_lin_tr = df_full.iloc[:n_train][signal_cols].reset_index(drop=True).values
    X_lin_te = df_full.iloc[n_train:][signal_cols].reset_index(drop=True).values if test is not None else None

    X_tree_tr = build_tree_df(tr_clean, df_full.iloc[:n_train])
    X_tree_te = build_tree_df(te_clean, df_full.iloc[n_train:]) if test is not None else None

    # 3x10-Fold Stratified CV для честных OOF-метрик и submission.csv
    oofs = {m: np.zeros(n_train) for m in MODEL_NAMES}
    preds = {m: np.zeros(len(test)) for m in MODEL_NAMES} if test is not None else None
    sp_idx = [signal_cols.index(c) for c in [P_COL, W_COL, T_COL]]
    best_iters_cb4, best_iters_cb1 = [], []

    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold, (tr_i, va_i) in enumerate(skf.split(X_lin_tr, y)):
            sc = StandardScaler()
            Xt_s = sc.fit_transform(X_lin_tr[tr_i])
            Xv_s = sc.transform(X_lin_tr[va_i])
            Xte_s = sc.transform(X_lin_te) if X_lin_te is not None else None

            m_lr = LogisticRegression(C=1.2, max_iter=1000).fit(Xt_s, y[tr_i])
            oofs["LogReg"][va_i] += m_lr.predict_proba(Xv_s)[:, 1] / len(SEEDS)
            if preds is not None:
                preds["LogReg"] += m_lr.predict_proba(Xte_s)[:, 1] / (N_SPLITS * len(SEEDS))

            sp = ColumnTransformer(
                [("spl", SplineTransformer(n_knots=5, degree=3, include_bias=False), sp_idx)],
                remainder="passthrough",
            )
            sc_sp = StandardScaler()
            Xt_sp = sc_sp.fit_transform(sp.fit_transform(X_lin_tr[tr_i]))
            Xv_sp = sc_sp.transform(sp.transform(X_lin_tr[va_i]))
            Xte_sp = sc_sp.transform(sp.transform(X_lin_te)) if X_lin_te is not None else None
            m_sp = LogisticRegression(C=0.7, max_iter=1000).fit(Xt_sp, y[tr_i])
            oofs["SplineLogReg"][va_i] += m_sp.predict_proba(Xv_sp)[:, 1] / len(SEEDS)
            if preds is not None:
                preds["SplineLogReg"] += m_sp.predict_proba(Xte_sp)[:, 1] / (N_SPLITS * len(SEEDS))

            m_cb4 = CatBoostClassifier(
                iterations=1500,
                learning_rate=0.025,
                depth=4,
                l2_leaf_reg=12.0,
                random_strength=1.5,
                eval_metric="AUC",
                random_seed=seed + fold,
                verbose=0,
            )
            m_cb4.fit(
                X_tree_tr.iloc[tr_i],
                y[tr_i],
                cat_features=CAT_COLS,
                eval_set=(X_tree_tr.iloc[va_i], y[va_i]),
                early_stopping_rounds=100,
                verbose=False,
            )
            best_iters_cb4.append(max(m_cb4.get_best_iteration() or 300, 100))
            oofs["CatBoost_d4"][va_i] += m_cb4.predict_proba(X_tree_tr.iloc[va_i])[:, 1] / len(SEEDS)
            if preds is not None:
                preds["CatBoost_d4"] += m_cb4.predict_proba(X_tree_te)[:, 1] / (N_SPLITS * len(SEEDS))

            m_cb1 = CatBoostClassifier(
                iterations=2500,
                learning_rate=0.04,
                depth=1,
                l2_leaf_reg=15.0,
                random_strength=1.0,
                eval_metric="AUC",
                random_seed=seed + fold,
                verbose=0,
            )
            m_cb1.fit(
                X_tree_tr.iloc[tr_i],
                y[tr_i],
                cat_features=CAT_COLS,
                eval_set=(X_tree_tr.iloc[va_i], y[va_i]),
                early_stopping_rounds=120,
                verbose=False,
            )
            best_iters_cb1.append(max(m_cb1.get_best_iteration() or 500, 100))
            oofs["CatBoost_d1"][va_i] += m_cb1.predict_proba(X_tree_tr.iloc[va_i])[:, 1] / len(SEEDS)
            if preds is not None:
                preds["CatBoost_d1"] += m_cb1.predict_proba(X_tree_te)[:, 1] / (N_SPLITS * len(SEEDS))

    L_oof = np.column_stack([to_logit(oofs[m]) for m in MODEL_NAMES])
    mu_l = L_oof.mean(axis=0)
    sd_l = L_oof.std(axis=0) + 1e-8
    z_raw = L_oof @ ENSEMBLE_WEIGHTS
    z_raw_std = float(np.std(z_raw))
    z_raw_mean = float(np.mean(z_raw))
    z_oof = ((L_oof - mu_l) / sd_l @ ENSEMBLE_WEIGHTS) * z_raw_std + z_raw_mean
    meta_oof = 1.0 / (1.0 + np.exp(-z_oof))

    metrics = {m: round(float(roc_auc_score(y, oofs[m])), 5) for m in MODEL_NAMES}
    metrics["Stacked Ensemble"] = round(float(roc_auc_score(y, meta_oof)), 5)

    skf_eval = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    fold_aucs = [roc_auc_score(y[va_i], meta_oof[va_i]) for _, va_i in skf_eval.split(X_lin_tr, y)]
    oof_std = round(float(np.std(fold_aucs)), 5)

    thresholds = np.linspace(0.15, 0.85, 71)
    f1s = [f1_score(y, (meta_oof >= t).astype(int)) for t in thresholds]
    best_idx = int(np.argmax(f1s))
    best_threshold = round(float(thresholds[best_idx]), 2)
    best_f1 = round(float(f1s[best_idx]), 4)

    # Анализ качества по режимам пропусков маркетинга (для вкладки в сервисе)
    na_w_tr = tr_clean[W_COL].isna().astype(int).values
    na_t_tr = tr_clean[T_COL].isna().astype(int).values
    na_slices = []
    for wf, tf, lbl in [
        (0, 0, "Оба показателя известны"),
        (0, 1, "Нет просмотров трейлера"),
        (1, 0, "Нет данных о вишлистах"),
        (1, 1, "Нет вишлистов и трейлера"),
    ]:
        mask = (na_w_tr == wf) & (na_t_tr == tf)
        if mask.sum() > 0 and len(np.unique(y[mask])) == 2:
            na_slices.append(
                {
                    "slice": lbl,
                    "n": int(mask.sum()),
                    "hit_rate": round(float(y[mask].mean()), 4),
                    "auc": round(float(roc_auc_score(y[mask], meta_oof[mask])), 4),
                }
            )

    print("=== 3x10-Fold Stratified CV ROC-AUC (pure_CPU_4m) ===")
    for k, v in metrics.items():
        print(f"  {k:18s}: {v:.5f}")
    print(f"OOF std (10-fold): ±{oof_std:.5f} | Optimal F1 threshold: {best_threshold} (F1={best_f1})")

    if save_submission and test is not None and preds is not None:
        L_test = np.column_stack([to_logit(preds[m]) for m in MODEL_NAMES])
        z_test = ((L_test - mu_l) / sd_l @ ENSEMBLE_WEIGHTS) * z_raw_std + z_raw_mean
        meta_test = np.clip(1.0 / (1.0 + np.exp(-z_test)), 0.0, 1.0)
        sub = pd.DataFrame({"id": test["id"], "target": meta_test})
        sub.to_csv("submission.csv", index=False)
        print(f"Saved submission.csv ({len(sub)} rows, mean={sub['target'].mean():.4f})")

    # Обучение финальных 4 моделей на 100% train.csv для быстрого инференса в сервисе
    sc_full = StandardScaler()
    X_lin_s = sc_full.fit_transform(X_lin_tr)
    m_lr_full = LogisticRegression(C=1.2, max_iter=1000).fit(X_lin_s, y)

    sp_full = ColumnTransformer(
        [("spl", SplineTransformer(n_knots=5, degree=3, include_bias=False), sp_idx)],
        remainder="passthrough",
    )
    sc_sp_full = StandardScaler()
    X_lin_sp = sc_sp_full.fit_transform(sp_full.fit_transform(X_lin_tr))
    m_sp_full = LogisticRegression(C=0.7, max_iter=1000).fit(X_lin_sp, y)

    it_cb4 = int(round(float(np.mean(best_iters_cb4)) * 1.1))
    it_cb1 = int(round(float(np.mean(best_iters_cb1)) * 1.1))

    m_cb4_full = CatBoostClassifier(
        iterations=it_cb4,
        learning_rate=0.025,
        depth=4,
        l2_leaf_reg=12.0,
        random_strength=1.5,
        random_seed=RANDOM_SEED,
        verbose=0,
    ).fit(X_tree_tr, y, cat_features=CAT_COLS, verbose=False)

    m_cb1_full = CatBoostClassifier(
        iterations=it_cb1,
        learning_rate=0.04,
        depth=1,
        l2_leaf_reg=15.0,
        random_strength=1.0,
        random_seed=RANDOM_SEED,
        verbose=0,
    ).fit(X_tree_tr, y, cat_features=CAT_COLS, verbose=False)

    # Эталонная «средняя игра» из медиан train для факторного анализа в UI
    baseline_game = {
        "Жанр": str(tr_clean["Жанр"].mode().iloc[0]),
        "Год выпуска": float(np.nanmedian(tr_clean["Год выпуска"])),
        "Инди-игра": float(round(np.nanmean(tr_clean["Инди-игра"]))),
        "Размер команды": float(np.nanmedian(tr_clean["Размер команды"])),
        P_COL: float(np.nanmedian(tr_clean[P_COL])),
        "Многопользовательский режим": float(round(np.nanmean(tr_clean["Многопользовательский режим"]))),
        "Ранний доступ": float(round(np.nanmean(tr_clean["Ранний доступ"]))),
        "Поддержка контроллеров": float(round(np.nanmean(tr_clean["Поддержка контроллеров"]))),
        "Количество поддерживаемых языков": float(np.nanmedian(tr_clean["Количество поддерживаемых языков"])),
        "Размер игры (ГБ)": float(np.nanmedian(tr_clean["Размер игры (ГБ)"])),
        W_COL: float(np.nanmedian(tr_clean[W_COL])),
        T_COL: float(np.nanmedian(tr_clean[T_COL])),
        "Игровой движок": str(tr_clean["Игровой движок"].mode().iloc[0]),
        "Возрастное ограничение": float(np.nanmedian(tr_clean["Возрастное ограничение"])),
        B_COL: np.nan,
    }

    bundle = {
        "version": "pure_CPU_4m_v2",
        "enc": enc,
        "imp": imp,
        "sc": sc_full,
        "sp": sp_full,
        "sc_sp": sc_sp_full,
        "m_lr": m_lr_full,
        "m_sp": m_sp_full,
        "m_cb4": m_cb4_full,
        "m_cb1": m_cb1_full,
        "feat_names": feat_names,
        "signal_cols": signal_cols,
        "tree_cols": list(X_tree_tr.columns),
        "genre_stats": genre_stats,
        "rate_eur_usd": rate_eur,
        "rate_gbp_usd": rate_gbp,
        "mu_l": mu_l.tolist(),
        "sd_l": sd_l.tolist(),
        "z_raw_std": z_raw_std,
        "z_raw_mean": z_raw_mean,
        "weights_vec": ENSEMBLE_WEIGHTS.tolist(),
        "weights": dict(zip(MODEL_NAMES, ENSEMBLE_WEIGHTS.tolist())),
        "metrics": metrics,
        "oof_std": oof_std,
        "public_lb": 0.87370,
        "adv_auc": 0.48564,
        "base_hit_rate": round(float(y.mean()), 4),
        "threshold": best_threshold,
        "best_f1": best_f1,
        "na_slices": na_slices,
        "baseline_game": baseline_game,
        "genres": sorted(train["Жанр"].dropna().unique().tolist()),
        "engines": sorted(train["Игровой движок"].dropna().unique().tolist()),
        "age_ratings": sorted([int(x) for x in train["Возрастное ограничение"].dropna().unique().tolist()]),
    }

    joblib.dump(bundle, bundle_path, compress=3)
    print(f"Saved {bundle_path} (elapsed: {time.time() - t0:.1f}s)")
    return bundle


if __name__ == "__main__":
    train_full_pipeline()
