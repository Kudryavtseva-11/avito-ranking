# solution.py — полный пайплайн ранжирования объявлений
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

# ---------- 0. Пути (скрипт запускается из папки avito) ----------
TRAIN_PATH = "train.csv.gz"
TEST_PATH = "test.csv.gz"
SAMPLE_PATH = "sample_submission.csv"
SUB_PATH = "submission.csv"

# ---------- 1. Загрузка ----------
print("Загружаю данные...")
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)
sample = pd.read_csv(SAMPLE_PATH)

print("train:", train.shape, "test:", test.shape, "sample:", sample.shape)
print("Колонки train:", train.columns.tolist())
print("Распределение target:\n", train["target"].value_counts(normalize=True))

# Целевые переменные для двух бинарных моделей
train["is_open"] = (train["target"] >= 1).astype(int)
train["is_contact"] = (train["target"] == 3).astype(int)

# ---------- 2. Feature engineering ----------
def basic_features(df):
    df = df.copy()
    num_cols = ["price", "item_age_days", "user_views_7d", "user_item_views_7d",
                "user_logcat_views_7d", "user_item_hours_since_view",
                "user_logcat_hours_since_view", "user_logcat_median_view_price_7d"]
    for col in num_cols:
        if col in df.columns:
            df[f"log_{col}"] = np.log1p(df[col].clip(lower=0))
    if "pctr" in df.columns:
        eps = 1e-6
        p = df["pctr"].clip(eps, 1 - eps)
        df["pctr_logit"] = np.log(p / (1 - p))
    for col in ["query", "title", "pctr"]:
        if col in df.columns:
            df[f"{col}_isna"] = df[col].isna().astype(int)
    if "title" in df.columns:
        df["title_hidden"] = df["title"].fillna("").str.contains(r"\[скрыто\]").astype(int)
    if "query" in df.columns:
        df["query_hidden"] = df["query"].fillna("").str.contains(r"\[скрыто\]").astype(int)
    return df

def add_user_features(df):
    df = df.copy()
    if "user_item_views_7d" in df.columns:
        df["item_view_share"] = df["user_item_views_7d"] / (df["user_views_7d"] + 1)
        df["logcat_view_share_calc"] = df["user_logcat_views_7d"] / (df["user_views_7d"] + 1)
        df["seen_item_before"] = (df["user_item_views_7d"] > 0).astype(int)
        df["seen_logcat_before"] = (df["user_logcat_views_7d"] > 0).astype(int)
        df["recency_item"] = 1.0 / (1.0 + df["user_item_hours_since_view"].fillna(1e6))
        df["recency_logcat"] = 1.0 / (1.0 + df["user_logcat_hours_since_view"].fillna(1e6))
    if "price_vs_user_logcat_median_7d" in df.columns:
        df["price_below_user_median"] = (df["price_vs_user_logcat_median_7d"] < 0).astype(int)
    return df

def add_group_features(df):
    df = df.copy()
    g = df.groupby("search_id")

    # Ранги и z-score для pctr
    df["pctr_rank_in_search"] = g["pctr"].rank(ascending=False, method="average")
    df["pctr_rank_norm"] = df["pctr_rank_in_search"] / g["pctr"].transform("count")

    # Ранги по цене, возрасту, отклонению цены
    for col in ["price", "item_age_days", "price_vs_user_logcat_median_7d"]:
        if col in df.columns:
            df[f"{col}_rank_desc"] = g[col].rank(ascending=False, method="average")
            df[f"{col}_rank_asc"] = g[col].rank(ascending=True, method="average")

    # z-score и отношение к среднему
    for col in ["price", "pctr", "item_age_days", "price_vs_user_logcat_median_7d"]:
        if col in df.columns:
            mean = g[col].transform("mean")
            std = g[col].transform("std").replace(0, np.nan)
            df[f"{col}_zscore_in_search"] = (df[col] - mean) / std
            df[f"{col}_vs_mean_in_search"] = df[col] / (mean + 1e-9)

    # Разница с max/min в выдаче
    for col in ["pctr", "price", "item_age_days"]:
        if col in df.columns:
            df[f"{col}_diff_max_in_search"] = df[col] - g[col].transform("max")
            df[f"{col}_diff_min_in_search"] = df[col] - g[col].transform("min")

    # Позиция по item_id для тай-брейка
    df["item_id_lex_rank"] = g["item_id"].rank(ascending=True, method="first")
    df["search_size"] = g["item_id"].transform("count")
    return df

def add_text_features(train_df, test_df, n_comp=20):
    for text_col in ["query", "title"]:
        if text_col not in train_df.columns:
            continue
        print(f"TF-IDF по {text_col}...")
        all_text = pd.concat([train_df[text_col].fillna(""), test_df[text_col].fillna("")])
        vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=3)
        X = vec.fit_transform(all_text)
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        Xs = svd.fit_transform(X)
        n_tr = len(train_df)
        for i in range(n_comp):
            train_df[f"{text_col}_svd_{i}"] = Xs[:n_tr, i]
            test_df[f"{text_col}_svd_{i}"] = Xs[n_tr:, i]
    return train_df, test_df

print("Считаю признаки...")
train = basic_features(train)
test = basic_features(test)
train = add_user_features(train)
test = add_user_features(test)
train = add_group_features(train)
test = add_group_features(test)
train, test = add_text_features(train, test, n_comp=20)

cat_cols = [c for c in ["category", "location_id"] if c in train.columns]
for c in cat_cols:
    cats = pd.concat([train[c], test[c]]).astype("category").cat.categories
    train[c] = pd.Categorical(train[c], categories=cats)
    test[c] = pd.Categorical(test[c], categories=cats)

# ---------- 3. Метрика ----------
def ndcg_at_k(df, score_col="score", target_col="target", k=10):
    df = df.copy()
    df = df.sort_values(["search_id", score_col, "item_id"], ascending=[True, False, True])
    df["pos"] = df.groupby("search_id").cumcount() + 1
    df["gain"] = df[target_col] / np.log2(df["pos"] + 1)
    ideal = df.sort_values(["search_id", target_col, "item_id"], ascending=[True, False, True]).copy()
    ideal["pos"] = ideal.groupby("search_id").cumcount() + 1
    ideal["gain"] = ideal[target_col] / np.log2(ideal["pos"] + 1)
    actual = df[df["pos"] <= k].groupby("search_id")["gain"].sum()
    best = ideal[ideal["pos"] <= k].groupby("search_id")["gain"].sum()
    has_pos = df.groupby("search_id")[target_col].max() > 0
    actual, best = actual[has_pos], best[has_pos]
    return (actual / best.replace(0, np.nan)).fillna(0).mean()

# ---------- 4. Временная валидация ----------
max_day = train["day"].max()
val_days = 1
train_part = train[train["day"] <= max_day - val_days].copy()
val_part = train[train["day"] > max_day - val_days].copy()
print(f"Train part: {train_part.shape}, Val part: {val_part.shape}")
print("Val positives:", val_part["target"].gt(0).mean())

exclude = {"search_id", "item_id", "target", "is_open", "is_contact", "day",
           "query", "title"}
feature_cols = [c for c in train_part.columns if c not in exclude]
print("Число признаков:", len(feature_cols))

params = dict(
    objective="binary", metric="auc", learning_rate=0.05,
    num_leaves=63, min_child_samples=50, subsample=0.8,
    colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
    n_estimators=2000, random_state=42, n_jobs=-1, verbose=-1,
)

print("Обучаю модель open...")
dtr = lgb.Dataset(train_part[feature_cols], label=train_part["is_open"],
                  categorical_feature=cat_cols)
dva = lgb.Dataset(val_part[feature_cols], label=val_part["is_open"],
                  categorical_feature=cat_cols, reference=dtr)
m_open = lgb.train(params, dtr, valid_sets=[dva],
                   callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])

print("Обучаю модель contact...")
dtr_c = lgb.Dataset(train_part[feature_cols], label=train_part["is_contact"],
                    categorical_feature=cat_cols)
dva_c = lgb.Dataset(val_part[feature_cols], label=val_part["is_contact"],
                    categorical_feature=cat_cols, reference=dtr_c)
m_contact = lgb.train(params, dtr_c, valid_sets=[dva_c],
                      callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])

val_part["p_open"] = m_open.predict(val_part[feature_cols], num_iteration=m_open.best_iteration)
val_part["p_contact"] = m_contact.predict(val_part[feature_cols], num_iteration=m_contact.best_iteration)
val_part["score"] = val_part["p_open"] + 2 * val_part["p_contact"]
print("Val NDCG@10:", ndcg_at_k(val_part))
# ---------- 4b. LambdaRank на валидации ----------
print("Обучаю LambdaRank...")
train_sorted = train_part.sort_values("search_id")
group_tr = train_sorted.groupby("search_id").size().to_numpy()
val_sorted = val_part.sort_values("search_id")
group_va = val_sorted.groupby("search_id").size().to_numpy()

params_lr = dict(
    objective="lambdarank", metric="ndcg", ndcg_eval_at=[10],
    learning_rate=0.05, num_leaves=63, min_child_samples=50,
    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
    n_estimators=2000, random_state=42, n_jobs=-1, verbose=-1,
)
dtr_lr = lgb.Dataset(train_sorted[feature_cols], label=train_sorted["target"],
                     group=group_tr, categorical_feature=cat_cols)
dva_lr = lgb.Dataset(val_sorted[feature_cols], label=val_sorted["target"],
                     group=group_va, categorical_feature=cat_cols, reference=dtr_lr)
m_lr = lgb.train(params_lr, dtr_lr, valid_sets=[dva_lr],
                 callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])

val_part["score_lr"] = m_lr.predict(val_part[feature_cols], num_iteration=m_lr.best_iteration)
print("Val NDCG@10 (lambdarank):", ndcg_at_k(val_part, score_col="score_lr"))

# ---------- 4c. Ансамбль рангов на валидации ----------
val_part["rank_open"] = val_part.groupby("search_id")["p_open"].rank(ascending=False)
val_part["rank_contact"] = val_part.groupby("search_id")["p_contact"].rank(ascending=False)
val_part["rank_lr"] = val_part.groupby("search_id")["score_lr"].rank(ascending=False)

val_part["score_ens"] = (val_part["rank_open"]
                         + 2 * val_part["rank_contact"]
                         + val_part["rank_lr"])
print("Val NDCG@10 (ensemble):", ndcg_at_k(val_part, score_col="score_ens"))

# ---------- 5. Финальное обучение на всём train ----------
print("Обучаю финальные модели на всём train...")

# 5.1. Бинарная open
dtr_full = lgb.Dataset(train[feature_cols], label=train["is_open"],
                       categorical_feature=cat_cols)
m_open_full = lgb.train({**params, "n_estimators": m_open.best_iteration}, dtr_full)

# 5.2. Бинарная contact
dtr_c_full = lgb.Dataset(train[feature_cols], label=train["is_contact"],
                         categorical_feature=cat_cols)
m_contact_full = lgb.train({**params, "n_estimators": m_contact.best_iteration}, dtr_c_full)

# 5.3. LambdaRank
train_full_sorted = train.sort_values("search_id")
group_full = train_full_sorted.groupby("search_id").size().to_numpy()
dtr_lr_full = lgb.Dataset(train_full_sorted[feature_cols],
                          label=train_full_sorted["target"],
                          group=group_full,
                          categorical_feature=cat_cols)
m_lr_full = lgb.train({**params_lr, "n_estimators": m_lr.best_iteration}, dtr_lr_full)

# 5.4. Предсказания на test
test["p_open"] = m_open_full.predict(test[feature_cols])
test["p_contact"] = m_contact_full.predict(test[feature_cols])
test["score_lr"] = m_lr_full.predict(test[feature_cols])

# 5.5. Выбор финального score по валидации.
# Поменяй строку ниже на тот вариант, который показал лучший Val NDCG@10:
#   вариант A: test["p_open"] + 2 * test["p_contact"]
#   вариант B: test["score_lr"]
#   вариант C: ранговый ансамбль (см. ниже)
test["score"] = test["p_open"] + 2 * test["p_contact"]

# ---------- 5.6. Тай-брейк (опционально) ----------
# Метрика при равных score ставит меньший item_id выше.
# Добавляем крошечный штраф, чтобы развести возможные равенства.
test["score"] = test["score"] - 1e-12 * test["item_id_lex_rank"]

# ---------- 6. Submission ----------
submission = sample[["search_id", "item_id"]].merge(
    test[["search_id", "item_id", "score"]],
    on=["search_id", "item_id"], how="left"
)
assert len(submission) == len(sample), "Размер не совпадает с sample"
assert submission["score"].notna().all(), "Есть пропуски в score"
assert np.isfinite(submission["score"]).all(), "Есть NaN/inf"
submission.to_csv(SUB_PATH, index=False)
print("Сохранено:", SUB_PATH, submission.shape)
print(submission.head())