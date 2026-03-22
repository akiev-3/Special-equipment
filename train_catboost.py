#%%
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from pandas.api.types import is_numeric_dtype

import data as prep

#%%
# ===== simple settings (change here) =====
TARGET_COL = "Цена в долларах"
OUTPUT_DIR = Path("data")
VALID_SIZE = 0.2
RANDOM_SEED = 42
ITERATIONS = 4000

# первые кандидаты на удаление (почти константы)
DROP_COLS = [
    "Спальник",
    "Категория ТС",
]
# ========================================

#%%
# готовые фичи из data.py
train_features = prep.train_features.copy()
test_features = prep.test_features.copy()
sample_submission = prep.sample_submission_df.copy()

#%%
# X, y и test
drop_cols = [col for col in DROP_COLS if col in train_features.columns]
x = train_features.drop(columns=[TARGET_COL, *drop_cols], errors="ignore")
y = pd.to_numeric(train_features[TARGET_COL], errors="coerce")
x_test = test_features.drop(columns=drop_cols, errors="ignore")
x_test = x_test.reindex(columns=x.columns)

#%%
# catboost: категориальные и числовые колонки
cat_cols = [col for col in x.columns if not is_numeric_dtype(x[col])]
num_cols = [col for col in x.columns if col not in cat_cols]

for col in cat_cols:
    x[col] = x[col].astype("string").fillna("__MISSING__")
    x_test[col] = x_test[col].astype("string").fillna("__MISSING__")

for col in num_cols:
    x[col] = pd.to_numeric(x[col], errors="coerce")
    x_test[col] = pd.to_numeric(x_test[col], errors="coerce")

#%%
# убираем строки без target
target_ok = y.notna()
x = x.loc[target_ok].reset_index(drop=True)
y = y.loc[target_ok].reset_index(drop=True)

#%%
# простое holdout-разделение
n = len(x)
idx = np.arange(n)
rng = np.random.default_rng(RANDOM_SEED)
rng.shuffle(idx)

valid_count = int(n * VALID_SIZE)
valid_idx = idx[:valid_count]
train_idx = idx[valid_count:]

x_train = x.iloc[train_idx]
y_train = y.iloc[train_idx]
x_valid = x.iloc[valid_idx]
y_valid = y.iloc[valid_idx]

#%%
# обучение
train_pool = Pool(x_train, y_train, cat_features=cat_cols)
valid_pool = Pool(x_valid, y_valid, cat_features=cat_cols)

model = CatBoostRegressor(
    loss_function="RMSE",
    eval_metric="RMSE",
    iterations=ITERATIONS,
    learning_rate=0.05,
    depth=8,
    l2_leaf_reg=8,
    random_seed=RANDOM_SEED,
    verbose=200,
)
model.fit(
    train_pool,
    eval_set=valid_pool,
    use_best_model=True,
    early_stopping_rounds=300,
)

#%%
# метрики holdout
valid_pred = model.predict(x_valid)
rmse = float(np.sqrt(np.mean((y_valid.to_numpy() - valid_pred) ** 2)))
mae = float(np.mean(np.abs(y_valid.to_numpy() - valid_pred)))
print(f"Validation RMSE: {rmse:.4f}")
print(f"Validation MAE: {mae:.4f}")

#%%
# дообучение на всем train до лучшей итерации
best_iter = model.get_best_iteration()
if best_iter is None or best_iter <= 0:
    best_iter = model.tree_count_

final_model = CatBoostRegressor(
    loss_function="RMSE",
    iterations=best_iter,
    learning_rate=0.05,
    depth=8,
    l2_leaf_reg=8,
    random_seed=RANDOM_SEED,
    verbose=False,
)
final_model.fit(Pool(x, y, cat_features=cat_cols))

#%%
# прогнозы для test
test_pred = final_model.predict(Pool(x_test, cat_features=cat_cols))

# добавляем цены в test_features
test_features_with_pred = test_features.copy()
test_features_with_pred["predicted_price_usd"] = test_pred

# делаем submission
submission = sample_submission.copy()
if len(submission) == len(test_pred):
    if TARGET_COL in submission.columns:
        submission[TARGET_COL] = test_pred
    elif submission.shape[1] >= 2:
        submission.iloc[:, 1] = test_pred
    else:
        submission["predicted_price_usd"] = test_pred
else:
    if submission.shape[1] >= 2:
        id_col = submission.columns[0]
        target_col = submission.columns[1]
    else:
        id_col = "id"
        target_col = TARGET_COL

    if id_col in test_features.columns:
        id_values = test_features[id_col].values
    else:
        id_values = np.arange(len(test_pred))

    submission = pd.DataFrame({id_col: id_values, target_col: test_pred})

#%%
# сохраняем
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
test_out = OUTPUT_DIR / "test_features_with_pred.csv"
submission_out = OUTPUT_DIR / "submission_catboost.csv"

test_features_with_pred.to_csv(test_out, index=False)
submission.to_csv(submission_out, index=False)

print(f"Saved: {test_out}")
print(f"Saved: {submission_out}")
