
import sys
import json
import time
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from sklearn.preprocessing import StandardScaler

from missingness import generate_mcar
from imputers import create_imputers, evaluate_imputation

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parent

size = int(sys.argv[1])
method = sys.argv[2]
output = Path(sys.argv[3])

seed = 42

df = pd.read_parquet(
    ROOT / "data/processed/superconductivity.parquet"
)

X = df.drop(columns="target")

rng = np.random.default_rng(seed)
indices = rng.permutation(len(X))

X_test = X.iloc[indices[:1000]].copy()

X_train = X.iloc[
    indices[1000:1000 + size]
].copy()

# Фиксированный масштаб только для оценки ошибок
scale = X.iloc[
    indices[1000:11000]
].std(ddof=0).replace(0, 1).to_numpy()

del df, X

with open(ROOT / "data/mask_columns.json") as file:
    columns = json.load(file)["superconductivity"][1:]

X_train_missing, _ = generate_mcar(
    X_train, 0.3, columns, seed
)

X_test_missing, test_mask = generate_mcar(
    X_test, 0.3, columns, seed + 1
)

scaler = StandardScaler()

train_scaled = scaler.fit_transform(
    X_train_missing
)

test_scaled = scaler.transform(
    X_test_missing
)

imputer = create_imputers(
    X_train.shape[1], seed
)[method]

start = time.perf_counter()

imputer.fit(train_scaled)

fit_time = time.perf_counter() - start

start = time.perf_counter()

restored_scaled = imputer.transform(test_scaled)

transform_time = time.perf_counter() - start

restored = scaler.inverse_transform(restored_scaled)

assert np.isfinite(restored).all()

metrics = evaluate_imputation(
    X_test,
    restored,
    test_mask,
    scale
)

row = {
    "method": method,
    "train_size": size,
    "test_size": len(X_test),
    "fit_time": fit_time,
    "transform_time": transform_time,
    "total_time": fit_time + transform_time,
    "status": "ok",
    **metrics
}

output.write_text(
    json.dumps(row, default=float),
    encoding="utf-8"
)
