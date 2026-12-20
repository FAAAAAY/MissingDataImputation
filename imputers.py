
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.impute import (
    SimpleImputer, KNNImputer, IterativeImputer
)

from sklearn.linear_model import BayesianRidge
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor
)

from sklearn.utils.extmath import randomized_svd
from catboost import CatBoostRegressor


class RandomSampleImputer:

    def __init__(self, seed=42):
        self.seed = seed

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        self.values = [
            column[~np.isnan(column)]
            for column in X.T
        ]

        return self

    def transform(self, X):
        rng = np.random.default_rng(self.seed)

        X = np.asarray(X, dtype=float).copy()

        for j, values in enumerate(self.values):

            missing = np.isnan(X[:, j])

            X[missing, j] = rng.choice(
                values,
                size=missing.sum(),
                replace=True
            )

        return X

class SoftImputeInductive:

    def __init__(
        self,
        rank=10,
        max_iter=30,
        lambda_ratio=0.03,
        ridge=0.1,
        seed=42
    ):
        self.rank = rank
        self.max_iter = max_iter
        self.lambda_ratio = lambda_ratio
        self.ridge = ridge
        self.seed = seed

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        missing = np.isnan(X)

        self.means = np.nanmean(X, axis=0)

        centered = X - self.means

        filled = np.where(missing, 0, centered)

        rank = min(self.rank, *filled.shape)

        for i in range(self.max_iter):

            U, s, Vt = randomized_svd(
                filled,
                n_components=rank,
                random_state=self.seed
            )

            if i == 0:
                threshold = self.lambda_ratio * s[0]

            s_shrunk = np.maximum(s - threshold, 0)

            reconstructed = (U * s_shrunk) @ Vt

            filled = np.where(
                missing,
                reconstructed,
                centered
            )

        self.basis = Vt[s_shrunk > 0].T

        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()

        for i, row in enumerate(X):

            missing = np.isnan(row)
            observed = ~missing

            if not missing.any():
                continue

            V = self.basis[observed]

            target = row[observed] - self.means[observed]

            k = self.basis.shape[1]

            coefficients = np.linalg.solve(
                V.T @ V + self.ridge * np.eye(k),
                V.T @ target
            )

            prediction = (
                self.basis @ coefficients + self.means
            )

            X[i, missing] = prediction[missing]

        return X

class DenoisingAutoencoderImputer:

    def __init__(
        self,
        epochs=100,
        batch_size=128,
        learning_rate=0.001,
        corruption_rate=0.2,
        seed=42
    ):
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.corruption_rate = corruption_rate
        self.seed = seed

    def fit(self, X):
        torch.manual_seed(self.seed)

        X = np.asarray(X, dtype=np.float32)

        p = X.shape[1]

        hidden = max(32, min(2 * p, 128))
        latent = max(8, p // 2)

        observed = torch.from_numpy(~np.isnan(X))

        values = torch.from_numpy(
            np.nan_to_num(X, nan=0.0)
        )

        self.model = nn.Sequential(
            nn.Linear(2 * p, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent),
            nn.ReLU(),
            nn.Linear(latent, hidden),
            nn.ReLU(),
            nn.Linear(hidden, p)
        )

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate
        )

        self.losses = []

        self.model.train()

        for epoch in range(self.epochs):

            indices = torch.randperm(len(values))

            total_loss = 0
            batches = 0

            for batch in indices.split(self.batch_size):

                x = values[batch]

                obs = observed[batch]

                hidden_mask = (
                    torch.rand(x.shape) < self.corruption_rate
                ) & obs

                if not hidden_mask.any():
                    continue

                input_mask = obs & ~hidden_mask

                corrupted = x * input_mask.float()

                model_input = torch.cat(
                    [corrupted, input_mask.float()],
                    dim=1
                )

                prediction = self.model(model_input)

                loss = (
                    (prediction - x) ** 2
                )[hidden_mask].mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                batches += 1

            self.losses.append(
                total_loss / max(batches, 1)
            )

        return self

    def transform(self, X):

        X = np.asarray(X, dtype=np.float32)

        observed = torch.from_numpy(~np.isnan(X))

        values = torch.from_numpy(
            np.nan_to_num(X, nan=0.0)
        )

        self.model.eval()

        with torch.no_grad():

            prediction = self.model(
                torch.cat(
                    [values, observed.float()],
                    dim=1
                )
            ).numpy()

        return np.where(
            np.isnan(X),
            prediction,
            X
        )

def evaluate_imputation(X_true, X_imputed, mask, scale):

    true = np.asarray(X_true)
    pred = np.asarray(X_imputed)
    mask = np.asarray(mask)

    errors = pred - true
    normalized_errors = errors / scale

    return {
        "MAE": np.abs(errors[mask]).mean(),
        "RMSE": np.sqrt((errors[mask] ** 2).mean()),
        "NMAE": np.abs(normalized_errors[mask]).mean(),
        "NRMSE": np.sqrt(
            (normalized_errors[mask] ** 2).mean()
        )
    }

def create_imputers(n_features, seed=42):

    iterative_params = {
        "max_iter": 3,
        "n_nearest_features": min(15, n_features - 1),
        "skip_complete": True,
        "random_state": seed
    }

    return {
        "Mean": SimpleImputer(strategy="mean"),

        "Median": SimpleImputer(strategy="median"),

        "Random Sample": RandomSampleImputer(seed=seed),

        "KNN": KNNImputer(n_neighbors=5),

        "Bayesian Ridge": IterativeImputer(
            estimator=BayesianRidge(),
            **iterative_params
        ),

        "Random Forest": IterativeImputer(
            estimator=RandomForestRegressor(
                n_estimators=30,
                max_depth=10,
                n_jobs=4,
                random_state=seed
            ),
            **iterative_params
        ),

        "Extra Trees": IterativeImputer(
            estimator=ExtraTreesRegressor(
                n_estimators=30,
                max_depth=10,
                n_jobs=4,
                random_state=seed
            ),
            **iterative_params
        ),

        "CatBoost": IterativeImputer(
            estimator=CatBoostRegressor(
                iterations=60,
                depth=5,
                learning_rate=0.1,
                thread_count=4,
                verbose=False,
                allow_writing_files=False,
                allow_const_label=True,
                random_seed=seed
            ),
            **iterative_params
        ),

        "SoftImpute": SoftImputeInductive(
            rank=10,
            max_iter=30,
            seed=seed
        ),

        "Denoising Autoencoder": (
            DenoisingAutoencoderImputer(
                epochs=100,
                seed=seed
            )
        )
    }

from sklearn.base import BaseEstimator, RegressorMixin, clone
from catboost import CatBoostError


class SafeCatBoostRegressor(RegressorMixin, BaseEstimator):

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):

        y = np.asarray(y).ravel()

        self.constant_ = None
        self.model_ = None

        if np.all(y == y[0]):

            self.constant_ = float(y[0])
            self.mode_ = "constant"

            return self

        self.model_ = clone(self.estimator)

        try:

            self.model_.fit(X, y)
            self.mode_ = "normal"

        except CatBoostError as e:

            if "Too few sampling units" not in str(e):
                raise

            self.model_ = clone(self.estimator)

            self.model_.set_params(
                bootstrap_type="No"
            )

            self.model_.fit(X, y)
            self.mode_ = "no_bootstrap"

        return self

    def predict(self, X):

        if self.constant_ is not None:

            return np.full(
                len(X),
                self.constant_
            )

        return self.model_.predict(X)


_original_create_imputers = create_imputers


def create_imputers(n_features, seed=42):

    methods = _original_create_imputers(
        n_features, seed
    )

    methods["CatBoost"].estimator = SafeCatBoostRegressor(
        methods["CatBoost"].estimator
    )

    return methods
