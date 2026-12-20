import numpy as np
import pandas as pd

def generate_mcar(X, missing_rate, columns, seed=42):

    rng = np.random.default_rng(seed)

    n_rows = len(X)
    n_cols = len(columns)

    total_cells = n_rows * n_cols
    n_missing = round(total_cells * missing_rate)

    indices = rng.choice(
        total_cells,
        size=n_missing,
        replace=False
    )

    mask = pd.DataFrame(
        False,
        index=X.index,
        columns=X.columns
    )

    partial_mask = np.zeros(total_cells, dtype=bool)
    partial_mask[indices] = True

    mask[columns] = partial_mask.reshape(n_rows, n_cols)

    X_missing = X.mask(mask)

    return X_missing, mask


def weighted_mask(weights, missing_rate, seed=42):

    rng = np.random.default_rng(seed)

    n_missing = round(weights.size * missing_rate)

    keys = rng.exponential(size=weights.shape)
    keys /= weights

    mask = np.zeros(weights.size, dtype=bool)

    if n_missing > 0:
        indices = np.argpartition(
            keys.ravel(), n_missing - 1
        )[:n_missing]

        mask[indices] = True

    return mask.reshape(weights.shape)


def generate_mar(X, missing_rate, columns, anchor, seed=42):

    if anchor in columns:
        raise ValueError("Опорный признак нельзя удалять")

    ranks = X[anchor].rank(pct=True).to_numpy()

    weights = np.exp(4 * (ranks - 0.5))

    weights = np.broadcast_to(
        weights[:, None],
        (len(X), len(columns))
    )

    partial_mask = weighted_mask(
        weights, missing_rate, seed
    )

    mask = pd.DataFrame(
        False,
        index=X.index,
        columns=X.columns
    )

    mask[columns] = partial_mask

    return X.mask(mask), mask


def generate_mnar(X, missing_rate, columns, seed=42):

    ranks = X[columns].rank(pct=True).to_numpy()

    weights = np.exp(4 * (ranks - 0.5))

    partial_mask = weighted_mask(
        weights, missing_rate, seed
    )

    mask = pd.DataFrame(
        False,
        index=X.index,
        columns=X.columns
    )

    mask[columns] = partial_mask

    return X.mask(mask), mask
