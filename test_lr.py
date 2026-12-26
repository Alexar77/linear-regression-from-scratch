import random
import numpy as np
import inspect
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression as SklearnLR

from linear_regression import LinearRegression

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)


#  helper: ασφαλής υπολογισμός RMSE ανεξαρτήτως sklearn version

supports_squared = "squared" in inspect.signature(mean_squared_error).parameters


def rms_error(y_true, y_pred) -> float:
    if supports_squared:                       # sklearn ≥ 0.22
        return mean_squared_error(y_true, y_pred, squared=False)
    return mean_squared_error(y_true, y_pred) ** 0.5


# ------------------------------------------------------------ #
def train_and_evaluate(seed: int):
    X, y = fetch_california_housing(return_X_y=True, as_frame=False)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.30, random_state=seed
    )

    # δική μας
    my_lr = LinearRegression().fit(X_tr, y_tr)
    _, mse_tr = my_lr.evaluate(X_tr, y_tr)
    _, mse_te = my_lr.evaluate(X_te, y_te)
    rmse_tr_my, rmse_te_my = mse_tr ** 0.5, mse_te ** 0.5

    # scikit-learn
    skl_lr = SklearnLR()
    skl_lr.fit(X_tr, y_tr)
    rmse_tr_skl = rms_error(y_tr, skl_lr.predict(X_tr))
    rmse_te_skl = rms_error(y_te, skl_lr.predict(X_te))

    return rmse_tr_my, rmse_te_my, rmse_tr_skl, rmse_te_skl


# ------------------------------------------------------------ #
def single_split_demo():
    rmse_tr_my, rmse_te_my, rmse_tr_skl, rmse_te_skl = train_and_evaluate(RANDOM_SEED)
    print("=== 3.1  Μοναδικό split (seed=42) ===")
    print(f"Δική μας RMSE         : train={rmse_tr_my:.4f}  test={rmse_te_my:.4f}")
    print(f"scikit-learn RMSE     : train={rmse_tr_skl:.4f}  test={rmse_te_skl:.4f}\n")


def repeated_experiment(n_runs: int = 20):
    rng = np.random.default_rng(2025)
    seeds = rng.integers(0, 2 ** 32 - 1, size=n_runs)

    rmse_my, rmse_skl = [], []
    for s in seeds:
        _, rmse_te_my, _, rmse_te_skl = train_and_evaluate(int(s))
        rmse_my.append(rmse_te_my)
        rmse_skl.append(rmse_te_skl)

    return np.array(rmse_my), np.array(rmse_skl)


def main():
    single_split_demo()

    rmse_my, rmse_skl = repeated_experiment()
    mean_my, std_my = rmse_my.mean(), rmse_my.std(ddof=1)
    mean_skl, std_skl = rmse_skl.mean(), rmse_skl.std(ddof=1)
    diff_mean, diff_std = abs(mean_my - mean_skl), abs(std_my - std_skl)

    print("=== 3.2/3.3  20 επαναλήψεις ===")
    print(f"Δική μας         → mean={mean_my:.4f}  std={std_my:.4f}")
    print(f"scikit-learn     → mean={mean_skl:.4f}  std={std_skl:.4f}")
    print(f"Διαφορά μέσων    : {diff_mean:.6f}")
    print(f"Διαφορά std      : {diff_std:.6f}")


if __name__ == "__main__":
    main()
