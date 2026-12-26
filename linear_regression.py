import numpy as np


class LinearRegression:
    """Απλή OLS παλινδρόμηση y = X·w + b (bias trick)."""

    def __init__(self, rcond: float = 1e-12):
        self.w: np.ndarray | None = None       # βάρη (p,)
        self.b: float | None = None            # μεροληψία
        self.n_samples_: int | None = None
        self.n_features_: int | None = None
        self.rcond = rcond


    def _validate_X_y(
        self, X: np.ndarray, y: np.ndarray, *, allow_vector_y: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        if not (isinstance(X, np.ndarray) and isinstance(y, np.ndarray)):
            raise ValueError("X και y πρέπει να είναι numpy.ndarray")

        if X.ndim != 2:
            raise ValueError("X πρέπει να είναι διδιάστατος πίνακας")
        if y.ndim == 1 and allow_vector_y:
            y = y[:, None]             # (N,)  -> (N,1)
        if y.ndim != 2 or y.shape[1] != 1:
            raise ValueError("y πρέπει να είναι διάνυσμα στήλης σχήματος (N, 1)")
        if X.shape[0] != y.shape[0]:
            raise ValueError("Διαφορετικό πλήθος δειγμάτων σε X και y")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("Τα δεδομένα είναι κενά")
        if not (np.isfinite(X).all() and np.isfinite(y).all()):
            raise ValueError("Τα X και y δεν πρέπει να έχουν NaN ή άπειρες τιμές")
        return X, y

    @property
    def is_fitted(self) -> bool:
        return self.w is not None and self.b is not None

    
    #  fit / predict / evaluate
    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        """Εκπαίδευση με OLS. Fallback σε SVD όταν cond(XᵀX) είναι κακή."""
        X, y = self._validate_X_y(X, y)
        self.n_samples_, self.n_features_ = X.shape
        X_bias = np.hstack([X, np.ones((self.n_samples_, 1))])
        xtx = X_bias.T @ X_bias

        # Αριθμητική σταθερότητα
        cond_limit = 1 / np.finfo(xtx.dtype).eps
        if np.linalg.cond(xtx) > cond_limit:            # ill‑conditioned ➜ SVD
            theta = np.linalg.pinv(X_bias, rcond=self.rcond) @ y
        else:                                           
            theta = np.linalg.solve(xtx, X_bias.T @ y)

        theta = theta.ravel()  # (p+1,1) ➜ (p+1,)
        self.w = theta[:-1]
        self.b = float(theta[-1])
        return self

    # --- predict --------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        """ŷ = X·w + b με αποτέλεσμα σχήματος (N, 1)."""
        if not self.is_fitted:
            raise RuntimeError("Το μοντέλο δεν έχει εκπαιδευτεί – κάλεσε fit() πρώτα")
        if not isinstance(X, np.ndarray):
            raise ValueError("X πρέπει να είναι numpy.ndarray")
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError(f"X πρέπει να έχει σχήμα (_, {self.n_features_}), δόθηκε {X.shape}")
        return (X @ self.w + self.b)[:, None]      # (N, 1)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
        """Επιστρέφει (ŷ, MSE) με ŷ σχήματος (N, 1)."""
        X, y = self._validate_X_y(X, y)
        y_hat = self.predict(X)
        mse = float(np.mean((y_hat - y) ** 2))
        return y_hat, mse

    #  Αναπαράσταση
    def __repr__(self) -> str:
        if self.is_fitted:
            return f"LinearRegression(n_features={self.n_features_})"
        return "LinearRegression(unfitted)"
