# Linear Regression from Scratch

Ordinary least squares linear regression written with NumPy only, and compared with scikit-learn on the California Housing dataset.

I wrote it for the Artificial Intelligence course at Harokopio University of Athens. The code comments and the program output are in Greek.

## How it works

- A column of ones is added to the data, so the weights `w` and the bias `b` are found together.
- The model solves the normal equations directly.
- If that system is too unstable, for example when two columns carry the same information, it uses the SVD-based pseudoinverse instead.
- `fit`, `predict` and `evaluate` check their input and give a clear error if it is wrong.

## Result

RMSE on the test set over 20 random 70/30 splits:

| | Mean RMSE | Standard deviation |
|---|---:|---:|
| This implementation | 0.7253 | 0.0088 |
| scikit-learn | 0.7253 | 0.0088 |

## Run it

You need Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python compare_with_sklearn.py   # downloads the dataset the first time
python -m pytest                 # tests, no download needed
```

Using it in your own code:

```python
import numpy as np
from linear_regression import LinearRegression

X = np.array([[1.0], [2.0], [3.0]])
y = np.array([3.0, 5.0, 7.0])

model = LinearRegression().fit(X, y)
print(model.w, model.b)          # about [2.] and 1.0
```

## Files

| File | What it is |
|---|---|
| `linear_regression.py` | The model |
| `compare_with_sklearn.py` | The comparison with scikit-learn |
| `tests/` | Automated tests |

## Changes since the coursework version

- Empty data is now rejected. Before, it was accepted without a warning.
- Missing or infinite values now give a clear error message.
- The tests were added, and `test_lr.py` was renamed to `compare_with_sklearn.py` because it is an experiment and not a test.

The comparison and the tests were last run with Python 3.10, NumPy 2.2 and scikit-learn 1.7.

## Author

Alex Aratos
