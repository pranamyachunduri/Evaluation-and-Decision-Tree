"""Boundary and regression-style checks for the project."""
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error

def run_tests():
    # Single-row fit/predict: supported by sklearn.
    X_one = np.array([[1.0, 2.0]])
    y_one = np.array([0])
    one = DecisionTreeClassifier(random_state=42).fit(X_one, y_one)
    assert one.predict(X_one).tolist() == [0]

    # Duplicate observations with same label should remain predictable.
    X_dup = np.array([[1, 1], [1, 1], [2, 2], [2, 2]])
    y_dup = np.array([0, 0, 1, 1])
    dup = DecisionTreeClassifier(random_state=42).fit(X_dup, y_dup)
    assert dup.predict([[1, 1], [2, 2]]).tolist() == [0, 1]

    # Empty input is rejected clearly by scikit-learn (expected error).
    try:
        DecisionTreeClassifier().fit(np.empty((0, 2)), np.array([]))
    except ValueError:
        empty_rejected = True
    else:
        empty_rejected = False
    assert empty_rejected

    # Regression metrics on exact values and zero values.
    actual = np.array([0.0, -2.0, 4.0])
    pred = np.array([0.0, -1.0, 3.0])
    assert mean_absolute_error(actual, pred) == 2/3
    assert np.isclose(mean_squared_error(actual, pred), 2/3)

    print("PASS: single-item input")
    print("PASS: duplicate observations")
    print("PASS: empty input rejected with ValueError (expected)")
    print("PASS: zero and negative values in regression metric test")

if __name__ == "__main__":
    run_tests()
