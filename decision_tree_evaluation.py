"""
Week 04: Evaluation and Decision Tree
Dataset: sklearn.datasets.load_wine (built-in; no external data download).
All model selection is performed on training/development folds. The test set
is held out until the selected configuration is evaluated once.
"""
import json
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

def main():
    wine = load_wine()
    X, y = wine.data, wine.target
    class_names = list(wine.target_names)

    # Stratified 60/20/20 split: train, development, final test.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, random_state=RANDOM_STATE, stratify=y
    )
    X_dev, X_test, y_dev, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp
    )

    print("DATASET: sklearn load_wine")
    print(f"Total rows: {len(X)} | Features: {X.shape[1]} | Classes: {class_names}")
    print(f"Split sizes -> train: {len(X_train)}, development: {len(X_dev)}, test: {len(X_test)}")
    print("Split strategy: stratified 60% train / 20% development / 20% test")
    print("Pipeline: DecisionTreeClassifier; no scaling required for tree models.")
    print("\nDEPTH COMPARISON (fit on training set; score on training and development)")
    for depth in (1, 3, 5):
        model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        model.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, model.predict(X_train))
        dev_acc = accuracy_score(y_dev, model.predict(X_dev))
        print(f"depth={depth}: train_accuracy={train_acc:.4f}, development_accuracy={dev_acc:.4f}")

    print("\nSHALLOW VS UNRESTRICTED TREE")
    for label, depth in (("shallow (depth=1)", 1), ("unrestricted (None)", None)):
        model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        model.fit(X_train, y_train)
        print(f"{label}: train_accuracy={accuracy_score(y_train, model.predict(X_train)):.4f}, "
              f"development_accuracy={accuracy_score(y_dev, model.predict(X_dev)):.4f}")

    # Small grid: candidate settings selected using stratified CV on training data only.
    print("\nDEVELOPMENT-FOLD GRID SEARCH (Stratified 5-fold CV within training set)")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = []
    for depth in (1, 3, 5, None):
        for leaf in (1, 3, 5):
            model = DecisionTreeClassifier(
                max_depth=depth, min_samples_leaf=leaf, random_state=RANDOM_STATE
            )
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro")
            candidates.append({
                "max_depth": depth,
                "min_samples_leaf": leaf,
                "mean_cv_macro_f1": float(scores.mean()),
                "std_cv_macro_f1": float(scores.std())
            })
            print(f"depth={depth}, min_samples_leaf={leaf}: "
                  f"mean_macro_f1={scores.mean():.4f} (+/- {scores.std():.4f})")

    best = max(candidates, key=lambda row: row["mean_cv_macro_f1"])
    print("\nSELECTED CONFIGURATION (highest training-fold mean macro F1)")
    print(json.dumps(best, indent=2))

    # Development set is used as a separate check; test is untouched until now.
    selected = DecisionTreeClassifier(
        max_depth=best["max_depth"],
        min_samples_leaf=best["min_samples_leaf"],
        random_state=RANDOM_STATE
    )
    selected.fit(X_train, y_train)
    dev_pred = selected.predict(X_dev)
    print(f"Selected model development macro F1: {f1_score(y_dev, dev_pred, average='macro'):.4f}")

    # Final refit on train + development after configuration selection, then one test evaluation.
    X_train_dev = np.vstack([X_train, X_dev])
    y_train_dev = np.concatenate([y_train, y_dev])
    final_model = DecisionTreeClassifier(
        max_depth=best["max_depth"],
        min_samples_leaf=best["min_samples_leaf"],
        random_state=RANDOM_STATE
    )
    final_model.fit(X_train_dev, y_train_dev)
    test_pred = final_model.predict(X_test)

    cm = confusion_matrix(y_test, test_pred, labels=[0, 1, 2])
    macro_f1 = f1_score(y_test, test_pred, average="macro")
    print("\nFINAL HELD-OUT TEST RESULTS")
    print("Confusion matrix (rows=actual classes, columns=predicted classes)")
    print("Labels:", class_names)
    print(cm)
    print(f"Test accuracy: {accuracy_score(y_test, test_pred):.4f}")
    print(f"Test macro F1: {macro_f1:.4f}")
    print("\nPer-class precision / recall / F1:")
    print(classification_report(y_test, test_pred, target_names=class_names, digits=4, zero_division=0))

    mistakes = np.where(y_test != test_pred)[0]
    if len(mistakes):
        i = int(mistakes[0])
        print("Example class error:")
        print(f"Test row index within held-out set: {i}; actual={class_names[y_test[i]]}; "
              f"predicted={class_names[test_pred[i]]}.")
        print("The two classes have overlapping values across some measured features; "
              "a threshold-based tree can therefore send a borderline sample to the neighboring class.")
    else:
        print("Example class error: none on this particular held-out split; all test examples were classified correctly.")

    # Small independent regression metric example.
    actual = np.array([3.0, 5.0, 7.0, 9.0, 11.0])
    predicted = np.array([2.5, 5.5, 6.0, 10.0, 10.0])
    mae = float(np.mean(np.abs(actual - predicted)))
    mse = float(np.mean((actual - predicted) ** 2))
    rmse = float(np.sqrt(mse))
    print("\nSEPARATE NUMERIC REGRESSION EXAMPLE")
    print("Actual:", actual.tolist())
    print("Predicted:", predicted.tolist())
    print(f"MAE={mae:.4f}, MSE={mse:.4f}, RMSE={rmse:.4f}")

if __name__ == "__main__":
    main()
