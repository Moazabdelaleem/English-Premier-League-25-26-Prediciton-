"""
models.py
---------
Model training and evaluation utilities for the EPL match outcome predictor.

Why these five models?
- Logistic Regression: Linear boundary, interpretable, fast. Chosen because
  football prediction is inherently noisy; a simple model generalises well.
- Random Forest: Handles non-linearities; used as an ensemble baseline.
- Decision Tree: Included for interpretability comparison (spoiler: it overfits).
- XGBoost: State-of-the-art on tabular data; also used for feature importance.
- Voting Ensemble: Combines all three best models — but empirically adds no gain
  over Logistic Regression alone on this dataset.

Hyperparameter tuning uses GridSearchCV with 5-fold cross-validation.
The temporal train/test split is done manually (not inside CV) to avoid
leaking future match data into training.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from xgboost import XGBClassifier

from features import FEATURE_COLS


# ── Hyperparameter grids ─────────────────────────────────────────────────────

LR_PARAM_GRID = {
    "C": [0.01, 0.1, 1, 10],               # Regularisation strength (inverse)
    "max_iter": [200, 500],
    "class_weight": ["balanced"],           # Compensates for home-win dominance
}

RF_PARAM_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [None, 5, 10],
    "min_samples_split": [2, 5],
}

XGB_PARAM_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5],
    "learning_rate": [0.05, 0.1],
    "subsample": [0.8, 1.0],
}


def temporal_split(df: pd.DataFrame, train_ratio: float = 0.8):
    """
    Split data chronologically (no shuffling).

    Why temporal rather than random?
    A random split would place some 2025 matches in the training set whilst
    earlier matches appear in the test set — effectively using future data
    to predict past outcomes. Temporal splitting mirrors real deployment.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-complete dataframe, sorted by Date.
    train_ratio : float
        Fraction of rows used for training.

    Returns
    -------
    X_train, X_test, y_train, y_test, scaler
    """
    split_idx = int(len(df) * train_ratio)
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]

    X_train = train[FEATURE_COLS].values
    X_test = test[FEATURE_COLS].values
    y_train = train["Target"].values
    y_test = test["Target"].values

    # Fit scaler ONLY on training data; apply to test — prevents data leakage
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print(f"Train: {len(train):,} matches | Test: {len(test):,} matches")
    return X_train, X_test, y_train, y_test, scaler


def tune_model(estimator, param_grid, X_train, y_train, cv: int = 5):
    """
    Run GridSearchCV and return the best estimator.

    Uses accuracy as the scoring metric (consistent with final evaluation).
    n_jobs=-1 parallelises across all CPU cores.
    """
    gs = GridSearchCV(
        estimator,
        param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        verbose=0,
    )
    gs.fit(X_train, y_train)
    print(f"  Best params: {gs.best_params_}")
    print(f"  Best CV accuracy: {gs.best_score_:.1%}")
    return gs.best_estimator_


def train_all_models(X_train, X_test, y_train, y_test):
    """
    Train, tune, and evaluate all five classifiers.

    Returns
    -------
    results : dict
        {model_name: test_accuracy}
    best_model : sklearn estimator
        The model with the highest test accuracy.
    best_model_name : str
    """
    results = {}

    # ── 1. Logistic Regression ───────────────────────────────────────────────
    print("\n[1/5] Logistic Regression")
    lr = tune_model(
        LogisticRegression(solver="lbfgs", multi_class="multinomial", random_state=42),
        LR_PARAM_GRID, X_train, y_train,
    )
    results["Logistic Regression"] = accuracy_score(y_test, lr.predict(X_test))

    # ── 2. Random Forest ─────────────────────────────────────────────────────
    print("\n[2/5] Random Forest")
    rf = tune_model(
        RandomForestClassifier(random_state=42),
        RF_PARAM_GRID, X_train, y_train,
    )
    results["Random Forest"] = accuracy_score(y_test, rf.predict(X_test))

    # ── 3. Decision Tree (no tuning — baseline interpretability model) ───────
    print("\n[3/5] Decision Tree")
    dt = DecisionTreeClassifier(max_depth=6, random_state=42)
    dt.fit(X_train, y_train)
    results["Decision Tree"] = accuracy_score(y_test, dt.predict(X_test))
    print(f"  Test accuracy: {results['Decision Tree']:.1%}")

    # ── 4. XGBoost ───────────────────────────────────────────────────────────
    print("\n[4/5] XGBoost")
    xgb = tune_model(
        XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=42,
        ),
        XGB_PARAM_GRID, X_train, y_train,
    )
    results["XGBoost"] = accuracy_score(y_test, xgb.predict(X_test))

    # ── 5. Soft Voting Ensemble (LR + RF + XGB) ───────────────────────────────
    print("\n[5/5] Voting Ensemble")
    ensemble = VotingClassifier(
        estimators=[("lr", lr), ("rf", rf), ("xgb", xgb)],
        voting="soft",
    )
    ensemble.fit(X_train, y_train)
    results["Ensemble"] = accuracy_score(y_test, ensemble.predict(X_test))
    print(f"  Test accuracy: {results['Ensemble']:.1%}")

    # Summary
    print("\n" + "=" * 50)
    print("MODEL COMPARISON")
    print("=" * 50)
    for name, acc in sorted(results.items(), key=lambda x: -x[1]):
        print(f"  {name:25s}: {acc:.1%}")

    # Return best model
    best_name = max(results, key=results.get)
    model_map = {
        "Logistic Regression": lr,
        "Random Forest": rf,
        "Decision Tree": dt,
        "XGBoost": xgb,
        "Ensemble": ensemble,
    }
    return results, model_map[best_name], best_name


def evaluate_best_model(model, X_train, X_test, y_train, y_test, name: str):
    """
    Full evaluation of the best model:
        - Classification report (precision, recall, F1 per class)
        - Confusion matrix heatmap
        - 5-fold cross-validation on training data
    """
    y_pred = model.predict(X_test)

    print(f"\n{'='*60}")
    print(f"DETAILED RESULTS: {name}")
    print(f"{'='*60}")
    print(classification_report(y_test, y_pred, target_names=["Away Win", "Draw", "Home Win"]))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Away Win", "Draw", "Home Win"],
        yticklabels=["Away Win", "Draw", "Home Win"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {name}")
    plt.tight_layout()
    plt.savefig("../outputs/confusion_matrix.png", dpi=150)
    plt.show()

    # Cross-validation (on training data only)
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    print(f"\nCV Scores (5-fold): {[f'{s:.1%}' for s in cv_scores]}")
    print(f"Mean: {cv_scores.mean():.1%} (+/- {cv_scores.std() * 2:.1%})")
