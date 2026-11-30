
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupKFold
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    f1_score
)

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"

SEED = 42

# ==========================================
# LOAD EXISTING EEG FEATURES
# ==========================================

df = pd.read_csv(
    RESULTS / "ml_features.csv"
)

metadata = [
    "participant", "epoch", "label"
]

features = [
    c for c in df.columns
    if c not in metadata
]

y = df["label"]
groups = df["participant"]

assert len(features) == 120
assert df[features].notna().all().all()
assert np.isfinite(df[features]).all().all()
assert set(y.unique()) == {0, 1}

# ==========================================
# PARTICIPANT-INDEPENDENT VALIDATION
# ==========================================

cv = GroupKFold(n_splits=5)

splits = list(
    cv.split(df[features], y, groups)
)

for train, test in splits:

    train_subjects = set(groups.iloc[train])
    test_subjects = set(groups.iloc[test])

    assert train_subjects.isdisjoint(
        test_subjects
    )

    assert set(y.iloc[train]) == {0, 1}
    assert set(y.iloc[test]) == {0, 1}

print("Participant leakage checks passed.")

# ==========================================
# DEFINE FEATURE CONFIGURATIONS
# ==========================================

occipital = ["O1", "Oz", "O2"]

configurations = {

    "Occipital relative alpha": [
        f"{ch}_alpha_relative"
        for ch in occipital
    ],

    "Occipital alpha": [
        c for c in features
        if c.split("_")[0] in occipital
        and "_alpha_" in c
    ],

    "All-channel alpha": [
        c for c in features
        if "_alpha_" in c
    ],

    "Non-alpha features": [
        c for c in features
        if "_alpha_" not in c
    ],

    "Full spectral model": features
}

results = []
all_predictions = []

# ==========================================
# CHANCE-LEVEL BASELINE
# ==========================================

dummy = DummyClassifier(
    strategy="prior"
)

dummy_predictions = cross_val_predict(
    dummy,
    df[features],
    y,
    cv=splits
)

dummy_scores = cross_val_predict(
    dummy,
    df[features],
    y,
    cv=splits,
    method="predict_proba"
)[:, 1]

results.append({
    "configuration": "Dummy baseline",
    "features": 0,
    "accuracy": accuracy_score(
        y, dummy_predictions
    ),
    "balanced_accuracy":
        balanced_accuracy_score(
            y, dummy_predictions
        ),
    "f1": f1_score(
        y, dummy_predictions,
        zero_division=0
    ),
    "roc_auc": roc_auc_score(
        y, dummy_scores
    ),
    "participant_accuracy": np.nan,
    "ci_lower": np.nan,
    "ci_upper": np.nan
})

# ==========================================
# BOOTSTRAP CONFIDENCE INTERVALS
# ==========================================

def participant_bootstrap(predictions):

    accuracy = (
        predictions.groupby("participant")
        ["correct"].mean().to_numpy()
    )

    rng = np.random.default_rng(SEED)

    samples = rng.choice(
        accuracy,
        size=(2000, len(accuracy)),
        replace=True
    ).mean(axis=1)

    return (
        accuracy.mean(),
        np.percentile(samples, 2.5),
        np.percentile(samples, 97.5)
    )

# ==========================================
# FEATURE ABLATION STUDY
# ==========================================

for name, columns in configurations.items():

    print(f"\nEvaluating: {name}")
    print("Features:", len(columns))

    X = df[columns]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=SEED
        ))
    ])

    predicted = cross_val_predict(
        model,
        X,
        y,
        cv=splits,
        method="predict"
    )

    scores = cross_val_predict(
        model,
        X,
        y,
        cv=splits,
        method="decision_function"
    )

    predictions = pd.DataFrame({
        "configuration": name,
        "participant": groups,
        "actual": y,
        "predicted": predicted,
        "correct": (
            y.to_numpy() == predicted
        ).astype(int),
        "score": scores
    })

    participant_mean, lower, upper = (
        participant_bootstrap(predictions)
    )

    results.append({
        "configuration": name,
        "features": len(columns),
        "accuracy": accuracy_score(
            y, predicted
        ),
        "balanced_accuracy":
            balanced_accuracy_score(
                y, predicted
            ),
        "f1": f1_score(
            y, predicted
        ),
        "roc_auc": roc_auc_score(
            y, scores
        ),
        "participant_accuracy":
            participant_mean,
        "ci_lower": lower,
        "ci_upper": upper
    })

    all_predictions.append(predictions)

    print(
        f"Accuracy: "
        f"{accuracy_score(y, predicted):.2%}"
    )

    print(
        f"ROC-AUC: "
        f"{roc_auc_score(y, scores):.4f}"
    )

# ==========================================
# EXPORT RESULTS
# ==========================================

summary = pd.DataFrame(results)

summary.to_csv(
    RESULTS / "validation_summary.csv",
    index=False
)

prediction_df = pd.concat(
    all_predictions,
    ignore_index=True
)

prediction_df.to_csv(
    RESULTS / "validation_predictions.csv",
    index=False
)

# ==========================================
# PERFORMANCE COMPARISON
# ==========================================

fig, ax = plt.subplots(figsize=(12, 7))

summary.set_index("configuration")[
    ["accuracy", "roc_auc", "f1"]
].plot(
    kind="barh",
    ax=ax
)

ax.axvline(
    0.5,
    color="grey",
    linestyle="--",
    label="Chance accuracy / AUC"
)

ax.set_xlim(0, 1.05)
ax.set_xlabel("Performance score")
ax.set_ylabel("")
ax.set_title(
    "AlphaLab | EEG Feature Ablation Study"
)

ax.legend()
plt.tight_layout()

plt.savefig(
    RESULTS / "validation_comparison.png",
    dpi=300
)

plt.close()

# ==========================================
# PARTICIPANT-LEVEL CONFIDENCE INTERVALS
# ==========================================

valid = summary.dropna(
    subset=["participant_accuracy"]
)

means = valid["participant_accuracy"]

fig, ax = plt.subplots(figsize=(11, 6))

ax.errorbar(
    means,
    valid["configuration"],
    xerr=[
        means - valid["ci_lower"],
        valid["ci_upper"] - means
    ],
    fmt="o",
    capsize=5,
    markersize=7
)

ax.axvline(
    0.5,
    color="grey",
    linestyle="--"
)

ax.set_xlim(0.4, 1.0)
ax.set_xlabel("Participant-level accuracy")
ax.set_title(
    "AlphaLab | Bootstrap 95% Confidence Intervals"
)

plt.tight_layout()

plt.savefig(
    RESULTS / "validation_confidence.png",
    dpi=300
)

plt.close()

# ==========================================
# BASIC AUTOMATED DATA CHECKS
# ==========================================

assert not df.duplicated(
    subset=[
        "participant", "label", "epoch"
    ]
).any()

assert len(
    configurations["Occipital relative alpha"]
) == 3

assert len(
    configurations["Occipital alpha"]
) == 6

assert len(
    configurations["All-channel alpha"]
) == 24

assert len(
    configurations["Non-alpha features"]
) == 96

assert len(
    configurations["Full spectral model"]
) == 120

print("\nDATA VALIDATION CHECKS PASSED")

print("\nALPHALAB | VALIDATION RESULTS")
print("=" * 75)

print(
    summary.round(4).to_string(index=False)
)

print("\nParticipants:", groups.nunique())
print("EEG epochs:", len(df))

print("\nValidation complete.")

