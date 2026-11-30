
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from scipy.signal import welch

from sklearn.model_selection import GroupKFold
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve
)

mne.set_log_level("ERROR")

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
MODELS = BASE / "models"

RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

CHANNELS = [
    "O1", "Oz", "O2",
    "P3", "Pz", "P4",
    "C3", "Cz", "C4",
    "F3", "Fz", "F4"
]

BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 40)
}

EPOCH_DURATION = 4
SEED = 42

# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_features(path):

    raw = mne.io.read_raw_edf(
        path,
        preload=True,
        verbose=False
    )

    mne.datasets.eegbci.standardize(raw)

    raw.pick(CHANNELS)
    raw.reorder_channels(CHANNELS)

    raw.filter(
        1, 40,
        verbose=False
    )

    fs = raw.info["sfreq"]

    epochs = mne.make_fixed_length_epochs(
        raw,
        duration=EPOCH_DURATION,
        preload=True
    )

    data = epochs.get_data() * 1e6

    frequencies, psd = welch(
        data,
        fs=fs,
        nperseg=int(EPOCH_DURATION * fs),
        axis=-1
    )

    total_mask = (
        (frequencies >= 1) &
        (frequencies <= 40)
    )

    total_power = np.trapezoid(
        psd[:, :, total_mask],
        frequencies[total_mask],
        axis=-1
    )

    features = []

    for epoch in range(len(data)):

        if not np.isfinite(data[epoch]).all():
            continue

        row = {}

        for ch, name in enumerate(CHANNELS):

            for band, (low, high) in BANDS.items():

                mask = (
                    (frequencies >= low) &
                    (frequencies <= high)
                )

                power = np.trapezoid(
                    psd[epoch, ch, mask],
                    frequencies[mask]
                )

                row[f"{name}_{band}_log"] = (
                    np.log10(power + 1e-12)
                )

                row[f"{name}_{band}_relative"] = (
                    power /
                    (total_power[epoch, ch] + 1e-12)
                )

        if np.isfinite(list(row.values())).all():
            features.append(row)

    return features


# ==========================================
# BUILD MACHINE LEARNING DATASET
# ==========================================

records = []
errors = []

for number in range(1, 110):

    subject = f"S{number:03d}"
    subject_records = []

    try:

        for run, label in [
            ("R01", 0),
            ("R02", 1)
        ]:

            path = (
                BASE / subject /
                f"{subject}{run}.edf"
            )

            features = extract_features(path)

            if not features:
                raise ValueError("No valid epochs")

            for epoch, row in enumerate(features):

                subject_records.append({
                    "participant": subject,
                    "epoch": epoch,
                    "label": label,
                    **row
                })

        records.extend(subject_records)

        print(f"{subject}: Features extracted")

    except Exception as e:

        errors.append({
            "participant": subject,
            "error": str(e)
        })

        print(f"{subject}: Skipped - {e}")


df = pd.DataFrame(records)

if df.empty:
    raise RuntimeError("No EEG features extracted")

df.to_csv(
    RESULTS / "ml_features.csv",
    index=False
)

pd.DataFrame(
    errors,
    columns=["participant", "error"]
).to_csv(
    RESULTS / "ml_errors.csv",
    index=False
)

feature_names = [
    c for c in df.columns
    if c not in [
        "participant", "epoch", "label"
    ]
]

X = df[feature_names]
y = df["label"]
groups = df["participant"]

if groups.nunique() < 5:
    raise RuntimeError(
        "At least five participants required"
    )

cv = GroupKFold(n_splits=5)

splits = list(cv.split(X, y, groups))

# Verify participant independence
for train, test in splits:

    assert not (
        set(groups.iloc[train]) &
        set(groups.iloc[test])
    )


# ==========================================
# MACHINE LEARNING MODELS
# ==========================================

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=SEED
        ))
    ]),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1,
            probability=False,
            random_state=SEED
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=SEED,
        n_jobs=-1
    )
}

metrics = []
predictions = []
roc_data = {}
matrices = {}

print("\nALPHALAB | MACHINE LEARNING")
print("=" * 50)

print("Participants:", groups.nunique())
print("EEG epochs:", len(df))
print("Features:", len(feature_names))


# ==========================================
# PARTICIPANT-INDEPENDENT VALIDATION
# ==========================================

for name, model in models.items():

    print(f"\nEvaluating {name}...")

    predicted = cross_val_predict(
        model,
        X,
        y,
        cv=splits,
        method="predict"
    )

    if name == "Random Forest":

        scores = cross_val_predict(
            model,
            X,
            y,
            cv=splits,
            method="predict_proba"
        )[:, 1]

    else:

        scores = cross_val_predict(
            model,
            X,
            y,
            cv=splits,
            method="decision_function"
        )

    metrics.append({
        "model": name,
        "accuracy":
            accuracy_score(y, predicted),
        "balanced_accuracy":
            balanced_accuracy_score(y, predicted),
        "precision":
            precision_score(
                y, predicted, zero_division=0
            ),
        "recall":
            recall_score(
                y, predicted, zero_division=0
            ),
        "f1":
            f1_score(
                y, predicted, zero_division=0
            ),
        "roc_auc":
            roc_auc_score(y, scores)
    })

    matrices[name] = confusion_matrix(
        y, predicted, labels=[0, 1]
    )

    fpr, tpr, _ = roc_curve(y, scores)
    roc_data[name] = (fpr, tpr)

    for i in range(len(df)):

        predictions.append({
            "model": name,
            "participant": groups.iloc[i],
            "epoch": df["epoch"].iloc[i],
            "actual": y.iloc[i],
            "predicted": predicted[i],
            "score": scores[i]
        })

    print(
        "Accuracy:",
        round(
            accuracy_score(y, predicted) * 100,
            2
        ),
        "%"
    )

    # Train final deployment model on all data
    model.fit(X, y)

    filename = (
        name.lower().replace(" ", "_")
        + ".joblib"
    )

    joblib.dump(
        {
            "model": model,
            "features": feature_names,
            "channels": CHANNELS,
            "bands": BANDS,
            "epoch_duration": EPOCH_DURATION,
            "labels": {
                0: "Eyes Open",
                1: "Eyes Closed"
            }
        },
        MODELS / filename
    )


# ==========================================
# EXPORT RESULTS
# ==========================================

summary = pd.DataFrame(metrics)

summary.to_csv(
    RESULTS / "ml_summary.csv",
    index=False
)

prediction_df = pd.DataFrame(predictions)

prediction_df.to_csv(
    RESULTS / "ml_predictions.csv",
    index=False
)

# Participant-level performance
prediction_df["correct"] = (
    prediction_df["actual"] ==
    prediction_df["predicted"]
)

participant_scores = (
    prediction_df.groupby(
        ["model", "participant"]
    )["correct"]
    .mean()
    .reset_index(name="accuracy")
)

participant_scores.to_csv(
    RESULTS / "ml_participant_scores.csv",
    index=False
)


# ==========================================
# MODEL COMPARISON
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

summary.set_index("model")[
    ["accuracy", "balanced_accuracy",
     "f1", "roc_auc"]
].plot(
    kind="bar",
    ax=ax
)

ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_xlabel("")
ax.set_title("AlphaLab | Model Performance")

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    RESULTS / "ml_model_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# CONFUSION MATRICES
# ==========================================

fig, axes = plt.subplots(
    1, 3, figsize=(15, 5)
)

for ax, (name, matrix) in zip(
    axes, matrices.items()
):

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=[
            "Eyes Open", "Eyes Closed"
        ]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(name)

plt.tight_layout()

plt.savefig(
    RESULTS / "ml_confusion_matrices.png",
    dpi=300
)

plt.close()


# ==========================================
# ROC CURVES
# ==========================================

plt.figure(figsize=(8, 7))

for name, (fpr, tpr) in roc_data.items():

    auc = summary.loc[
        summary["model"] == name,
        "roc_auc"
    ].iloc[0]

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc:.3f})"
    )

plt.plot(
    [0, 1], [0, 1],
    "--",
    color="grey",
    label="Chance"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("AlphaLab | ROC Analysis")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS / "ml_roc_curves.png",
    dpi=300
)

plt.close()


# ==========================================
# FEATURE IMPORTANCE
# ==========================================

forest = models["Random Forest"]

importance = pd.DataFrame({
    "feature": feature_names,
    "importance": forest.feature_importances_
}).sort_values(
    "importance",
    ascending=False
)

importance.to_csv(
    RESULTS / "ml_feature_importance.csv",
    index=False
)

top = importance.head(20).sort_values(
    "importance"
)

plt.figure(figsize=(10, 8))

plt.barh(
    top["feature"],
    top["importance"]
)

plt.xlabel("Impurity-based importance")
plt.title("AlphaLab | Random Forest Features")
plt.tight_layout()

plt.savefig(
    RESULTS / "ml_feature_importance.png",
    dpi=300
)

plt.close()


print("\nFINAL MODEL COMPARISON")
print("=" * 60)

print(
    summary.round(4).to_string(index=False)
)

print("\nMean participant-level accuracy:")

print(
    participant_scores.groupby(
        "model"
    )["accuracy"].mean()
)

print("\nTop 10 Random Forest features:")

print(
    importance.head(10).to_string(index=False)
)

print("\nMachine learning analysis complete.")

