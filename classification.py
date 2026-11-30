
from pathlib import Path
import tempfile

import streamlit as st
import mne
import numpy as np
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

from scipy.signal import welch


BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
MODELS = BASE / "models"

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "SVM": "svm.joblib",
    "Random Forest": "random_forest.joblib"
}


# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource
def load_model(name):

    path = MODELS / MODEL_FILES[name]

    return joblib.load(path)


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_features(path, bundle):

    channels = bundle["channels"]
    bands = bundle["bands"]
    duration = bundle["epoch_duration"]

    raw = mne.io.read_raw_edf(
        path,
        preload=True,
        verbose=False
    )

    mne.datasets.eegbci.standardize(raw)

    missing = [
        ch for ch in channels
        if ch not in raw.ch_names
    ]

    if missing:
        raise ValueError(
            "Missing required electrodes: "
            + ", ".join(missing)
        )

    fs = raw.info["sfreq"]

    if not np.isclose(fs, 160):
        raise ValueError(
            "This prototype requires 160 Hz EEG "
            "to match the training dataset."
        )

    raw.pick(channels)
    raw.reorder_channels(channels)

    raw.filter(
        1, 40,
        verbose=False
    )

    epochs = mne.make_fixed_length_epochs(
        raw,
        duration=duration,
        preload=True,
        verbose=False
    )

    data = epochs.get_data() * 1e6

    frequencies, psd = welch(
        data,
        fs=fs,
        nperseg=int(duration * fs),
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
    metadata = []

    for epoch in range(len(data)):

        if not np.isfinite(data[epoch]).all():
            continue

        row = {}

        for ch, name in enumerate(channels):

            for band, (low, high) in bands.items():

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

            metadata.append({
                "epoch": epoch + 1,
                "start_seconds": (
                    epochs.events[epoch, 0]
                    - raw.first_samp
                ) / fs
            })

    if not features:
        raise ValueError("No valid EEG epochs found.")

    X = pd.DataFrame(features)

    X = X[bundle["features"]]

    return X, pd.DataFrame(metadata)


# ==========================================
# CLASSIFICATION INTERFACE
# ==========================================

def render_classification():

    st.title("EEG Classification Studio")

    st.caption(
        "Participant-independent machine learning "
        "for resting-state EEG"
    )

    st.warning(
        "Experimental research classifier. "
        "Not a clinical diagnostic tool."
    )

    prediction_tab, performance_tab, importance_tab = (
        st.tabs([
            "EEG Prediction",
            "Model Performance",
            "Feature Importance"
        ])
    )


    # ======================================
    # PREDICTION
    # ======================================

    with prediction_tab:

        model_name = st.selectbox(
            "Classification model",
            list(MODEL_FILES)
        )

        st.caption(
            "Logistic Regression is the default "
            "because it is computationally efficient "
            "and achieved the highest cross-validated "
            "ROC-AUC."
        )

        uploaded = st.file_uploader(
            "Upload EEG recording",
            type=["edf"],
            key="classification_upload"
        )

        with st.expander("Recording requirements"):

            st.write(
                "Sampling frequency: 160 Hz"
            )

            st.write(
                "Required electrodes: O1, Oz, O2, "
                "P3, Pz, P4, C3, Cz, C4, F3, Fz, F4"
            )

            st.write(
                "At least four seconds of EEG. "
                "Montage, reference and acquisition "
                "conditions should match the "
                "training data."
            )

        if uploaded is not None:

            if uploaded.size > 50 * 1024 * 1024:

                st.error(
                    "Maximum supported file size: 50 MB."
                )

            elif st.button(
                "Classify EEG",
                type="primary"
            ):

                try:

                    with st.spinner(
                        "Extracting EEG features..."
                    ):

                        bundle = load_model(
                            model_name
                        )

                        model = bundle["model"]

                        with tempfile.TemporaryDirectory() as folder:

                            path = (
                                Path(folder) /
                                "recording.edf"
                            )

                            path.write_bytes(
                                uploaded.getvalue()
                            )

                            X, output = (
                                extract_features(
                                    path, bundle
                                )
                            )

                        predicted = model.predict(X)

                        output["prediction"] = [
                            "Eyes Closed" if p == 1
                            else "Eyes Open"
                            for p in predicted
                        ]

                        if hasattr(
                            model, "predict_proba"
                        ):

                            closed_index = list(
                                model.classes_
                            ).index(1)

                            output["score"] = (
                                model.predict_proba(X)
                                [:, closed_index]
                            )

                            score_label = (
                                "Estimated eyes-closed probability"
                            )

                            boundary = 0.5

                        else:

                            output["score"] = (
                                model.decision_function(X)
                            )

                            score_label = (
                                "SVM decision score"
                            )

                            boundary = 0

                    closed = (
                        predicted == 1
                    ).sum()

                    opened = (
                        predicted == 0
                    ).sum()

                    total = len(predicted)

                    if closed > opened:

                        overall = "Eyes Closed"

                    elif opened > closed:

                        overall = "Eyes Open"

                    else:

                        overall = "Mixed / tied"

                    st.subheader(
                        "Classification results"
                    )

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Majority prediction",
                        overall
                    )

                    c2.metric(
                        "Eyes-open epochs",
                        f"{opened}/{total}"
                    )

                    c3.metric(
                        "Eyes-closed epochs",
                        f"{closed}/{total}"
                    )

                    st.progress(
                        float(closed / total)
                    )

                    st.caption(
                        "Proportion of epochs "
                        "classified as eyes closed."
                    )

                    fig = px.bar(
                        output,
                        x="start_seconds",
                        y="score",
                        color="prediction",
                        color_discrete_map={
                            "Eyes Open": "#60a5fa",
                            "Eyes Closed": "#2dd4bf"
                        },
                        template="plotly_dark",
                        title="Predictions across time"
                    )

                    fig.add_hline(
                        y=boundary,
                        line_dash="dash",
                        annotation_text="Decision boundary"
                    )

                    fig.update_layout(
                        xaxis_title="Time (seconds)",
                        yaxis_title=score_label
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    st.dataframe(
                        output,
                        hide_index=True,
                        use_container_width=True
                    )

                    st.download_button(
                        "Download predictions",
                        output.to_csv(index=False),
                        file_name="eeg_predictions.csv",
                        mime="text/csv"
                    )

                    st.info(
                        "Model scores are not clinically "
                        "validated confidence estimates. "
                        "The final models were trained "
                        "on all available PhysioNet "
                        "participants."
                    )

                except Exception as e:

                    st.error(
                        f"Classification failed: {e}"
                    )


    # ======================================
    # MODEL PERFORMANCE
    # ======================================

    with performance_tab:

        summary_path = RESULTS / "ml_summary.csv"

        if not summary_path.exists():

            st.warning(
                "Run machine_learning.py first."
            )

        else:

            summary = pd.read_csv(summary_path)

            best_accuracy = summary.loc[
                summary["accuracy"].idxmax()
            ]

            best_auc = summary.loc[
                summary["roc_auc"].idxmax()
            ]

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Best accuracy",
                f"{best_accuracy['accuracy']:.2%}"
            )

            c2.metric(
                "Best ROC-AUC",
                f"{best_auc['roc_auc']:.4f}"
            )

            c3.metric(
                "Validation",
                "5-fold grouped"
            )

            metrics = summary.melt(
                id_vars="model",
                value_vars=[
                    "accuracy",
                    "balanced_accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "roc_auc"
                ],
                var_name="metric",
                value_name="score"
            )

            fig = px.bar(
                metrics,
                x="model",
                y="score",
                color="metric",
                barmode="group",
                template="plotly_dark",
                title="Classifier comparison"
            )

            fig.update_yaxes(range=[0, 1.05])

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.dataframe(
                summary,
                hide_index=True,
                use_container_width=True
            )

            for filename, title in [
                (
                    "ml_confusion_matrices.png",
                    "Confusion matrices"
                ),
                (
                    "ml_roc_curves.png",
                    "ROC curves"
                )
            ]:

                path = RESULTS / filename

                if path.exists():

                    st.subheader(title)

                    st.image(
                        str(path),
                        use_container_width=True
                    )

            scores_path = (
                RESULTS / "ml_participant_scores.csv"
            )

            if scores_path.exists():

                scores = pd.read_csv(scores_path)

                fig = px.box(
                    scores,
                    x="model",
                    y="accuracy",
                    points="all",
                    template="plotly_dark",
                    title="Participant-level accuracy"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.caption(
                "Performance estimates use grouped "
                "cross-validation within EEGMMIDB. "
                "External dataset validation has "
                "not been performed."
            )


    # ======================================
    # FEATURE IMPORTANCE
    # ======================================

    with importance_tab:

        path = (
            RESULTS / "ml_feature_importance.csv"
        )

        if not path.exists():

            st.warning(
                "Feature importance unavailable."
            )

        else:

            importance = pd.read_csv(path)

            count = st.slider(
                "Number of features",
                5, 40, 20
            )

            top = importance.head(
                count
            ).sort_values("importance")

            fig = px.bar(
                top,
                x="importance",
                y="feature",
                orientation="h",
                template="plotly_dark",
                color="importance",
                color_continuous_scale="Teal",
                title="Random Forest feature importance"
            )

            fig.update_layout(
                height=max(400, count * 25)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            importance["band"] = (
                importance["feature"]
                .str.split("_").str[1]
            )

            band_importance = (
                importance.groupby("band")
                ["importance"]
                .sum()
                .reset_index()
            )

            fig = px.pie(
                band_importance,
                names="band",
                values="importance",
                hole=0.5,
                template="plotly_dark",
                title="Importance by frequency band"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.dataframe(
                importance,
                hide_index=True,
                use_container_width=True
            )

            st.caption(
                "Impurity-based feature importance "
                "describes the fitted Random Forest. "
                "Correlated features can influence "
                "these estimates. Importance does "
                "not demonstrate neural causality."
            )

