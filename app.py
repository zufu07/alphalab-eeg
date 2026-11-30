
from pathlib import Path

import streamlit as st
import mne
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from scipy import stats
from scipy.signal import welch
from custom_eeg import render_custom_eeg
from classification import render_classification


# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"

st.set_page_config(
    page_title="AlphaLab",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

mne.set_log_level("ERROR")

st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #e2e8f0;
}
[data-testid="stSidebar"] {
    background-color: #111827;
}
[data-testid="stMetric"] {
    background-color: #172033;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #283548;
}
.block-container {
    padding-top: 2rem;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# DATA LOADERS
# ==========================================

@st.cache_data
def load_csv(filename):
    path = RESULTS / filename

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()


@st.cache_data(max_entries=8)
def load_eeg(subject, condition, filtered):

    run = "R01" if condition == "Eyes Open" else "R02"

    path = BASE / subject / f"{subject}{run}.edf"

    raw = mne.io.read_raw_edf(
        path,
        preload=True,
        verbose=False
    )

    mne.datasets.eegbci.standardize(raw)

    if filtered:
        raw.filter(1, 40, verbose=False)

    return (
        raw.get_data() * 1e6,
        raw.times,
        raw.ch_names,
        raw.info["sfreq"]
    )


alpha = load_csv("alpha_power_results.csv")
qc = load_csv("quality_control.csv")
sensitivity = load_csv("sensitivity_summary.csv")
channels = load_csv("channel_alpha_power.csv")
clean = load_csv("clean_alpha_results.csv")

subjects = sorted([
    p.name
    for p in BASE.glob("S[0-9][0-9][0-9]")
    if p.is_dir()
    and (p / f"{p.name}R01.edf").exists()
    and (p / f"{p.name}R02.edf").exists()
])


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🧠 AlphaLab")

st.sidebar.caption(
    "OPEN-SOURCE EEG RESEARCH STUDIO"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Research modules",
    [
        "Overview",
        "Signal Explorer",
        "Spectral Analysis",
        "Brain Mapping",
        "Quality Control",
        "Sensitivity Analysis",
        "Statistics",
        "Custom EEG Laboratory",
        "Classification Studio",
        "Export"
    ]
)

st.sidebar.divider()

st.sidebar.caption("PhysioNet EEGMMIDB")
st.sidebar.caption("AlphaLab v0.8.1")
st.sidebar.caption("Research and education only")

st.sidebar.markdown(
    "[Dataset source]"
    "(https://physionet.org/content/eegmmidb/1.0.0/)"
)

if st.sidebar.button("Refresh cached data"):
    st.cache_data.clear()
    st.rerun()


# ==========================================
# OVERVIEW
# ==========================================

if page == "Overview":

    st.title("AlphaLab")

    st.caption(
        "Resting-state EEG analysis and "
        "reproducible neuroscience research"
    )

    if alpha.empty:
        st.warning(
            "Group results unavailable. "
            "Run group_analysis.py first, "
            "or visit Custom EEG Laboratory."
        )
        st.stop()

    differences = alpha["log_alpha_ratio"]

    ratio = np.exp(differences.mean())

    dz = (
        differences.mean() /
        differences.std(ddof=1)
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Participants", len(alpha))
    c2.metric("EEG channels", 64)
    c3.metric("Alpha reactivity", f"{ratio:.2f}×")
    c4.metric("Cohen's dz", f"{dz:.2f}")

    st.caption(
        "Metrics above are from the original "
        "group analysis without epoch-level "
        "artifact rejection."
    )

    st.subheader("Research objective")

    st.write(
        "Investigating resting-state alpha "
        "oscillations, eye-closure reactivity "
        "and the impact of preprocessing "
        "decisions on EEG research outcomes."
    )

    topo = RESULTS / "group_topography.png"

    if topo.exists():
        st.image(
            str(topo),
            use_container_width=True
        )

        st.caption(
            "Scalp maps use a separate "
            "channel-specific 500 µV screening "
            "procedure."
        )

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            alpha,
            x="eyes_closed_peak_hz",
            nbins=21,
            title="Alpha-band maximum frequency",
            template="plotly_dark",
            color_discrete_sequence=["#2dd4bf"]
        )

        fig.update_xaxes(
            title="Frequency (Hz)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        fig = px.histogram(
            alpha,
            x="log_alpha_ratio",
            nbins=20,
            title="Alpha reactivity distribution",
            template="plotly_dark"
        )

        fig.add_vline(
            x=0,
            line_dash="dash",
            line_color="red"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Research highlights")

    responders = (
        alpha["log_alpha_ratio"] > 0
    ).sum()

    st.write(
        f"**{responders} of {len(alpha)} participants** "
        "exhibited increased occipital alpha power "
        "during eyes-closed rest."
    )

    if not sensitivity.empty:

        st.subheader(
            "Preprocessing sensitivity"
        )

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=sensitivity["threshold"].astype(str),
            y=sensitivity["geometric_mean_ratio"],
            mode="lines+markers",
            name="Available sample"
        ))

        fig.add_trace(go.Scatter(
            x=sensitivity["threshold"].astype(str),
            y=sensitivity["common_sample_ratio"],
            mode="lines+markers",
            name="Common sample",
            line=dict(dash="dash")
        ))

        fig.update_layout(
            template="plotly_dark",
            xaxis_title="Rejection threshold (µV)",
            yaxis_title="EC / EO power ratio"
        )

        fig.update_xaxes(type="category")

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ==========================================
# SIGNAL EXPLORER
# ==========================================

elif page == "Signal Explorer":

    st.title("Signal Explorer")

    if not subjects:
        st.warning("No participant recordings found.")
        st.stop()

    subject = st.selectbox(
        "Participant",
        subjects
    )

    condition = st.radio(
        "Condition",
        ["Eyes Open", "Eyes Closed"],
        horizontal=True
    )

    filtered = st.toggle(
        "Apply 1–40 Hz bandpass filter",
        value=True
    )

    data, times, names, fs = load_eeg(
        subject,
        condition,
        filtered
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Channels", len(names))
    c2.metric("Sampling rate", f"{fs:g} Hz")
    c3.metric(
        "Duration",
        f"{data.shape[1] / fs:.1f} s"
    )

    selected = st.multiselect(
        "EEG electrodes",
        names,
        default=[
            c for c in ["O1", "Oz", "O2", "Pz", "Cz"]
            if c in names
        ]
    )

    if not selected:
        st.info("Select at least one electrode.")
        st.stop()

    duration = st.slider(
        "Viewing window (seconds)",
        2, 15, 5
    )

    max_start = max(
        0.0,
        float(times[-1] - duration)
    )

    start = st.slider(
        "Start time (seconds)",
        0.0,
        max_start,
        0.0,
        step=0.5
    ) if max_start > 0 else 0.0

    mask = (
        (times >= start) &
        (times < start + duration)
    )

    spacing = st.slider(
        "Channel spacing (µV)",
        50, 1000, 250
    )

    fig = go.Figure()

    ticks = []
    labels = []

    for i, name in enumerate(selected):

        idx = names.index(name)
        offset = i * spacing

        signal = data[idx, mask]
        signal = signal - signal.mean()

        fig.add_trace(go.Scatter(
            x=times[mask],
            y=signal + offset,
            mode="lines",
            name=name,
            line=dict(width=1)
        ))

        ticks.append(offset)
        labels.append(name)

    fig.update_layout(
        template="plotly_dark",
        height=600,
        xaxis_title="Time (seconds)",
        yaxis=dict(
            tickvals=ticks,
            ticktext=labels
        ),
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        f"{subject} | {condition} | "
        f"{fs:g} Hz | Voltage in µV. "
        "Channels are mean-centred and "
        "vertically offset for display."
    )


# ==========================================
# SPECTRAL ANALYSIS
# ==========================================

elif page == "Spectral Analysis":

    st.title("Spectral Analysis")

    if not subjects:
        st.warning("No participant recordings found.")
        st.stop()

    subject = st.selectbox(
        "Participant",
        subjects
    )

    _, _, names, _ = load_eeg(
        subject,
        "Eyes Open",
        True
    )

    selected = st.multiselect(
        "Electrodes",
        names,
        default=[
            c for c in ["O1", "Oz", "O2"]
            if c in names
        ]
    )

    if not selected:
        st.info("Select at least one electrode.")
        st.stop()

    bands = {
        "Delta": (1, 4),
        "Theta": (4, 8),
        "Alpha": (8, 13),
        "Beta": (13, 30),
        "Low gamma": (30, 40)
    }

    band = st.selectbox(
        "Frequency band",
        list(bands),
        index=2
    )

    low, high = bands[band]

    fig = go.Figure()

    band_results = []
    spectral_tables = []

    for condition, color in [
        ("Eyes Open", "#60a5fa"),
        ("Eyes Closed", "#2dd4bf")
    ]:

        data, _, names, fs = load_eeg(
            subject,
            condition,
            True
        )

        idx = [
            names.index(c)
            for c in selected
        ]

        freqs, power = welch(
            data[idx],
            fs=fs,
            nperseg=int(4 * fs),
            noverlap=int(2 * fs),
            axis=-1
        )

        psd = power.mean(axis=0)

        mask = (
            (freqs >= low) &
            (freqs <= high)
        )

        bandpower = np.trapezoid(
            psd[mask],
            freqs[mask]
        )

        band_results.append(bandpower)

        fig.add_trace(go.Scatter(
            x=freqs,
            y=psd,
            name=condition,
            line=dict(
                color=color,
                width=2
            )
        ))

        row = {"Condition": condition}

        for name, (a, b) in bands.items():

            m = (
                (freqs >= a) &
                (freqs <= b)
            )

            row[name] = np.trapezoid(
                psd[m],
                freqs[m]
            )

        spectral_tables.append(row)

    fig.add_vrect(
        x0=low,
        x1=high,
        fillcolor="green",
        opacity=0.12,
        line_width=0
    )

    fig.update_layout(
        template="plotly_dark",
        height=500,
        xaxis=dict(
            range=[1, 40],
            title="Frequency (Hz)"
        ),
        yaxis_title="PSD (µV²/Hz)"
    )

    if st.toggle("Logarithmic power scale"):
        fig.update_yaxes(type="log")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        f"Eyes-open {band}",
        f"{band_results[0]:.2f} µV²"
    )

    c2.metric(
        f"Eyes-closed {band}",
        f"{band_results[1]:.2f} µV²"
    )

    if band_results[0] > 0:

        c3.metric(
            "EC / EO ratio",
            f"{band_results[1] / band_results[0]:.2f}×"
        )

    st.subheader("Frequency-band power")

    table = pd.DataFrame(spectral_tables)

    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download spectral results",
        table.to_csv(index=False),
        file_name=f"{subject}_bandpower.csv",
        mime="text/csv"
    )

    st.caption(
        "Absolute band power is measured in µV². "
        "Spectral estimates use 1–40 Hz filtering "
        "without epoch-level artifact rejection. "
        "Power near filter boundaries may be attenuated."
    )


# ==========================================
# BRAIN MAPPING
# ==========================================

elif page == "Brain Mapping":

    st.title("Brain Mapping")

    subject = st.selectbox(
        "Select scalp map",
        ["Group average"] + subjects
    )

    if subject == "Group average":

        path = (
            RESULTS / "group_topography.png"
        )

    else:

        path = (
            RESULTS /
            "topographies" /
            f"{subject}_topography.png"
        )

    if path.exists():

        st.image(
            str(path),
            use_container_width=True
        )

        st.download_button(
            "Download scalp map",
            path.read_bytes(),
            file_name=path.name,
            mime="image/png"
        )

    else:

        st.warning("Scalp map unavailable.")

    if not channels.empty:

        if subject == "Group average":

            table = channels.groupby(
                "channel"
            )["alpha_reactivity_db"].agg(
                ["mean", "count"]
            ).reset_index()

            table = table.rename(columns={
                "mean": "alpha_reactivity_db",
                "count": "paired_participants"
            })

        else:

            table = channels[
                channels["participant"] == subject
            ].dropna(
                subset=["alpha_reactivity_db"]
            )

        table = table.sort_values(
            "alpha_reactivity_db",
            ascending=False
        )

        fig = px.bar(
            table.head(15),
            x="channel",
            y="alpha_reactivity_db",
            title="Strongest alpha reactivity",
            template="plotly_dark",
            color="alpha_reactivity_db",
            color_continuous_scale="Teal"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            table,
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Maps use a standard electrode montage "
        "and a 500 µV channel-specific screening "
        "threshold. Scalp measurements do not "
        "establish neural source localisation."
    )


# ==========================================
# QUALITY CONTROL
# ==========================================

elif page == "Quality Control":

    st.title("EEG Quality Control")

    if qc.empty:

        st.warning(
            "Run quality_control.py first."
        )

        st.stop()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Retained participants",
        len(clean)
    )

    c2.metric(
        "Rejected epochs",
        int(qc["rejected_epochs"].sum())
    )

    c3.metric(
        "Mean retention",
        f"{qc['retained_percent'].mean():.1f}%"
    )

    fig = px.bar(
        qc,
        x="participant",
        y="retained_percent",
        color="condition",
        barmode="group",
        template="plotly_dark",
        title="Epoch retention by participant"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    subject = st.selectbox(
        "Inspect participant",
        sorted(qc["participant"].unique())
    )

    st.dataframe(
        qc[qc["participant"] == subject],
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Condition-specific retention")

    retention = qc.groupby(
        "condition"
    )["retained_percent"].mean().reset_index()

    fig = px.bar(
        retention,
        x="condition",
        y="retained_percent",
        color="condition",
        template="plotly_dark"
    )

    fig.update_yaxes(
        range=[0, 105],
        title="Mean retained epochs (%)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.warning(
        "The original 250 µV screening threshold "
        "disproportionately rejected eyes-closed "
        "recordings. Amplitude rejection may "
        "remove genuine physiological activity."
    )

    path = RESULTS / "qc_comparison.png"

    if path.exists():
        st.image(
            str(path),
            use_container_width=True
        )


# ==========================================
# SENSITIVITY ANALYSIS
# ==========================================

elif page == "Sensitivity Analysis":

    st.title("Preprocessing Sensitivity")

    if sensitivity.empty:

        st.warning(
            "Run sensitivity_analysis.py first."
        )

        st.stop()

    st.write(
        "Explore how amplitude-based epoch "
        "rejection affects participant retention, "
        "alpha reactivity and statistical conclusions."
    )

    labels = sensitivity["threshold"].astype(str)

    threshold = st.select_slider(
        "Peak-to-peak amplitude threshold (µV)",
        options=labels.tolist()
    )

    row = sensitivity[
        labels == threshold
    ].iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Participants",
        int(row["participants"])
    )

    c2.metric(
        "Alpha ratio",
        f"{row['geometric_mean_ratio']:.2f}×"
    )

    c3.metric(
        "Cohen's dz",
        f"{row['cohens_dz']:.2f}"
    )

    c4.metric(
        "Eyes-closed retention",
        f"{row['ec_retention']:.1f}%"
    )

    st.write(
        f"95% CI for power ratio: "
        f"**{row['ci_lower']:.2f}–"
        f"{row['ci_upper']:.2f}**"
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=labels,
        y=sensitivity["geometric_mean_ratio"],
        name="Available sample",
        mode="lines+markers",
        error_y=dict(
            type="data",
            symmetric=False,
            array=(
                sensitivity["ci_upper"] -
                sensitivity["geometric_mean_ratio"]
            ),
            arrayminus=(
                sensitivity["geometric_mean_ratio"] -
                sensitivity["ci_lower"]
            )
        )
    ))

    fig.add_trace(go.Scatter(
        x=labels,
        y=sensitivity["common_sample_ratio"],
        name="Common sample",
        mode="lines+markers",
        line=dict(dash="dash")
    ))

    fig.add_hline(
        y=1,
        line_dash="dot"
    )

    fig.update_layout(
        template="plotly_dark",
        title="Alpha reactivity across thresholds",
        xaxis_title="Threshold (µV)",
        yaxis_title="Geometric mean EC / EO ratio"
    )

    fig.update_xaxes(type="category")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    left, right = st.columns(2)

    with left:

        fig = px.line(
            sensitivity,
            x="threshold",
            y=["eo_retention", "ec_retention"],
            markers=True,
            template="plotly_dark",
            title="Condition-specific epoch retention"
        )

        fig.update_xaxes(type="category")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        fig = px.line(
            sensitivity,
            x="threshold",
            y="participants",
            markers=True,
            template="plotly_dark",
            title="Participant retention"
        )

        fig.update_xaxes(type="category")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.dataframe(
        sensitivity,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Threshold selection displays precomputed "
        "results rather than rerunning preprocessing. "
        "The common sample holds participant "
        "membership constant across thresholds."
    )


# ==========================================
# STATISTICS
# ==========================================

elif page == "Statistics":

    st.title("Statistical Analysis")

    source = st.radio(
        "Analysis dataset",
        ["Original", "Artifact screened"],
        horizontal=True
    )

    df = (
        alpha
        if source == "Original"
        else clean
    )

    if len(df) < 2:

        st.warning("Insufficient data.")
        st.stop()

    d = df["log_alpha_ratio"]

    t, p = stats.ttest_1samp(d, 0)

    dz = (
        d.mean() /
        d.std(ddof=1)
    )

    ci = stats.t.interval(
        0.95,
        df=len(d) - 1,
        loc=d.mean(),
        scale=stats.sem(d)
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Participants",
        len(df)
    )

    c2.metric(
        "t-statistic",
        f"{t:.3f}"
    )

    c3.metric(
        "p-value",
        f"{p:.3e}"
    )

    c4.metric(
        "Cohen's dz",
        f"{dz:.3f}"
    )

    st.write(
        f"Geometric mean EC/EO ratio: "
        f"**{np.exp(d.mean()):.3f}**"
    )

    st.write(
        f"95% confidence interval: "
        f"**{np.exp(ci[0]):.3f}–"
        f"{np.exp(ci[1]):.3f}**"
    )

    st.write(
        f"Degrees of freedom: {len(df) - 1}"
    )

    long = df.melt(
        id_vars="participant",
        value_vars=[
            "eyes_open_alpha",
            "eyes_closed_alpha"
        ],
        var_name="condition",
        value_name="alpha_power"
    )

    fig = px.line(
        long,
        x="condition",
        y="alpha_power",
        line_group="participant",
        markers=True,
        log_y=True,
        template="plotly_dark"
    )

    fig.update_traces(
        opacity=0.3,
        line=dict(width=1)
    )

    fig.update_layout(
        height=550,
        yaxis_title="Alpha power (µV²)",
        showlegend=False
    )

    fig.update_xaxes(
        tickvals=[
            "eyes_open_alpha",
            "eyes_closed_alpha"
        ],
        ticktext=[
            "Eyes Open",
            "Eyes Closed"
        ]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Distribution of alpha reactivity")

    fig = px.histogram(
        df,
        x="log_alpha_ratio",
        nbins=20,
        template="plotly_dark"
    )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="red"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Participant-level data")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download statistical dataset",
        df.to_csv(index=False),
        file_name="alphalab_statistics.csv",
        mime="text/csv"
    )

    st.caption(
        "Paired inference is performed on "
        "log-transformed alpha power ratios. "
        "The original and screened datasets "
        "differ in preprocessing and sample composition."
    )


# ==========================================
# CUSTOM EEG LABORATORY
# ==========================================

elif page == "Custom EEG Laboratory":

    render_custom_eeg()


# ==========================================
# EXPORT
# ==========================================

elif page == "Classification Studio":

    render_classification()


elif page == "Export":

    st.title("Export Research Outputs")

    st.caption(
        "Download analysis results and research figures."
    )

    if not RESULTS.exists():

        st.warning("Results directory unavailable.")
        st.stop()

    files = [
        path
        for path in sorted(RESULTS.glob("*"))
        if path.is_file()
        and path.suffix in [".csv", ".png"]
    ]

    if not files:

        st.info("No exportable results found.")

    for path in files:

        col1, col2 = st.columns([3, 1])

        col1.write(path.name)

        col2.download_button(
            "Download",
            data=path.read_bytes(),
            file_name=path.name,
            mime=(
                "text/csv"
                if path.suffix == ".csv"
                else "image/png"
            ),
            key=f"export_{path.name}"
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "AlphaLab v0.8.1 | Open-source EEG research "
    "and education | Not a clinical diagnostic tool"
)

