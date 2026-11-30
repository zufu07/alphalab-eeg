
import tempfile
from pathlib import Path

import streamlit as st
import mne
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from scipy.signal import welch


@st.cache_data(max_entries=3, show_spinner=False)
def read_edf(file_bytes):

    with tempfile.TemporaryDirectory() as folder:

        path = Path(folder) / "recording.edf"
        path.write_bytes(file_bytes)

        raw = mne.io.read_raw_edf(
            path, preload=True, verbose=False
        )

        return (
            raw.get_data(),
            raw.ch_names,
            raw.get_channel_types(),
            raw.info["sfreq"]
        )


@st.cache_data(max_entries=4, show_spinner=False)
def preprocess(data, names, fs, low, high):

    info = mne.create_info(
        names, fs, ch_types="eeg"
    )

    raw = mne.io.RawArray(
        data, info, verbose=False
    )

    raw.filter(low, high, verbose=False)

    return raw.get_data()


def render_custom_eeg():

    st.title("Custom EEG Laboratory")

    st.caption(
        "Upload and analyse your own EEG recordings"
    )

    uploaded = st.file_uploader(
        "Upload an EDF recording",
        type=["edf"]
    )

    if uploaded is None:

        st.info(
            "Upload an EDF file to begin. "
            "Try one of the PhysioNet recordings."
        )

        return

    if uploaded.size > 50 * 1024 * 1024:

        st.error(
            "This prototype supports files up to 50 MB."
        )

        return

    try:

        with st.spinner("Reading EEG recording..."):

            data, names, types, fs = read_edf(
                uploaded.getvalue()
            )

    except Exception as e:

        st.error(f"Could not read recording: {e}")
        return

    duration = data.shape[1] / fs

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Channels", len(names))
    c2.metric("Sampling rate", f"{fs:g} Hz")
    c3.metric("Duration", f"{duration:.1f} s")
    c4.metric("Samples/channel", data.shape[1])

    st.subheader("Preprocessing")

    selected = st.multiselect(
        "Select EEG channels",
        names,
        default=[
            name for name, kind in zip(names, types)
            if kind == "eeg"
        ][:5]
    )

    if not selected:
        st.info("Select at least one EEG channel.")
        return

    indices = [names.index(c) for c in selected]

    data = data[indices]

    filtered = st.toggle(
        "Enable bandpass filtering",
        value=True
    )

    if filtered:

        low = st.number_input(
            "High-pass frequency (Hz)",
            min_value=0.1,
            value=1.0,
            step=0.1
        )

        high = st.number_input(
            "Low-pass frequency (Hz)",
            min_value=0.2,
            value=float(min(40, fs * 0.45)),
            step=1.0
        )

        if not 0 < low < high < fs / 2:

            st.error("Invalid filter frequencies.")
            return

        try:

            data = preprocess(
                data, selected, fs, low, high
            )

        except Exception as e:

            st.error(f"Filtering failed: {e}")
            return

    # Convert volts to microvolts
    data = data * 1e6

    signal_tab, spectrum_tab, power_tab, qc_tab = st.tabs([
        "EEG Signals",
        "Frequency Spectrum",
        "Band Power",
        "Quality Control"
    ])

    # SIGNAL EXPLORER

    with signal_tab:

        window = st.number_input(
            "Window duration (seconds)",
            min_value=0.1,
            max_value=float(duration),
            value=float(min(5, duration))
        )

        maximum_start = max(0.0, duration - window)

        start = st.slider(
            "Start time (seconds)",
            0.0,
            float(maximum_start),
            0.0
        ) if maximum_start > 0 else 0.0

        spacing = st.slider(
            "Channel spacing (µV)",
            50, 2000, 250
        )

        a = int(start * fs)
        b = min(
            int((start + window) * fs),
            data.shape[1]
        )

        times = np.arange(a, b) / fs

        fig = go.Figure()

        for i, channel in enumerate(selected):

            signal = data[i, a:b]
            signal = signal - signal.mean()

            fig.add_trace(go.Scatter(
                x=times,
                y=signal + i * spacing,
                mode="lines",
                name=channel
            ))

        fig.update_layout(
            template="plotly_dark",
            height=550,
            xaxis_title="Time (seconds)",
            yaxis=dict(
                tickvals=[
                    i * spacing
                    for i in range(len(selected))
                ],
                ticktext=selected
            )
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    # SPECTRAL ANALYSIS

    segment = min(
        int(4 * fs),
        data.shape[1]
    )

    if segment < 4:

        st.error("Recording is too short.")
        return

    freqs, psd = welch(
        data,
        fs=fs,
        nperseg=segment,
        noverlap=segment // 2,
        axis=-1
    )

    with spectrum_tab:

        fig = go.Figure()

        for i, channel in enumerate(selected):

            fig.add_trace(go.Scatter(
                x=freqs,
                y=psd[i],
                name=channel
            ))

        fig.add_vrect(
            x0=8,
            x1=13,
            fillcolor="green",
            opacity=0.12,
            line_width=0
        )

        fig.update_layout(
            template="plotly_dark",
            height=500,
            xaxis_title="Frequency (Hz)",
            yaxis_title="PSD (µV²/Hz)",
            xaxis=dict(range=[0, min(45, fs / 2)])
        )

        if st.toggle("Logarithmic PSD"):

            fig.update_yaxes(type="log")

        st.plotly_chart(
            fig, use_container_width=True
        )

    # FREQUENCY-BAND POWER

    bands = {
        "Delta": (1, 4),
        "Theta": (4, 8),
        "Alpha": (8, 13),
        "Beta": (13, 30),
        "Low gamma": (30, 40)
    }

    rows = []

    for i, channel in enumerate(selected):

        row = {"channel": channel}

        for band, (lower, upper) in bands.items():

            mask = (
                (freqs >= lower) &
                (freqs <= upper)
            )

            if (
                mask.sum() >= 2
                and upper <= fs / 2
                and (
                    not filtered
                    or (low <= lower and high >= upper)
                )
            ):

                row[band] = np.trapezoid(
                    psd[i, mask],
                    freqs[mask]
                )

            else:

                row[band] = np.nan

        rows.append(row)

    power_df = pd.DataFrame(rows)

    with power_tab:

        st.subheader("Absolute band power (µV²)")

        st.dataframe(
            power_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Unavailable bands are marked NaN. "
            "Power estimates depend on the "
            "selected filter and recording quality."
        )

        st.download_button(
            "Download band power CSV",
            power_df.to_csv(index=False),
            file_name="custom_eeg_bandpower.csv",
            mime="text/csv"
        )

    # QUALITY CONTROL

    with qc_tab:

        threshold = st.slider(
            "Peak-to-peak threshold (µV)",
            100, 1000, 500, 50
        )

        epoch_samples = int(4 * fs)

        n_epochs = data.shape[1] // epoch_samples

        if n_epochs < 1:

            st.warning(
                "At least four seconds are required."
            )

        else:

            epochs = data[
                :, :n_epochs * epoch_samples
            ].reshape(
                len(selected),
                n_epochs,
                epoch_samples
            )

            ptp = np.ptp(epochs, axis=-1)

            valid = (
                (ptp <= threshold) &
                (ptp >= 1) &
                np.isfinite(epochs).all(axis=-1)
            )

            retention = valid.mean(axis=1) * 100

            qc = pd.DataFrame({
                "channel": selected,
                "retained_epochs": valid.sum(axis=1),
                "total_epochs": n_epochs,
                "retention_percent": retention
            })

            st.dataframe(
                qc,
                use_container_width=True,
                hide_index=True
            )

            fig = go.Figure(go.Bar(
                x=selected,
                y=retention
            ))

            fig.update_layout(
                template="plotly_dark",
                yaxis_title="Epoch retention (%)",
                yaxis=dict(range=[0, 105])
            )

            st.plotly_chart(
                fig, use_container_width=True
            )

            st.download_button(
                "Download quality-control CSV",
                qc.to_csv(index=False),
                file_name="custom_eeg_qc.csv",
                mime="text/csv"
            )

        st.warning(
            "Amplitude screening is exploratory. "
            "It does not guarantee artifact-free EEG. "
            "QC flags do not alter the spectra above."
        )

