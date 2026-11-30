
from pathlib import Path
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.signal import welch

mne.set_log_level("ERROR")

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CHANNELS = ["O1", "Oz", "O2"]

THRESHOLDS = [
    150, 250, 350, 500, 750, np.inf
]

EPOCH_DURATION = 4
MIN_EPOCHS = 5

results = []
qc_records = []
errors = []


def prepare_recording(file):

    raw = mne.io.read_raw_edf(
        file, preload=True
    )

    mne.datasets.eegbci.standardize(raw)

    raw.pick(CHANNELS)
    raw.filter(1, 40)

    fs = raw.info["sfreq"]

    epochs = mne.make_fixed_length_epochs(
        raw,
        duration=EPOCH_DURATION,
        preload=True,
        reject_by_annotation=False
    )

    data = epochs.get_data()

    # Peak-to-peak amplitude in microvolts
    ptp = np.ptp(data, axis=-1) * 1e6

    maximum_ptp = ptp.max(axis=1)
    minimum_ptp = ptp.min(axis=1)

    finite = np.isfinite(data).all(
        axis=(1, 2)
    )

    # Constant checks across thresholds
    basic_valid = (
        finite & (minimum_ptp >= 1)
    )

    freqs, psd = welch(
        data,
        fs=fs,
        nperseg=int(EPOCH_DURATION * fs),
        axis=-1
    )

    alpha = (freqs >= 8) & (freqs <= 13)

    # Alpha power for each epoch
    epoch_power = np.trapezoid(
        psd[:, :, alpha],
        freqs[alpha],
        axis=-1
    ).mean(axis=1) * 1e12

    basic_valid &= (
        np.isfinite(epoch_power) &
        (epoch_power > 0)
    )

    return maximum_ptp, basic_valid, epoch_power


for number in range(1, 110):

    subject = f"S{number:03d}"

    try:

        recordings = {}

        for condition, run in [
            ("EO", "R01"),
            ("EC", "R02")
        ]:

            file = (
                BASE_DIR / subject /
                f"{subject}{run}.edf"
            )

            recordings[condition] = (
                prepare_recording(file)
            )

        for threshold in THRESHOLDS:

            powers = {}

            label = (
                "No amplitude rejection"
                if np.isinf(threshold)
                else str(threshold)
            )

            for condition in ["EO", "EC"]:

                ptp, valid, power = (
                    recordings[condition]
                )

                mask = valid & (ptp <= threshold)

                retained = int(mask.sum())

                qc_records.append({
                    "participant": subject,
                    "condition": condition,
                    "threshold": label,
                    "total_epochs": len(mask),
                    "retained_epochs": retained,
                    "retained_percent":
                        100 * retained / len(mask)
                })

                powers[condition] = (
                    power[mask].mean()
                    if retained >= MIN_EPOCHS
                    else np.nan
                )

            eo = powers["EO"]
            ec = powers["EC"]

            if (
                np.isfinite(eo) and
                np.isfinite(ec) and
                eo > 0 and ec > 0
            ):

                results.append({
                    "participant": subject,
                    "threshold": label,
                    "eyes_open_alpha": eo,
                    "eyes_closed_alpha": ec,
                    "alpha_ratio": ec / eo,
                    "log_alpha_ratio":
                        np.log(ec / eo)
                })

        print(f"{subject}: Complete")

    except Exception as e:

        errors.append({
            "participant": subject,
            "error": str(e)
        })

        print(f"{subject}: ERROR - {e}")


df = pd.DataFrame(results)
qc = pd.DataFrame(qc_records)

df.to_csv(
    RESULTS_DIR / "sensitivity_results.csv",
    index=False
)

qc.to_csv(
    RESULTS_DIR / "sensitivity_qc.csv",
    index=False
)

pd.DataFrame(
    errors, columns=["participant", "error"]
).to_csv(
    RESULTS_DIR / "sensitivity_errors.csv",
    index=False
)

if df.empty:
    raise RuntimeError("No valid results")


# Participants retained at every threshold
common_subjects = set.intersection(
    *[
        set(df.loc[
            df["threshold"] == (
                "No amplitude rejection"
                if np.isinf(t) else str(t)
            ),
            "participant"
        ])
        for t in THRESHOLDS
    ]
)

summary = []


for threshold in THRESHOLDS:

    label = (
        "No amplitude rejection"
        if np.isinf(threshold)
        else str(threshold)
    )

    subset = df[df["threshold"] == label]

    differences = subset["log_alpha_ratio"]

    common = subset[
        subset["participant"].isin(common_subjects)
    ]

    qc_subset = qc[qc["threshold"] == label]

    n = len(subset)

    if n < 2:
        continue

    t, p = stats.ttest_1samp(
        differences, 0
    )

    dz = (
        differences.mean() /
        differences.std(ddof=1)
    )

    ci = stats.t.interval(
        0.95,
        df=n - 1,
        loc=differences.mean(),
        scale=stats.sem(differences)
    )

    summary.append({
        "threshold": label,
        "participants": n,
        "geometric_mean_ratio":
            np.exp(differences.mean()),
        "ci_lower": np.exp(ci[0]),
        "ci_upper": np.exp(ci[1]),
        "cohens_dz": dz,
        "t_statistic": t,
        "p_value": p,
        "common_sample_ratio":
            np.exp(common["log_alpha_ratio"].mean()),
        "eo_retention":
            qc_subset.loc[
                qc_subset["condition"] == "EO",
                "retained_percent"
            ].mean(),
        "ec_retention":
            qc_subset.loc[
                qc_subset["condition"] == "EC",
                "retained_percent"
            ].mean()
    })


summary = pd.DataFrame(summary)

if summary.empty:
    raise RuntimeError("Insufficient paired data")

summary.to_csv(
    RESULTS_DIR / "sensitivity_summary.csv",
    index=False
)


print("\nALPHALAB | SENSITIVITY ANALYSIS")
print("=" * 60)

print("Common sample:", len(common_subjects))

print(
    summary.round(4).to_string(index=False)
)


# Visualisation
x = np.arange(len(summary))

labels = [
    "None" if t == "No amplitude rejection"
    else t
    for t in summary["threshold"]
]

fig, axes = plt.subplots(
    2, 2, figsize=(14, 10)
)

# Participant retention
axes[0, 0].plot(
    x,
    summary["participants"],
    marker="o",
    color="royalblue"
)

axes[0, 0].set_ylim(0, 115)
axes[0, 0].set_ylabel("Participants")
axes[0, 0].set_title("Sample Retention")


# Alpha power ratio
ratio = summary["geometric_mean_ratio"]

axes[0, 1].errorbar(
    x,
    ratio,
    yerr=[
        ratio - summary["ci_lower"],
        summary["ci_upper"] - ratio
    ],
    marker="o",
    capsize=4,
    label="Available sample"
)

axes[0, 1].plot(
    x,
    summary["common_sample_ratio"],
    marker="s",
    linestyle="--",
    label="Common sample"
)

axes[0, 1].axhline(
    1, color="grey", linestyle=":"
)

axes[0, 1].set_ylabel("EC / EO power ratio")
axes[0, 1].set_title("Alpha Reactivity")
axes[0, 1].legend()


# Effect size
axes[1, 0].plot(
    x,
    summary["cohens_dz"],
    marker="o",
    color="teal"
)

axes[1, 0].set_ylabel("Cohen's dz")
axes[1, 0].set_title("Paired Effect Size")


# Condition-specific retention
axes[1, 1].plot(
    x,
    summary["eo_retention"],
    marker="o",
    label="Eyes open"
)

axes[1, 1].plot(
    x,
    summary["ec_retention"],
    marker="o",
    label="Eyes closed"
)

axes[1, 1].set_ylim(0, 105)
axes[1, 1].set_ylabel("Retained epochs (%)")
axes[1, 1].set_title("Differential Rejection")
axes[1, 1].legend()


for ax in axes.flat:

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Amplitude threshold (µV)")
    ax.grid(alpha=0.2)


fig.suptitle(
    "AlphaLab | Preprocessing Sensitivity",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "sensitivity_analysis.png",
    dpi=300
)

plt.show()

print("\nSensitivity analysis complete.")

