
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

# Configurable quality-control parameters
CHANNELS = ["O1", "Oz", "O2"]
EPOCH_DURATION = 4
MAX_AMPLITUDE = 250e-6
MIN_AMPLITUDE = 1e-6
MAX_STEP = 100e-6
MIN_EPOCHS = 5

qc_results = []
clean_results = []
errors = []


def process_recording(file):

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

    # Peak-to-peak amplitude
    ptp = np.ptp(data, axis=-1)

    # Largest change between adjacent samples
    steps = np.max(
        np.abs(np.diff(data, axis=-1)),
        axis=-1
    )

    high_amplitude = np.any(
        ptp > MAX_AMPLITUDE, axis=1
    )

    flatline = np.any(
        ptp < MIN_AMPLITUDE, axis=1
    )

    abrupt_change = np.any(
        steps > MAX_STEP, axis=1
    )

    invalid = ~np.isfinite(data).all(
        axis=(1, 2)
    )

    rejected = (
        high_amplitude |
        flatline |
        abrupt_change |
        invalid
    )

    clean = data[~rejected]

    metrics = {
        "total_epochs": len(data),
        "clean_epochs": len(clean),
        "rejected_epochs": int(rejected.sum()),
        "high_amplitude_epochs":
            int(high_amplitude.sum()),
        "flatline_epochs":
            int(flatline.sum()),
        "abrupt_change_epochs":
            int(abrupt_change.sum()),
        "invalid_epochs":
            int(invalid.sum()),
        "retained_percent":
            100 * len(clean) / len(data)
    }

    if len(clean) < MIN_EPOCHS:
        return metrics, np.nan

    # Spectral analysis of retained epochs
    freqs, power = welch(
        clean,
        fs=fs,
        nperseg=int(EPOCH_DURATION * fs),
        axis=-1
    )

    # Average over epochs and channels
    mean_power = power.mean(axis=(0, 1)) * 1e12

    alpha = (freqs >= 8) & (freqs <= 13)

    alpha_power = np.trapezoid(
        mean_power[alpha],
        freqs[alpha]
    )

    return metrics, alpha_power


for number in range(1, 110):

    subject = f"S{number:03d}"
    powers = {}

    for condition, run in [
        ("Eyes Open", "R01"),
        ("Eyes Closed", "R02")
    ]:

        file = (
            BASE_DIR / subject /
            f"{subject}{run}.edf"
        )

        try:

            metrics, power = process_recording(
                file
            )

            qc_results.append({
                "participant": subject,
                "condition": condition,
                **metrics
            })

            powers[condition] = power

            print(
                f"{subject} | {condition} | "
                f"{metrics['retained_percent']:.1f}% retained"
            )

        except Exception as e:

            errors.append({
                "participant": subject,
                "condition": condition,
                "error": str(e)
            })

            print(f"{subject}: ERROR - {e}")

    eo = powers.get("Eyes Open", np.nan)
    ec = powers.get("Eyes Closed", np.nan)

    if (
        np.isfinite(eo) and
        np.isfinite(ec) and
        eo > 0 and ec > 0
    ):

        clean_results.append({
            "participant": subject,
            "eyes_open_alpha": eo,
            "eyes_closed_alpha": ec,
            "alpha_ratio": ec / eo,
            "log_alpha_ratio": np.log(ec / eo)
        })


# Save quality-control results
qc = pd.DataFrame(qc_results)
df = pd.DataFrame(clean_results)

qc.to_csv(
    RESULTS_DIR / "quality_control.csv",
    index=False
)

df.to_csv(
    RESULTS_DIR / "clean_alpha_results.csv",
    index=False
)

pd.DataFrame(
    errors,
    columns=["participant", "condition", "error"]
).to_csv(
    RESULTS_DIR / "qc_errors.csv",
    index=False
)

print("\n" + "=" * 45)
print("ALPHALAB | QUALITY CONTROL")
print("=" * 45)

print("Participants retained:", len(df))
print("Participants excluded:", 109 - len(df))

if not qc.empty:

    print(
        "Mean epoch retention:",
        round(qc["retained_percent"].mean(), 2),
        "%"
    )

    print(
        "Total rejected epochs:",
        qc["rejected_epochs"].sum()
    )


# Statistics after artifact screening
if len(df) >= 2:

    eo = np.log(df["eyes_open_alpha"])
    ec = np.log(df["eyes_closed_alpha"])

    difference = ec - eo

    t, p = stats.ttest_rel(ec, eo)

    dz = (
        difference.mean() /
        difference.std(ddof=1)
    )

    ci = stats.t.interval(
        0.95,
        df=len(df) - 1,
        loc=difference.mean(),
        scale=stats.sem(difference)
    )

    print("\nARTIFACT-SCREENED RESULTS")
    print("Paired t-statistic:", t)
    print("p-value:", p)
    print("Cohen's dz:", dz)
    print("Geometric mean ratio:",
          np.exp(difference.mean()))
    print("95% CI:", np.exp(ci))


# Quality-control figure
if not qc.empty:

    fig, ax = plt.subplots(figsize=(14, 6))

    pivot = qc.pivot(
        index="participant",
        columns="condition",
        values="retained_percent"
    )

    pivot.plot(
        kind="bar",
        ax=ax,
        width=0.85
    )

    ax.set_ylim(0, 105)
    ax.set_ylabel("Retained epochs (%)")
    ax.set_xlabel("Participant")
    ax.set_title("AlphaLab | EEG Quality Control")
    ax.tick_params(axis="x", labelsize=5)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "quality_control.png",
        dpi=300
    )

    plt.close()


# Compare preliminary and screened results
original_file = (
    RESULTS_DIR / "alpha_power_results.csv"
)

if original_file.exists() and not df.empty:

    original = pd.read_csv(original_file)

    comparison = original[
        ["participant", "log_alpha_ratio"]
    ].merge(
        df[["participant", "log_alpha_ratio"]],
        on="participant",
        suffixes=("_original", "_clean")
    )

    comparison.to_csv(
        RESULTS_DIR / "qc_comparison.csv",
        index=False
    )

    if not comparison.empty:

        x = comparison["log_alpha_ratio_original"]
        y = comparison["log_alpha_ratio_clean"]

        plt.figure(figsize=(7, 7))
        plt.scatter(x, y, alpha=0.7)

        low = min(x.min(), y.min())
        high = max(x.max(), y.max())

        plt.plot(
            [low, high],
            [low, high],
            "--",
            color="grey"
        )

        plt.xlabel("Original log alpha ratio")
        plt.ylabel("Screened log alpha ratio")
        plt.title("AlphaLab | Sensitivity Analysis")
        plt.tight_layout()

        plt.savefig(
            RESULTS_DIR / "qc_comparison.png",
            dpi=300
        )

        plt.close()

print("\nQuality-control analysis complete.")

