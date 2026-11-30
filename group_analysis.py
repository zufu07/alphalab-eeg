
from pathlib import Path
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

mne.set_log_level("ERROR")

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CHANNELS = ["O1", "Oz", "O2"]
results = []
errors = []

def analyse_recording(file):

    raw = mne.io.read_raw_edf(file, preload=True)
    mne.datasets.eegbci.standardize(raw)

    raw.pick(CHANNELS)
    raw.filter(1, 40)

    fs = raw.info["sfreq"]
    window = int(4 * fs)

    psd = raw.compute_psd(
        method="welch",
        fmin=1,
        fmax=40,
        n_fft=window,
        n_per_seg=window,
        n_overlap=window // 2
    )

    power, freqs = psd.get_data(return_freqs=True)
    mean_power = power.mean(axis=0) * 1e12

    alpha = (freqs >= 8) & (freqs <= 13)

    alpha_power = np.trapezoid(
        mean_power[alpha],
        freqs[alpha]
    )

    peak_frequency = freqs[alpha][
        np.argmax(mean_power[alpha])
    ]

    return alpha_power, peak_frequency


# Process all participants
for number in range(1, 110):

    subject = f"S{number:03d}"

    try:
        open_file = BASE_DIR / subject / f"{subject}R01.edf"
        closed_file = BASE_DIR / subject / f"{subject}R02.edf"

        open_power, open_peak = analyse_recording(open_file)
        closed_power, closed_peak = analyse_recording(closed_file)

        if open_power <= 0 or closed_power <= 0:
            raise ValueError("Invalid alpha power")

        results.append({
            "participant": subject,
            "eyes_open_alpha": open_power,
            "eyes_closed_alpha": closed_power,
            "alpha_change_percent":
                100 * (closed_power - open_power) / open_power,
            "log_alpha_ratio":
                np.log(closed_power / open_power),
            "eyes_closed_peak_hz": closed_peak
        })

        print(f"{subject}: Complete")

    except Exception as e:
        print(f"{subject}: Skipped - {e}")
        errors.append({
            "participant": subject,
            "error": str(e)
        })


# Export results
df = pd.DataFrame(results)

df.to_csv(
    RESULTS_DIR / "alpha_power_results.csv",
    index=False
)

pd.DataFrame(
    errors, columns=["participant", "error"]
).to_csv(
    RESULTS_DIR / "processing_errors.csv",
    index=False
)

if len(df) < 2:
    raise RuntimeError("Insufficient valid participants")


# Statistical analysis
eo = np.log(df["eyes_open_alpha"])
ec = np.log(df["eyes_closed_alpha"])

difference = ec - eo

t_stat, p_value = stats.ttest_rel(ec, eo)

cohens_dz = (
    difference.mean() / difference.std(ddof=1)
)

ci = stats.t.interval(
    0.95,
    df=len(df) - 1,
    loc=difference.mean(),
    scale=stats.sem(difference)
)

print("\n" + "=" * 45)
print("ALPHALAB | GROUP ANALYSIS")
print("=" * 45)

print("Valid participants:", len(df))
print("Skipped participants:", len(errors))
print("Mean eyes-open alpha:",
      round(df["eyes_open_alpha"].mean(), 2))
print("Mean eyes-closed alpha:",
      round(df["eyes_closed_alpha"].mean(), 2))
print("Geometric mean EC/EO ratio:",
      round(np.exp(difference.mean()), 3))
print("Paired t-statistic:", round(t_stat, 4))
print("p-value:", p_value)
print("Cohen's dz:", round(cohens_dz, 4))
print("95% CI for EC/EO ratio:",
      np.exp(ci))
print("Mean eyes-closed peak frequency:",
      round(df["eyes_closed_peak_hz"].mean(), 2))


# Figure 1: Paired participant comparison
fig, ax = plt.subplots(figsize=(8, 7))

for _, row in df.iterrows():
    ax.plot(
        [0, 1],
        [row["eyes_open_alpha"],
         row["eyes_closed_alpha"]],
        color="grey",
        alpha=0.2
    )

ax.scatter(
    np.zeros(len(df)),
    df["eyes_open_alpha"],
    color="royalblue",
    alpha=0.65
)

ax.scatter(
    np.ones(len(df)),
    df["eyes_closed_alpha"],
    color="darkorange",
    alpha=0.65
)

ax.set_xticks([0, 1])
ax.set_xticklabels(["Eyes Open", "Eyes Closed"])
ax.set_yscale("log")
ax.set_ylabel("Alpha power (µV²)")
ax.set_title(
    f"AlphaLab | Alpha Reactivity (N = {len(df)})"
)

plt.tight_layout()
plt.savefig(
    RESULTS_DIR / "paired_alpha_power.png",
    dpi=300
)
plt.close()


# Figure 2: Alpha reactivity distribution
plt.figure(figsize=(9, 5))

plt.hist(
    df["log_alpha_ratio"],
    bins=20,
    color="steelblue",
    edgecolor="white"
)

plt.axvline(0, color="red", linestyle="--")
plt.xlabel("Log alpha power ratio (EC / EO)")
plt.ylabel("Participants")
plt.title("Distribution of Alpha Reactivity")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "alpha_reactivity.png",
    dpi=300
)
plt.close()


# Figure 3: Alpha peak distribution
plt.figure(figsize=(9, 5))

plt.hist(
    df["eyes_closed_peak_hz"],
    bins=np.arange(7.875, 13.376, 0.25),
    color="teal",
    edgecolor="white"
)

plt.xlabel("Alpha peak frequency (Hz)")
plt.ylabel("Participants")
plt.title("Eyes-Closed Alpha Peak Frequency")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "alpha_peak_frequency.png",
    dpi=300
)
plt.close()

print("\nAnalysis complete.")
print("Results saved to:", RESULTS_DIR)

