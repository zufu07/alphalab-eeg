
from pathlib import Path
import mne
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
subject = "S001"

results = {}

for condition, run in [
    ("Eyes Open", "R01"),
    ("Eyes Closed", "R02")
]:
    file = BASE_DIR / subject / f"{subject}{run}.edf"

    raw = mne.io.read_raw_edf(file, preload=True)

    # Standardise electrode names
    mne.datasets.eegbci.standardize(raw)

    # Bandpass filter
    raw.filter(1, 40)

    # Select occipital electrodes
    raw.pick(["O1", "Oz", "O2"])

    # Calculate power spectral density
    psd = raw.compute_psd(
        method="welch",
        fmin=1,
        fmax=40,
        n_fft=640,
        n_overlap=320
    )

    power, freqs = psd.get_data(return_freqs=True)

    # Convert V²/Hz to µV²/Hz
    mean_power = power.mean(axis=0) * 1e12

    # Calculate absolute alpha power
    alpha = (freqs >= 8) & (freqs <= 13)

    alpha_power = np.trapezoid(
        mean_power[alpha],
        freqs[alpha]
    )

    results[condition] = alpha_power

    plt.plot(freqs, mean_power, label=condition)

    print(f"{condition}: {alpha_power:.2f} µV²")

# Highlight the alpha frequency band
plt.axvspan(8, 13, color="green", alpha=0.12)

plt.xlabel("Frequency (Hz)")
plt.ylabel("Power spectral density (µV²/Hz)")
plt.title("AlphaLab | Occipital EEG - S001")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig("S001_spectral_analysis.png", dpi=300)
plt.show()

print("\nAlpha Power Results")
print(results)

