
from pathlib import Path
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch

mne.set_log_level("ERROR")

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

MAP_DIR = RESULTS_DIR / "topographies"
MAP_DIR.mkdir(exist_ok=True)

EPOCH_DURATION = 4
MIN_EPOCHS = 5
THRESHOLD = 500

montage = mne.channels.make_standard_montage(
    "standard_1005"
)

results = []
errors = []
all_open = []
all_closed = []
all_ratios = []

reference_info = None
reference_channels = None


def process_recording(file):

    raw = mne.io.read_raw_edf(
        file, preload=True
    )

    mne.datasets.eegbci.standardize(raw)

    raw.set_montage(montage)
    raw.filter(1, 40)

    fs = raw.info["sfreq"]

    epochs = mne.make_fixed_length_epochs(
        raw,
        duration=EPOCH_DURATION,
        preload=True,
        reject_by_annotation=False
    )

    data = epochs.get_data()

    # Channel-specific quality screening
    ptp = np.ptp(data, axis=-1) * 1e6

    valid = (
        (ptp >= 1) &
        (ptp <= THRESHOLD) &
        np.isfinite(data).all(axis=-1)
    )

    freqs, psd = welch(
        data,
        fs=fs,
        nperseg=int(EPOCH_DURATION * fs),
        axis=-1
    )

    alpha = (freqs >= 8) & (freqs <= 13)

    power = np.trapezoid(
        psd[:, :, alpha],
        freqs[alpha],
        axis=-1
    ) * 1e12

    channel_power = []

    for ch in range(len(raw.ch_names)):

        mask = (
            valid[:, ch] &
            np.isfinite(power[:, ch]) &
            (power[:, ch] > 0)
        )

        if mask.sum() >= MIN_EPOCHS:
            channel_power.append(
                power[mask, ch].mean()
            )
        else:
            channel_power.append(np.nan)

    return (
        np.array(channel_power),
        raw.info.copy()
    )


def plot_maps(eo, ec, ratio, info, title, path):

    fig, axes = plt.subplots(
        1, 3, figsize=(13, 5)
    )

    # Shared power scale in decibels
    eo_db = 10 * np.log10(eo)
    ec_db = 10 * np.log10(ec)

    valid = (
        np.isfinite(eo_db) &
        np.isfinite(ec_db) &
        np.isfinite(ratio)
    )

    picks = np.where(valid)[0]

    if len(picks) < 16:
        raise ValueError(
            "Insufficient valid scalp channels"
        )

    plot_info = mne.pick_info(
        info, picks
    )

    low = min(
        eo_db[valid].min(),
        ec_db[valid].min()
    )

    high = max(
        eo_db[valid].max(),
        ec_db[valid].max()
    )

    for ax, values, name in [
        (axes[0], eo_db, "Eyes Open"),
        (axes[1], ec_db, "Eyes Closed")
    ]:

        image, _ = mne.viz.plot_topomap(
            values[valid],
            plot_info,
            axes=ax,
            cmap="viridis",
            vlim=(low, high),
            contours=6,
            sensors=True,
            show=False
        )

        ax.set_title(name)

    fig.colorbar(
        image,
        ax=axes[:2],
        shrink=0.65,
        label="Alpha power (dB re 1 µV²)"
    )

    limit = max(
        np.abs(ratio[valid]).max(),
        0.01
    )

    image, _ = mne.viz.plot_topomap(
        ratio[valid],
        plot_info,
        axes=axes[2],
        cmap="RdBu_r",
        vlim=(-limit, limit),
        contours=6,
        sensors=True,
        show=False
    )

    axes[2].set_title("Alpha Reactivity")

    fig.colorbar(
        image,
        ax=axes[2],
        shrink=0.65,
        label="EC / EO (dB)"
    )

    fig.suptitle(title, fontsize=17)

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


for number in range(1, 110):

    subject = f"S{number:03d}"

    try:

        eo, info = process_recording(
            BASE_DIR / subject /
            f"{subject}R01.edf"
        )

        ec, closed_info = process_recording(
            BASE_DIR / subject /
            f"{subject}R02.edf"
        )

        if info["ch_names"] != closed_info["ch_names"]:
            raise ValueError("Channel mismatch")

        if reference_channels is None:

            reference_channels = info["ch_names"]
            reference_info = info

        if info["ch_names"] != reference_channels:
            raise ValueError("Channel order mismatch")

        valid = (
            np.isfinite(eo) &
            np.isfinite(ec) &
            (eo > 0) &
            (ec > 0)
        )

        eo = np.where(valid, eo, np.nan)
        ec = np.where(valid, ec, np.nan)

        ratio = 10 * np.log10(ec / eo)

        if valid.sum() < 16:
            raise ValueError(
                "Insufficient paired channels"
            )

        plot_maps(
            eo, ec, ratio, info,
            f"AlphaLab | {subject}",
            MAP_DIR / f"{subject}_topography.png"
        )

        all_open.append(eo)
        all_closed.append(ec)
        all_ratios.append(ratio)

        for i, channel in enumerate(
            info["ch_names"]
        ):

            results.append({
                "participant": subject,
                "channel": channel,
                "eyes_open_alpha": eo[i],
                "eyes_closed_alpha": ec[i],
                "alpha_reactivity_db": ratio[i]
            })

        print(f"{subject}: Mapped")

    except Exception as e:

        errors.append({
            "participant": subject,
            "error": str(e)
        })

        print(f"{subject}: ERROR - {e}")


if not all_open:
    raise RuntimeError("No valid participants")


# Group-level geometric mean power
eo_array = np.array(all_open)
ec_array = np.array(all_closed)
ratio_array = np.array(all_ratios)

group_eo = np.exp(
    np.nanmean(np.log(eo_array), axis=0)
)

group_ec = np.exp(
    np.nanmean(np.log(ec_array), axis=0)
)

group_ratio = np.nanmean(
    ratio_array, axis=0
)

channel_n = np.isfinite(
    ratio_array
).sum(axis=0)


# Export data
pd.DataFrame(results).to_csv(
    RESULTS_DIR / "channel_alpha_power.csv",
    index=False
)

pd.DataFrame({
    "channel": reference_channels,
    "eyes_open_alpha": group_eo,
    "eyes_closed_alpha": group_ec,
    "alpha_reactivity_db": group_ratio,
    "paired_participants": channel_n
}).to_csv(
    RESULTS_DIR / "group_topography.csv",
    index=False
)

pd.DataFrame(
    errors,
    columns=["participant", "error"]
).to_csv(
    RESULTS_DIR / "mapping_errors.csv",
    index=False
)


# Group scalp maps
plot_maps(
    group_eo,
    group_ec,
    group_ratio,
    reference_info,
    f"AlphaLab | Group Topography (N = {len(all_open)})",
    RESULTS_DIR / "group_topography.png"
)

print("\nALPHALAB | BRAIN MAPPING")
print("=" * 45)

print("Participants mapped:", len(all_open))
print("Participants skipped:", len(errors))
print("EEG channels:", len(reference_channels))

print("\nStrongest alpha reactivity:")

ranking = pd.DataFrame({
    "channel": reference_channels,
    "reactivity_db": group_ratio,
    "n": channel_n
})

print(
    ranking.sort_values(
        "reactivity_db",
        ascending=False
    ).head(10).to_string(index=False)
)

print("\nBrain mapping complete.")

