
from pathlib import Path
import mne

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Select participant
subject = "S001"

# Locate EEG recordings
eyes_open = BASE_DIR / subject / f"{subject}R01.edf"
eyes_closed = BASE_DIR / subject / f"{subject}R02.edf"

# Load EEG recordings
raw_open = mne.io.read_raw_edf(
    eyes_open, preload=True
)

raw_closed = mne.io.read_raw_edf(
    eyes_closed, preload=True
)

# Display recording information
print("\nALPHALAB v0.1")
print("-----------------------------")
print("Participant:", subject)
print("EEG channels:", len(raw_open.ch_names))
print("Sampling rate:", raw_open.info["sfreq"], "Hz")
print("Duration:", raw_open.times[-1], "seconds")
print("Channel names:", raw_open.ch_names)

# Visualise raw EEG
raw_open.plot(
    duration=10,
    n_channels=20,
    title="AlphaLab - Eyes Open",
    block=True
)

raw_closed.plot(
    duration=10,
    n_channels=20,
    title="AlphaLab - Eyes Closed",
    block=True
)

