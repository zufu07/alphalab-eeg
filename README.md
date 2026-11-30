[![Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://alphalab-eeg.streamlit.app/)

# AlphaLab

### Open-Source EEG Research & Machine Learning Platform

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![MNE](https://img.shields.io/badge/MNE-EEG_Processing-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-F7931E)
![Version](https://img.shields.io/badge/Version-0.9.5-blue)
![Status](https://img.shields.io/badge/Status-Research_Prototype-orange)

---

## Overview

AlphaLab is an open-source computational neuroscience
platform designed for EEG signal processing, resting-state
brain activity analysis, statistical inference and
machine learning.

It provides an interactive research environment in which
students, researchers and neurotechnology developers can
explore electrophysiological recordings, investigate
neural oscillations and examine how preprocessing
decisions influence scientific outcomes.

The platform combines conventional neuroscience methods
with computational tools to improve the accessibility,
transparency and reproducibility of EEG research.

AlphaLab currently uses the PhysioNet EEG Motor
Movement/Imagery Dataset and supports the exploratory
analysis of user-uploaded EDF recordings.

## Research Motivation

EEG research involves numerous methodological decisions,
including filtering, electrode selection, spectral
estimation and artifact rejection.

These decisions can substantially influence experimental
findings, statistical effect sizes and the composition
of the analysed sample.

AlphaLab was developed around three research questions:

1. How does eye closure influence resting-state
   occipital alpha activity?

2. How do amplitude-based artifact rejection thresholds
   influence participant retention and estimated
   alpha reactivity?

3. Can machine learning distinguish eyes-open from
   eyes-closed EEG in previously unseen participants?

Rather than treating EEG preprocessing as a fixed
pipeline, AlphaLab provides tools for investigating
the consequences of methodological choices.

## Core Features

| Module | Functionality |
|--------|---------------|
| Research Overview | Dataset statistics and research findings |
| Signal Explorer | Interactive multichannel EEG visualisation |
| Spectral Analysis | Power spectral density and frequency-band analysis |
| Brain Mapping | Individual and group-level scalp topographies |
| Quality Control | Automated amplitude-based epoch screening |
| Sensitivity Analysis | Comparison of preprocessing thresholds |
| Statistics | Paired hypothesis testing and effect sizes |
| Custom EEG Laboratory | Analysis of user-uploaded EDF recordings |
| Classification Studio | Experimental machine-learning predictions |
| Export | Download numerical results and research figures |

## Dataset

AlphaLab uses the EEG Motor Movement/Imagery Dataset
(EEGMMIDB), publicly available through PhysioNet.

| Dataset characteristic | Description |
|------------------------|-------------|
| Participants | 109 |
| EEG channels | 64 |
| Sampling frequency | 160 Hz |
| Experimental runs | 14 per participant |
| Acquisition system | BCI2000 |
| Recording format | EDF |
| Dataset version | 1.0.0 |

The current research pipeline primarily analyses:

- R01: Eyes-open resting-state EEG
- R02: Eyes-closed resting-state EEG

The remaining experimental runs contain actual and
imagined motor tasks and are not included in the current
resting-state classification pipeline.

Dataset:
https://physionet.org/content/eegmmidb/1.0.0/

DOI:
https://doi.org/10.13026/C28G6P

The original EEG recordings were collected by the
dataset authors. AlphaLab independently implements
secondary analysis of these recordings.

## Analysis Pipeline

```mermaid
flowchart TD
    A[EDF recordings] --> B[Channel standardisation]
    B --> C[Bandpass filtering]
    C --> D[Epoch segmentation]
    D --> E[Power spectral density]
    E --> F[Frequency-band features]
    D --> G[Quality screening]
    G --> H[Preprocessing sensitivity]
    F --> I[Statistical analysis]
    F --> J[Scalp topography]
    F --> K[Machine learning]
    H --> L[Interactive dashboard]
    I --> L
    J --> L
    K --> L
```

The platform contains several related analysis pipelines.
Artifact screening procedures differ between modules
and are documented in the relevant analysis scripts.

## EEG Signal Processing

The resting-state analysis incorporates:

- EEG channel-name standardisation
- 1–40 Hz bandpass filtering
- Four-second spectral analysis windows
- Welch power spectral density estimation
- Absolute and relative frequency-band power
- Occipital region-of-interest analysis
- Channel-specific scalp mapping
- Configurable amplitude-based epoch screenin
g
## Cloud Dataset

AlphaLab includes all 218 resting-state EEG
recordings from 109 participants in EEGMMIDB.

- 109 eyes-open recordings (R01)
- 109 eyes-closed recordings (R02)
- 64 EEG channels
- 160 Hz sampling frequency

The recordings are redistributed under the
Open Data Commons Attribution License v1.0.

Source: Schalk, G. (2009). EEG Motor Movement/Imagery
Dataset (version 1.0.0). PhysioNet.

https://doi.org/10.13026/C28G6P

License:
https://opendatacommons.org/licenses/by/1-0/

Motor execution and imagery recordings are available
from the original PhysioNet repository.

The MIT software license does not apply to
the EEG dataset.

### Frequency Bands

| Frequency band | Range |
|----------------|-------|
| Delta | 1–4 Hz |
| Theta | 4–8 Hz |
| Alpha | 8–13 Hz |
| Beta | 13–30 Hz |
| Low gamma | 30–40 Hz |

Frequency-band definitions are operational choices
used by the current implementation.

Power estimates near filter boundaries may be
attenuated by the filtering procedure.

## Research Results

### 1. Resting-State Alpha Reactivity

AlphaLab investigates the Berger effect, a classical
electrophysiological phenomenon characterised by
increased posterior alpha activity during eyes-closed
rest and reduced alpha activity during eyes-open rest.

The initial analysis compares absolute alpha power
across three occipital electrodes:

- O1
- Oz
- O2

Across 109 participants, the preliminary analysis
demonstrated substantially greater occipital alpha
power during eyes-closed rest.

| Metric | Preliminary result |
|--------|-------------------|
| Participants | 109 |
| Geometric mean EC/EO power ratio | 4.40 |
| Paired effect size (Cohen's dz) | 1.59 |
| Mean eyes-closed alpha-band maximum | 10.12 Hz |

These estimates are exploratory and originate from
the initial analysis without formal epoch-level
artifact rejection.

The paired statistical analysis uses log-transformed
alpha power.

![Paired alpha power](results/paired_alpha_power.png)

![Alpha reactivity distribution](results/alpha_reactivity.png)

![Alpha frequency distribution](results/alpha_peak_frequency.png)

The maximum spectral power within the alpha band
should not automatically be interpreted as a
validated individual alpha oscillatory peak.

### 2. Spatial Distribution of Alpha Activity

AlphaLab generates individual and group-level scalp
topographies using a standard 10–05 electrode montage.

The spatial analysis incorporates all 64 EEG channels
and a provisional 500 microvolt channel-specific
amplitude-screening threshold.

Group-level maps demonstrate a predominantly posterior
increase in alpha activity during eyes-closed rest.

![Group EEG topography](results/group_topography.png)

Scalp topographies represent interpolated electrode
measurements and do not establish the anatomical
locations of underlying neural generators.

Participant contributions may vary between electrodes
following channel-specific quality screening.

### 3. Preprocessing Sensitivity

One of AlphaLab's primary research objectives is to
investigate how amplitude-based rejection thresholds
influence EEG research outcomes.

Six preprocessing configurations were evaluated while
holding the spectral estimation procedure constant.

| Threshold (uV) | Participants | EC/EO ratio | Cohen's dz |
|----------------|-------------:|------------:|-----------:|
| 150 | 24 | 2.5320 | 1.2742 |
| 250 | 66 | 2.9215 | 1.3270 |
| 350 | 90 | 3.8293 | 1.5472 |
| 500 | 108 | 4.2988 | 1.6125 |
| 750 | 109 | 4.4675 | 1.6002 |
| No amplitude rejection | 109 | 4.4667 | 1.5997 |

![Preprocessing sensitivity](results/sensitivity_analysis.png)

The results indicate that aggressive amplitude-based
screening disproportionately excludes eyes-closed
EEG segments and substantially reduces participant
retention.

A common-sample analysis involving 24 participants
showed comparatively stable effect estimates as
rejection thresholds became more permissive.

These findings suggest that preprocessing decisions
can influence both sample composition and estimated
neurophysiological effects.

However, the analysis does not establish that rejected
EEG segments were necessarily physiological, nor does
it identify a universally optimal rejection threshold.

The no-amplitude-rejection configuration retains
basic flatline and numerical validity checks.

### 4. Machine Learning

AlphaLab implements three classical machine-learning
models for binary classification of resting-state EEG:

- Logistic Regression
- Support Vector Machine
- Random Forest

The classification task distinguishes:

- Class 0: Eyes Open
- Class 1: Eyes Closed

#### Feature Engineering

EEG recordings are divided into four-second epochs.

Features are extracted from 12 electrodes distributed
across frontal, central, parietal and occipital regions.

For each electrode, the pipeline calculates:

- Log-transformed absolute frequency-band power
- Relative frequency-band power

The resulting feature space contains:

12 electrodes x 5 frequency bands x 2 power measures

Total: 120 features per EEG epoch.

#### Validation Strategy

Models are evaluated using five-fold grouped
cross-validation.

All epochs belonging to an individual participant
remain within the same training or testing partition
in each fold.

This prevents participant overlap between training
and testing sets.

Feature standardisation is fitted within the training
pipeline for Logistic Regression and SVM.

#### Model Performance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|---------:|----------:|-------:|---:|--------:|
| Logistic Regression | 78.26% | 0.7895 | 0.7706 | 0.7799 | 0.8725 |
| SVM | 78.20% | 0.8025 | 0.7480 | 0.7743 | 0.8718 |
| Random Forest | 78.29% | 0.7982 | 0.7572 | 0.7772 | 0.8652 |

![Model comparison](results/ml_model_comparison.png)

![Confusion matrices](results/ml_confusion_matrices.png)

![ROC curves](results/ml_roc_curves.png)

All three models achieved similar classification
accuracy under participant-independent internal
cross-validation.

Logistic Regression is provisionally selected as the
default deployment model because of its computational
efficiency, interpretability and comparatively strong
ROC-AUC and F1-score.

The observed performance differences do not establish
that one model is statistically superior.

#### Feature Importance

The fitted Random Forest identified occipital relative
alpha power as a leading predictive feature.

| Feature | Impurity-based importance |
|---------|---------------------------:|
| O1 relative alpha | 0.055671 |
| O2 relative alpha | 0.048650 |
| Oz relative alpha | 0.046730 |
| O1 log absolute alpha | 0.040282 |
| F4 relative alpha | 0.034057 |

Nine of the ten highest-ranked features belonged
to the alpha frequency band.

![Feature importance](results/ml_feature_importance.png)

This is consistent with the established relationship
between posterior alpha activity and eye closure.

Feature importance does not establish causality,
and correlated predictors may influence importance
estimates.

#### Baseline Benchmarking

AlphaLab includes a feature ablation script designed
to compare:

- Occipital relative alpha: 3 features
- Occipital alpha: 6 features
- Alpha across selected electrodes: 24 features
- Non-alpha spectral features: 96 features
- Full spectral model: 120 features
- Dummy classification baseline

The benchmarking pipeline uses grouped cross-validation
and approximate participant-level bootstrap confidence
intervals.

## Custom EEG Laboratory

AlphaLab supports exploratory analysis of uploaded
European Data Format (EDF) recordings.

Available functionality includes:

- Interactive channel selection
- Adjustable viewing windows
- Configurable bandpass filtering
- Frequency spectra
- Absolute frequency-band power
- Amplitude-based quality screening
- Downloadable CSV results

The current prototype limits uploads to 50 MB.

Users must ensure that selected channels contain
EEG voltage measurements rather than unrelated
physiological signals.

Uploaded recordings should be appropriately
de-identified.

## EEG Classification Studio

The Classification Studio integrates trained
machine-learning models into the interactive
research environment.

It provides:

- Model selection
- EDF file uploads
- Automatic spectral feature extraction
- Epoch-level condition predictions
- Prediction scores across time
- Majority-condition summaries
- Downloadable classification results
- Cross-validation performance visualisation
- Feature importance visualisation

### Recording Requirements

The current classification models require:

- EDF recording format
- Sampling frequency of 160 Hz
- At least four seconds of data
- Compatible acquisition and referencing conditions

Required electrodes:

O1, Oz, O2, P3, Pz, P4, C3, Cz, C4, F3, Fz, F4

The classifier is an experimental research tool.
Its performance on recordings from other acquisition
systems has not been established.

Prediction scores should not be interpreted as
clinically validated confidence estimates.

## Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| MNE-Python | EEG processing and electrode montages |
| NumPy | Numerical computation |
| SciPy | Signal processing and statistics |
| Pandas | Data management |
| Scikit-learn | Machine learning and cross-validation |
| Matplotlib | Scientific visualisation |
| Plotly | Interactive visualisation |
| Streamlit | Web application interface |
| Joblib | Local model serialisation |
| Git | Version control |

## Repository Structure

```text
alphalab-eeg/
├── .streamlit/
│   └── config.toml
├── results/
├── models/
├── screenshots/
├── app.py
├── custom_eeg.py
├── classification.py
├── main.py
├── spectral.py
├── group_analysis.py
├── quality_control.py
├── sensitivity_analysis.py
├── brain_mapping.py
├── machine_learning.py
├── validation.py
├── requirements.txt
├── references.bib
├── README.md
├── LICENSE
└── .gitignore
```

The raw EEG dataset and local Python environment
are excluded from version control.

Generated results and trained model files can be
recreated using the provided analysis scripts.

## Installation

### 1. Clone the Repository

Clone this repository using GitHub's Code menu,
then enter the repository directory.

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Verify Dependencies

```bash
python -m pip check
```

AlphaLab was initially developed and tested on an
Apple Silicon Mac with 8 GB of memory.

Compatibility with other operating systems and
Python environments has not been comprehensively
tested.

## Dataset Setup

Download the EEG Motor Movement/Imagery Dataset
from PhysioNet:

https://physionet.org/content/eegmmidb/1.0.0/

Place the participant folders in the project root:

```text
alphalab-eeg/
├── S001/
│   ├── S001R01.edf
│   ├── S001R02.edf
│   └── ...
├── S002/
├── ...
└── S109/
```

The current analysis pipeline requires only the
R01 and R02 EDF recordings from each participant.

Raw EEG recordings are not distributed as part
of AlphaLab.

Users should obtain the dataset directly from
PhysioNet and comply with its applicable terms.

## Reproducing the Research

Execute the following scripts in order.

### Group-Level EEG Analysis

```bash
python group_analysis.py
```

### EEG Quality Control

```bash
python quality_control.py
```

### Preprocessing Sensitivity Analysis

```bash
python sensitivity_analysis.py
```

### Scalp Topography

```bash
python brain_mapping.py
```

### Machine-Learning Training

```bash
python machine_learning.py
```

### Baseline Benchmarking

```bash
python validation.py
```

Numerical results and figures are generated inside
the `results/` directory.

Trained machine-learning models are generated inside
the `models/` directory.

Only load trusted, locally generated model files.
Joblib deserialisation can execute arbitrary code.

## Launching AlphaLab

After installing the required dependencies, launch
the interactive application:

```bash
python -m streamlit run app.py
```

Open the following address in a web browser:

http://localhost:8501

The application runs locally and provides access
to the available research modules.

The dataset-specific modules require the relevant
recordings or generated analysis outputs.

## Scientific Limitations

AlphaLab is an exploratory research prototype.

The following limitations should be considered
when interpreting its outputs:

- Amplitude-based screening cannot identify all
  ocular, muscular or environmental artifacts.

- Aggressive amplitude rejection may remove
  genuine physiological activity.

- Different preprocessing methods may introduce
  participant selection bias.

- Scalp topographies do not provide anatomical
  neural source localisation.

- Alpha-band maxima are not necessarily validated
  individual alpha oscillatory peaks.

- The initial machine-learning pipeline does not
  implement formal amplitude-based artifact rejection.

- Fixed recording order may introduce confounding.

- Machine-learning models have not been independently
  validated on an external EEG dataset.

- Participant-independent cross-validation does not
  guarantee generalisation across acquisition systems.

- Model selection and feature benchmarking reuse the
  same underlying dataset.

- Impurity-based feature importance does not
  establish neurophysiological causality.

- Prediction scores have not undergone independent
  probability calibration.

- Approximate bootstrap confidence intervals do not
  capture all model-training uncertainty.

- The current software has not undergone comprehensive
  independent verification or clinical validation.

## Development Roadmap

- [x] EEG recording ingestion
- [x] Multichannel signal visualisation
- [x] Spectral analysis
- [x] Group-level statistical analysis
- [x] Amplitude-based quality screening
- [x] Preprocessing sensitivity analysis
- [x] Individual and group scalp mapping
- [x] Interactive research dashboard
- [x] Custom EDF analysis module
- [x] Machine-learning classification engine
- [x] Machine-learning interface implementation
- [x] Feature ablation script implementation
- [ ] Comprehensive automated software tests
- [ ] Validated individual alpha peak detection
- [ ] External dataset validation
- [ ] Automated dataset acquisition
- [ ] EEG-BIDS compatibility
- [ ] Support for additional EEG formats
- [ ] Public web deployment
- [ ] Stable version 1.0 release

## Intended Use

AlphaLab is intended for:

- Computational neuroscience research
- Neuroscience education
- EEG signal-processing demonstrations
- Reproducible secondary data analysis
- Experimental brain-computer interface research
- Neurotechnology prototyping
- Machine-learning education

AlphaLab is not a medical device.

It is not intended for clinical diagnosis, treatment
decisions, neurological assessment or medical
monitoring.

## Dataset Attribution and References

AlphaLab uses the EEG Motor Movement/Imagery Dataset
provided by PhysioNet.

Both the dataset and the original acquisition-system
publication are acknowledged below.

### Dataset Citation

Schalk, G. (2009). EEG Motor Movement/Imagery
Dataset (version 1.0.0). *PhysioNet*.
RRID:SCR_007345.

https://doi.org/10.13026/C28G6P

### BibTeX

```bibtex
@article{PhysioNet-eegmmidb-1.0.0,
  author = {Schalk, Gerwin},
  title = {{EEG Motor Movement/Imagery Dataset}},
  journal = {{PhysioNet}},
  year = {2009},
  month = sep,
  note = {Version 1.0.0},
  doi = {10.13026/C28G6P},
  url = {https://doi.org/10.13026/C28G6P}
}
```

### Original Publication

Schalk, G., McFarland, D. J., Hinterberger, T.,
Birbaumer, N., & Wolpaw, J. R. (2004).
BCI2000: A general-purpose brain-computer interface
(BCI) system. *IEEE Transactions on Biomedical
Engineering, 51*(6), 1034–1043.

https://pubmed.ncbi.nlm.nih.gov/15188875/

Users conducting research with EEGMMIDB should
also cite these original sources.

## Author

**Zufar**

MSc Clinical and Cognitive Neuroscience

Middlesex University, London, United Kingdom

Research interests:

- Computational neuroscience
- EEG and electrophysiology
- Brain-computer interfaces
- Artificial intelligence
- Neurotechnology
- Human-AI interaction
- Reproducible neuroscience research

AlphaLab is an independent personal research and
software development project.

## Contributing

Contributions, methodological suggestions and
constructive scientific criticism are welcome.

Potential areas for contribution include:

- EEG preprocessing and artifact detection
- Signal-processing optimisation
- Statistical validation
- Machine-learning benchmarking
- External dataset integration
- User-interface improvements
- Software testing and documentation

Please use GitHub Issues to report software bugs,
methodological concerns or feature suggestions.

## Acknowledgements

- Gerwin Schalk and the original research team
- PhysioNet and the EEGMMIDB contributors
- BCI2000
- MNE-Python developers
- Scikit-learn contributors
- The open-source scientific Python community

AlphaLab is not affiliated with or endorsed by
PhysioNet, BCI2000 or Middlesex University.

## License

The intended license for AlphaLab's original
software is the MIT License, subject to inclusion
of the final LICENSE file.

Third-party datasets, dependencies and other
externally sourced materials remain subject to
their respective licenses and usage terms.

The software license does not grant additional
rights to redistribute the original EEG dataset.

---

**AlphaLab — Making EEG research more accessible,
transparent and reproducible.**

