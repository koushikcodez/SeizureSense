# SeizureSense: EEG seizure detection

Lightweight 1D-CNN vs classical baselines (Random Forest, SVM) on the UCI
Epileptic Seizure Recognition dataset (derived from the Bonn EEG data).
Includes a Streamlit demo, a noise-robustness test and a data-leakage check.

## Run (about 10 to 15 minutes on CPU)

```bash
pip install -r requirements.txt
python train.py              # downloads data, trains, evaluates, saves ./outputs
streamlit run app.py         # demo
```

If the automatic download fails, download the dataset from the UCI repository
("Epileptic Seizure Recognition") or Kaggle, and put the CSV in `./data/`.
Quick test: `python train.py --epochs 5`.

On Google Colab: upload the folder, then `!pip install streamlit` and `!python train.py`
(the demo app needs a local machine, or use the screenshots from `outputs/`).

## What it does

1. Loads 11,500 one-second EEG windows (178 samples each). Class 1 = seizure, classes 2 to 5 = non-seizure.
2. Splits by **source recording** (train 70 / val 15 / test 15), so windows from one recording never appear in both train and test.
3. Baselines: band power, spectral entropy, line length, kurtosis, skewness, zero crossings, peak-to-peak, then Random Forest and RBF-SVM.
4. CNN: 3 conv blocks (16, 32, 64 channels), global pooling, about 25k parameters, weighted BCE loss, gain and noise augmentation, early stopping.
5. Threshold chosen on the validation set (maximum F1), then applied to the test set.
6. Extras: noise robustness at 20, 10, 5 and 0 dB SNR, leakage check (random vs recording-wise split), CPU latency per window.

## Report outline

1. Introduction and motivation (epilepsy, need for automated detection)
2. Dataset and preprocessing
3. Methods (features, baselines, CNN)
4. Experimental setup (splits, metrics, threshold selection)
5. Results (table, ROC, confusion matrix, robustness, latency)
6. Discussion (leakage finding, errors, CNN vs features)
7. Limitations and future work

## Limitations (state these in the report)

- Single-channel, clean, 1-second segments from 500 recordings. Real EEG is multi-channel, noisy and continuous, so scores here will not transfer directly.
- Non-seizure classes include healthy-subject recordings, which is easier than separating seizures from other abnormal activity.
- The false-alarms-per-hour metric needs continuous long recordings (e.g. CHB-MIT), which this dataset does not provide.
- Research demo only, not a medical device.

## Future work

CHB-MIT or TUSZ with patient-wise splits, multi-channel models (EEGNet), false alarms per hour,
quantisation for wearables, and live streaming from an EEG headset.
