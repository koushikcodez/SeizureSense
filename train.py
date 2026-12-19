"""
SeizureSense - EEG seizure detection
Dataset: UCI "Epileptic Seizure Recognition" (derived from the Bonn EEG data)

Run:  python train.py                 (downloads the data on first run)
      python train.py --epochs 5      (quick smoke test)

Outputs (in ./outputs): results.json, model.pt, config.json, demo_samples.npz, *.png
"""
import argparse
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import welch
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FS = 173.61  # sampling rate (Hz) of the Bonn recordings
WINDOW = 178  # samples per window (~1 second)
URL = "https://archive.ics.uci.edu/static/public/388/epileptic+seizure+recognition.zip"
DATA_DIR = Path("data")
OUT_DIR = Path("outputs")
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 60)}
FEATURE_NAMES = list(BANDS) + [
    "spec_entropy", "std", "line_length", "kurtosis", "skewness", "zero_cross", "peak_to_peak",
]


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_data():
    """Returns X (n, 178), y (1 = seizure, 0 = non-seizure), groups (recording ids or None)."""
    DATA_DIR.mkdir(exist_ok=True)
    csvs = list(DATA_DIR.rglob("*.csv"))
    if not csvs:
        zpath = DATA_DIR / "eeg.zip"
        print("Downloading dataset ...")
        urllib.request.urlretrieve(URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(DATA_DIR)
        csvs = list(DATA_DIR.rglob("*.csv"))
    if not csvs:
        raise SystemExit("No CSV found. Download the dataset manually into ./data/")

    df = pd.read_csv(csvs[0])
    cols = [c for c in df.columns if c.startswith("X") and c[1:].isdigit()]
    X = df[cols].to_numpy(dtype=np.float32)
    y = (df["y"].to_numpy() == 1).astype(np.int64)  # class 1 = seizure, 2-5 = non-seizure

    # The first column holds ids like "X21.V1.791": chunk number + source recording.
    # Chunks of the same recording must stay in the same split, otherwise results leak.
    groups = None
    first = df.columns[0]
    if first not in cols and first != "y" and not pd.api.types.is_numeric_dtype(df[first]):
        parts = df[first].astype(str).str.split(".", n=1)
        if (parts.str.len() == 2).all():
            g = parts.str[1]
            if g.nunique() >= 50:
                groups = g.to_numpy()
    if groups is None:
        print("WARNING: no recording ids found -> random split, results may be optimistic.")
    else:
        print(f"Found {len(set(groups))} source recordings -> using recording-wise splits.")
    return X, y, groups


def make_splits(y, groups, seed):
    idx = np.arange(len(y))
    if groups is None:
        tv, te = train_test_split(idx, test_size=0.15, stratify=y, random_state=seed)
        tr, va = train_test_split(tv, test_size=0.176, stratify=y[tv], random_state=seed)
        return tr, va, te
    tv, te = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed).split(idx, y, groups))
    a, b = next(GroupShuffleSplit(1, test_size=0.176, random_state=seed).split(tv, y[tv], groups[tv]))
    return tv[a], tv[b], te


# ----------------------------------------------------------------------------
# Handcrafted features + baselines
# ----------------------------------------------------------------------------
def extract_features(X):
    rows = []
    for x in X:
        x = x - x.mean()
        f, p = welch(x, fs=FS, nperseg=128)
        total = p.sum() + 1e-12
        band = [p[(f >= lo) & (f < hi)].sum() / total for lo, hi in BANDS.values()]
        pn = p / total
        rows.append(
            band
            + [
                -(pn * np.log(pn + 1e-12)).sum(),
                x.std(),
                np.abs(np.diff(x)).mean(),
                kurtosis(x),
                skew(x),
                ((x[:-1] * x[1:]) < 0).mean(),
                np.ptp(x),
            ]
        )
    return np.nan_to_num(np.array(rows, dtype=np.float32))


# ----------------------------------------------------------------------------
# CNN
# ----------------------------------------------------------------------------
class SeizureCNN(nn.Module):
    """Small 1D-CNN (~25k parameters) - light enough for a phone or wearable."""

    def __init__(self, channels=(16, 32, 64), dropout=0.3):
        super().__init__()
        layers, c = [], 1
        for o in channels:
            layers += [nn.Conv1d(c, o, 7, padding=3), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2)]
            c = o
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c, 1))

    def forward(self, x):  # x: (batch, 1, 178)
        return self.head(self.features(x)).squeeze(-1)


def to_tensor(X, mean, std):
    return torch.tensor((X - mean) / std, dtype=torch.float32).unsqueeze(1)


@torch.no_grad()
def cnn_proba(model, X, mean, std, device="cpu", bs=512):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = to_tensor(X[i : i + bs], mean, std).to(device)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out)


def train_cnn(Xtr, ytr, Xva, yva, mean, std, epochs, seed, device):
    torch.manual_seed(seed)
    model = SeizureCNN().to(device)
    pos_w = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)  # handles class imbalance
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    xtr = to_tensor(Xtr, mean, std).to(device)
    ytr_t = torch.tensor(ytr, dtype=torch.float32, device=device)

    hist = {"train_loss": [], "val_auc": []}
    best_auc, best_state, bad = -1, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr), device=device)
        total = 0.0
        for i in range(0, len(perm), 64):
            b = perm[i : i + 64]
            xb = xtr[b]
            # augmentation: random gain + small gaussian noise
            xb = xb * (0.9 + 0.2 * torch.rand(len(b), 1, 1, device=device)) + 0.05 * torch.randn_like(xb)
            loss = loss_fn(model(xb), ytr_t[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        sched.step()
        auc = roc_auc_score(yva, cnn_proba(model, Xva, mean, std, device))
        hist["train_loss"].append(total / len(xtr))
        hist["val_auc"].append(float(auc))
        print(f"epoch {ep + 1:02d}/{epochs}  loss {hist['train_loss'][-1]:.4f}  val AUC {auc:.4f}")
        if auc > best_auc:
            best_auc, bad = auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                print("early stopping")
                break
    model.load_state_dict(best_state)
    return model.cpu().eval(), hist


# ----------------------------------------------------------------------------
# Evaluation helpers
# ----------------------------------------------------------------------------
def best_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 91)
    return float(grid[np.argmax([f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid])])


def compute_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "sensitivity": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / max(tn + fp, 1)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "auc": float(roc_auc_score(y, p)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def add_noise(X, snr_db, rng):
    sig = ((X - X.mean(1, keepdims=True)) ** 2).mean(1)
    sigma = np.sqrt(sig / 10 ** (snr_db / 10))
    return (X + rng.normal(size=X.shape) * sigma[:, None]).astype(np.float32)


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def plot_examples(X, y):
    t = np.arange(WINDOW) / FS
    fig, ax = plt.subplots(2, 3, figsize=(12, 5), sharey=True)
    rng = np.random.default_rng(0)
    for r, (lab, name) in enumerate([(1, "Seizure"), (0, "Non-seizure")]):
        for c, i in enumerate(rng.choice(np.where(y == lab)[0], 3, replace=False)):
            ax[r, c].plot(t, X[i], lw=0.8, color="crimson" if lab else "steelblue")
            ax[r, c].set_title(name)
            ax[r, c].set_xlabel("Time (s)")
    ax[0, 0].set_ylabel("Amplitude (uV)")
    ax[1, 0].set_ylabel("Amplitude (uV)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "examples.png", dpi=130)
    plt.close(fig)


def plot_history(hist):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(hist["train_loss"])
    ax[0].set(title="Training loss", xlabel="Epoch")
    ax[1].plot(hist["val_auc"])
    ax[1].set(title="Validation AUC", xlabel="Epoch")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "training_curves.png", dpi=130)
    plt.close(fig)


def plot_roc(yte, probas):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(yte, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(yte, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.7)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "roc.png", dpi=130)
    plt.close(fig)


def plot_confusion(m):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center", fontsize=14)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Non-seizure", "Seizure"],
           yticklabels=["Non-seizure", "Seizure"], xlabel="Predicted", ylabel="True",
           title="CNN confusion matrix")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_cnn.png", dpi=130)
    plt.close(fig)


def plot_robustness(rob):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    labels = list(rob["CNN"].keys())
    for name, d in rob.items():
        ax.plot(labels, [d[k] for k in labels], marker="o", label=name)
    ax.set(xlabel="SNR (dB)", ylabel="F1 score", title="Robustness to added noise", ylim=(0, 1.02))
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "robustness.png", dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    X, y, groups = load_data()
    print(f"Samples: {len(X)}  seizure: {y.sum()} ({y.mean():.1%})  device: {device}")
    plot_examples(X, y)

    tr, va, te = make_splits(y, groups, args.seed)
    print(f"train {len(tr)}  val {len(va)}  test {len(te)}")
    mean, std = float(X[tr].mean()), float(X[tr].std())

    # ---- feature baselines
    print("Extracting features ...")
    F = extract_features(X)
    baselines = {
        "RandomForest": RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=args.seed),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(probability=True, class_weight="balanced", random_state=args.seed)),
    }
    probas, thresholds, results = {}, {}, {}
    for name, clf in baselines.items():
        clf.fit(F[tr], y[tr])
        thresholds[name] = best_threshold(y[va], clf.predict_proba(F[va])[:, 1])
        probas[name] = clf.predict_proba(F[te])[:, 1]
        results[name] = compute_metrics(y[te], probas[name], thresholds[name])
        print(f"{name}: F1 {results[name]['f1']:.4f}  AUC {results[name]['auc']:.4f}")
    rf = baselines["RandomForest"]
    imp = sorted(zip(FEATURE_NAMES, rf.feature_importances_), key=lambda t: -t[1])
    print("Top RF features:", ", ".join(f"{n} ({v:.2f})" for n, v in imp[:5]))

    # ---- CNN
    model, hist = train_cnn(X[tr], y[tr], X[va], y[va], mean, std, args.epochs, args.seed, device)
    thresholds["CNN"] = best_threshold(y[va], cnn_proba(model, X[va], mean, std))
    probas["CNN"] = cnn_proba(model, X[te], mean, std)
    results["CNN"] = compute_metrics(y[te], probas["CNN"], thresholds["CNN"])
    print(f"CNN: F1 {results['CNN']['f1']:.4f}  AUC {results['CNN']['auc']:.4f}")
    plot_history(hist)
    plot_roc(y[te], probas)
    plot_confusion(results["CNN"])

    # ---- robustness to noise (CNN vs RandomForest)
    rng = np.random.default_rng(args.seed)
    rob = {"CNN": {}, "RandomForest": {}}
    for snr in [None, 20, 10, 5, 0]:
        Xn = X[te] if snr is None else add_noise(X[te], snr, rng)
        key = "clean" if snr is None else str(snr)
        rob["CNN"][key] = float(f1_score(y[te], (cnn_proba(model, Xn, mean, std) >= thresholds["CNN"]).astype(int)))
        p_rf = rf.predict_proba(extract_features(Xn))[:, 1]
        rob["RandomForest"][key] = float(f1_score(y[te], (p_rf >= thresholds["RandomForest"]).astype(int)))
    plot_robustness(rob)
    print("Noise robustness (F1):", json.dumps(rob))

    # ---- leakage demonstration (why recording-wise splits matter)
    leakage = None
    if groups is not None:
        a, b = train_test_split(np.arange(len(y)), test_size=0.15, stratify=y, random_state=args.seed)
        rf2 = RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=args.seed).fit(F[a], y[a])
        leakage = {
            "random_window_split_f1": float(f1_score(y[b], rf2.predict(F[b]))),
            "recording_wise_split_f1": results["RandomForest"]["f1"],
        }
        print("Leakage check (RandomForest F1):", leakage)

    # ---- model size and speed
    n_params = sum(p.numel() for p in model.parameters())
    x1 = torch.zeros(1, 1, WINDOW)
    with torch.no_grad():
        for _ in range(20):
            model(x1)
        t0 = time.perf_counter()
        for _ in range(200):
            model(x1)
        ms = (time.perf_counter() - t0) / 200 * 1000
    print(f"CNN parameters: {n_params:,}   CPU latency: {ms:.2f} ms / 1-s window")

    # ---- save everything for the demo app
    torch.save(model.state_dict(), OUT_DIR / "model.pt")
    json.dump({"mean": mean, "std": std, "threshold": thresholds["CNN"], "fs": FS}, open(OUT_DIR / "config.json", "w"))
    np.savez(OUT_DIR / "demo_samples.npz", X=X[te], y=y[te])
    json.dump(
        {"metrics": results, "thresholds": thresholds, "robustness_f1": rob, "leakage": leakage,
         "cnn_params": n_params, "cnn_cpu_ms": ms, "split_sizes": [len(tr), len(va), len(te)]},
        open(OUT_DIR / "results.json", "w"), indent=2,
    )

    print("\n{:<14}{:>9}{:>9}{:>9}{:>9}{:>9}{:>9}".format("Model", "Acc", "Prec", "Sens", "Spec", "F1", "AUC"))
    for n, m in results.items():
        print("{:<14}{:>9.3f}{:>9.3f}{:>9.3f}{:>9.3f}{:>9.3f}{:>9.3f}".format(
            n, m["accuracy"], m["precision"], m["sensitivity"], m["specificity"], m["f1"], m["auc"]))
    print(f"\nSaved to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
