"""SeizureSense demo.  Run:  streamlit run app.py   (after python train.py)"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from train import FS, WINDOW, SeizureCNN

OUT = Path("outputs")
st.set_page_config(page_title="SeizureSense", page_icon="🧠", layout="wide")


@st.cache_resource
def load_assets():
    cfg = json.load(open(OUT / "config.json"))
    model = SeizureCNN()
    model.load_state_dict(torch.load(OUT / "model.pt", map_location="cpu"))
    model.eval()
    d = np.load(OUT / "demo_samples.npz")
    return model, cfg, d["X"], d["y"]


if not (OUT / "model.pt").exists():
    st.error("Run `python train.py` first to create the model in ./outputs")
    st.stop()

model, cfg, X_demo, y_demo = load_assets()


def predict(X):
    x = torch.tensor((np.atleast_2d(X) - cfg["mean"]) / cfg["std"], dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        return torch.sigmoid(model(x)).numpy()


st.title("🧠 SeizureSense")
st.caption("EEG seizure detection with a lightweight 1D-CNN. Research demo, not a medical device.")
thr = st.sidebar.slider("Alert threshold", 0.05, 0.95, float(cfg["threshold"]), 0.01)
st.sidebar.write("Lower = more sensitive (more false alarms). Higher = fewer false alarms (may miss seizures).")

tab1, tab2, tab3, tab4 = st.tabs(["Single window", "Live session replay", "Upload EEG", "Model results"])

# ------------------------------------------------------------------ tab 1
with tab1:
    kind = st.radio("Pick from test set", ["Any", "Seizure only", "Non-seizure only"], horizontal=True)
    pool = np.arange(len(y_demo))
    if kind == "Seizure only":
        pool = np.where(y_demo == 1)[0]
    elif kind == "Non-seizure only":
        pool = np.where(y_demo == 0)[0]
    n = st.slider("Sample", 0, len(pool) - 1, 0)
    i = pool[n]
    p = float(predict(X_demo[i])[0])
    c1, c2 = st.columns([3, 1])
    with c1:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(np.arange(WINDOW) / FS, X_demo[i], lw=0.9, color="crimson" if p >= thr else "steelblue")
        ax.set(xlabel="Time (s)", ylabel="Amplitude (uV)")
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        st.metric("Seizure probability", f"{p:.1%}")
        if p >= thr:
            st.error("⚠️ SEIZURE ALERT")
        else:
            st.success("Normal activity")
        st.write("Ground truth:", "**Seizure**" if y_demo[i] else "**Non-seizure**")

# ------------------------------------------------------------------ tab 2
with tab2:
    st.write("Builds a 30-second pseudo-recording from test windows (a seizure burst inside normal EEG) and scans it window by window.")
    if "seed" not in st.session_state:
        st.session_state.seed = 0
    if st.button("Generate new session"):
        st.session_state.seed += 1
    rng = np.random.default_rng(st.session_state.seed)
    n_win, burst = 30, 6
    start = int(rng.integers(5, n_win - burst - 3))
    sz, nz = np.where(y_demo == 1)[0], np.where(y_demo == 0)[0]
    idx = list(rng.choice(nz, n_win, replace=False))
    idx[start : start + burst] = list(rng.choice(sz, burst, replace=False))
    labels = np.array([0] * n_win)
    labels[start : start + burst] = 1
    sig = np.concatenate([X_demo[i] for i in idx])
    probs = predict(np.stack([X_demo[i] for i in idx]))
    flags = probs >= thr

    fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax[0].plot(np.arange(len(sig)) / FS, sig, lw=0.5, color="gray")
    for w in range(n_win):
        if flags[w]:
            ax[0].axvspan(w * WINDOW / FS, (w + 1) * WINDOW / FS, color="red", alpha=0.25)
    ax[0].axvspan(start * WINDOW / FS, (start + burst) * WINDOW / FS, fill=False, ec="black", ls="--", label="true seizure")
    ax[0].set_ylabel("EEG (uV)")
    ax[0].legend(loc="upper right")
    ax[1].bar(np.arange(n_win) * WINDOW / FS + WINDOW / FS / 2, probs, width=WINDOW / FS * 0.9,
              color=np.where(flags, "red", "steelblue"))
    ax[1].axhline(thr, color="k", ls=":")
    ax[1].set(xlabel="Time (s)", ylabel="P(seizure)")
    st.pyplot(fig)
    plt.close(fig)

    hits = np.where(flags & (labels == 1))[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Detection latency", f"{(hits[0] - start + 1) * WINDOW / FS:.1f} s" if len(hits) else "missed")
    c2.metric("Seizure windows caught", f"{len(hits)} / {burst}")
    c3.metric("False-alarm windows", int((flags & (labels == 0)).sum()))

# ------------------------------------------------------------------ tab 3
with tab3:
    st.write(f"Upload a CSV with **one window per row, {WINDOW} values per row** (about 1 s at {FS:.0f} Hz, no header).")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        df = pd.read_csv(up, header=None).apply(pd.to_numeric, errors="coerce").dropna()
        if df.shape[1] != WINDOW:
            st.error(f"Expected {WINDOW} columns, got {df.shape[1]}.")
        else:
            pr = predict(df.to_numpy(dtype=np.float32))
            st.dataframe(pd.DataFrame({"window": np.arange(len(pr)), "P(seizure)": pr.round(4),
                                       "alert": pr >= thr}))
            fig, ax = plt.subplots(figsize=(8, 2.5))
            ax.plot(np.arange(WINDOW) / FS, df.iloc[0].to_numpy(), lw=0.8)
            ax.set(title="First window", xlabel="Time (s)")
            st.pyplot(fig)
            plt.close(fig)

# ------------------------------------------------------------------ tab 4
with tab4:
    res = json.load(open(OUT / "results.json"))
    st.dataframe(pd.DataFrame(res["metrics"]).T[["accuracy", "precision", "sensitivity", "specificity", "f1", "auc"]].round(4))
    st.write(f"CNN: **{res['cnn_params']:,} parameters**, **{res['cnn_cpu_ms']:.2f} ms** per 1-second window on CPU.")
    if res.get("leakage"):
        lk = res["leakage"]
        st.write(f"Leakage check (RandomForest F1): random window split **{lk['random_window_split_f1']:.3f}** "
                 f"vs recording-wise split **{lk['recording_wise_split_f1']:.3f}**.")
    for col, names in zip(st.columns(2), [["roc.png", "confusion_cnn.png"], ["robustness.png", "training_curves.png"]]):
        for nme in names:
            if (OUT / nme).exists():
                col.image(str(OUT / nme))
