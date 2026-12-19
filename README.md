
# SeizureSense 🧠
### EEG-Based Seizure Detection Using Machine Learning and Deep Learning

SeizureSense is an EEG-based seizure detection research prototype that uses machine learning and deep learning techniques to classify EEG signal windows as seizure or non-seizure activity.

The project combines traditional machine learning models and a 1D Convolutional Neural Network (CNN) to analyze EEG signals, extract relevant patterns, and identify seizure-related activity.

It also provides an interactive Streamlit dashboard for EEG window classification, model evaluation, and demonstration.

---

## 🚀 Project Overview

Epileptic seizures are associated with abnormal electrical activity in the brain. Electroencephalography (EEG) records this electrical activity and can be analyzed to identify patterns associated with seizures.

SeizureSense processes EEG signal windows and classifies them into two categories:

- **Seizure:** EEG window belonging to the seizure class.
- **Non-Seizure:** EEG window belonging to one of the non-seizure classes.

The system provides:
- EEG signal preprocessing and feature extraction.
- Machine learning-based classification.
- Deep learning-based classification using CNN.
- Model evaluation and performance visualization.
- Interactive EEG classification through a Streamlit dashboard.

## 🎯 Objectives

1. Develop an EEG-based seizure-window classification system.
2. Extract meaningful features from EEG signals.
3. Compare traditional machine learning and deep learning approaches.
4. Evaluate model performance using standard classification metrics.
5. Develop an interactive dashboard for EEG classification and visualization.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Numerical computation |
| Pandas | Dataset processing |
| Scikit-learn | Machine learning models and evaluation |
| PyTorch | CNN implementation |
| SciPy | Signal processing |
| Matplotlib | Data visualization |
| Streamlit | Interactive dashboard |

## 📊 Dataset

The project uses the **UCI Epileptic Seizure Recognition Dataset**.

Dataset characteristics:

- 11,500 EEG signal windows.
- 178 samples per window.
- Five original classes.
- Binary classification after label mapping.

### Label Mapping

| Original Label | Classification |
|---|---|
| 1 | Seizure |
| 2, 3, 4, 5 | Non-Seizure |

Each EEG window contains 178 numerical samples representing a short segment of EEG activity.

**Dataset source:** [UCI Machine Learning Repository – Epileptic Seizure Recognition](https://archive.ics.uci.edu/dataset/388/epileptic+seizure+recognition)

The raw dataset is not included in this repository. Obtain it from the original source and follow its applicable terms before use.

## ⚙️ Methodology

### 1. Data Preprocessing
- Load EEG signal data.
- Separate signal samples and class labels.
- Map the original five classes into two categories.
- Prepare the data for model training and evaluation.

### 2. Feature Extraction

The traditional machine learning models use extracted EEG features, including:

- Relative frequency band powers.
- Spectral entropy.
- Standard deviation.
- Line length.
- Kurtosis.
- Skewness.
- Zero-crossing fraction.
- Peak-to-peak amplitude.

### 3. Classification Models

The project explores the following approaches:

**Traditional Machine Learning**
- Random Forest
- Support Vector Machine (SVM)

**Deep Learning**
- 1D Convolutional Neural Network (CNN)

The CNN learns temporal patterns from EEG signal windows through convolutional layers, activation functions, pooling, and a final classification layer.

### 4. Model Evaluation

Models are evaluated using:

- Accuracy
- Precision
- Sensitivity (Recall)
- Specificity
- F1-score
- ROC-AUC

Additional visualizations include confusion matrices, ROC curves, training curves, and noise robustness analysis.

## 📈 Model Results

The initial five-epoch CNN training run produced the following results:

| Metric | Result |
|---|---:|
| Accuracy | 98.2% |
| Precision | 98.3% |
| Sensitivity | 93.2% |
| Specificity | 99.6% |
| F1-score | 95.7% |
| ROC-AUC | 99.8% |

**Note:** These are experimental results from the reported training run, not independently validated clinical performance. Results should be interpreted in the context of the dataset, split methodology, and evaluation setup.

### Performance Visualizations

**ROC Curve**

![ROC Curve](outputs/roc.png)

**Confusion Matrix**

![CNN Confusion Matrix](outputs/confusion_cnn.png)

**Training Curves**

![Training Curves](outputs/training_curves.png)

**Noise Robustness**

![Robustness Analysis](outputs/robustness.png)

## 🖥️ Streamlit Dashboard

SeizureSense includes an interactive dashboard for demonstrating EEG classification.

### Dashboard Features

1. **Single Window:** Classify an individual EEG window.
2. **Live Session Replay:** Demonstrate a simulated EEG session using prepared sample windows.
3. **Upload EEG:** Upload EEG windows in CSV format for classification.
4. **Model Results:** View model performance and evaluation visualizations.

The Live Session Replay is a simulation using prepared data, not a real-time EEG hardware acquisition system.

## 📂 Project Structure

```text
SeizureSense/
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── outputs/
│   ├── config.json
│   ├── model.pt
│   ├── demo_samples.npz
│   ├── results.json
│   ├── roc.png
│   ├── confusion_cnn.png
│   ├── training_curves.png
│   ├── robustness.png
│   └── examples.png
│
└── data/
    └── Downloaded dataset (not included)
```

## 💻 Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/koushikcodez/SeizureSense.git
cd SeizureSense
```

### Step 2: Create a Virtual Environment

Windows:

```powershell
python -m venv venv
venv\Scripts\activate
```

Linux/macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Prepare the Dataset

Download the UCI Epileptic Seizure Recognition dataset and prepare the CSV file expected by the training script.

Place it at:

```text
data/data.csv
```

The CSV should contain 178 signal sample columns (`X1` through `X178`) and a label column (`y`).

### Step 5: Train the Model

```bash
python train.py
```

For a shorter test run:

```bash
python train.py --epochs 5
```

The training process generates model files and evaluation outputs in the `outputs/` directory.

### Step 6: Run the Dashboard

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

The included trained model and demo samples allow the dashboard to be explored without retraining, provided the required output files are present.

## 🔬 Future Improvements

- Integration with real-time EEG acquisition hardware.
- Evaluation on independent EEG datasets.
- Patient-independent model validation.
- Improved noise-resistant signal processing.
- More advanced deep learning architectures.
- Real-time seizure detection and alert generation.
- Deployment on edge devices for low-latency processing.

## ⚠️ Limitations and Disclaimer

SeizureSense is an educational and research prototype developed for experimentation with EEG signal processing and machine learning.

- It is designed for seizure-window classification, not seizure forecasting.
- It has not been clinically validated.
- The simulated session replay is not a live EEG hardware connection.
- Predictions must not be used as a substitute for professional medical diagnosis or treatment.

**This project is not a medical device.**

## 👨‍💻 Author

**Koushik K.**

Electronics and Telecommunication Engineering

GitHub: [@koushikcodez](https://github.com/koushikcodez)

---

⭐ If you find this project interesting, consider starring the repository!

**Repository:** [SeizureSense](https://github.com/koushikcodez/SeizureSense)
