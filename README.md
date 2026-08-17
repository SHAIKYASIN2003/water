# Water Quality Classification & Environmental Risk Assessment AI Agent

An advanced Machine Learning system and interactive Web Application for predicting water potability, analyzing WHO standard compliance, and providing actionable environmental risk assessments.

The application leverages a **Multi-Model Ensemble** comprising a Deep Neural Network (DNN with Squeeze-and-Excitation Attention), TabNet (Attentive Interpretable Tabular Learning), CatBoost, and FT-Transformer (Feature Tokenizer Transformer).

---

## 🌟 Key Features

- 💧 **Single Sample Analyzer**: Interactive slider dashboard for real-time risk assessment, WHO parameter violation detection, and custom remediation advice.
- 📁 **Batch CSV Predictor**: Upload CSV datasets of water samples to get batch predictions and download processed risk scores.
- 📊 **Model Benchmarks**: Comparative performance evaluation (Accuracy, Precision, Recall, F1-Score, ROC-AUC) across DNN, TabNet, CatBoost, FT-Transformer, and Ensemble models.
- ⚙️ **Feature Engineering Pipeline**: Generates 23 domain-specific chemical interaction features, WHO threshold deviations, non-linear transforms, and PCA components.
- 🌐 **Modern Futuristic Web Interface**: Responsive dark-mode dashboard with real-time risk gauge charts, interactive plots, and status badges.

---

## 🚀 Quick Start (1-Minute Setup)

### 1. Install Requirements
Open your terminal or command prompt in the project directory and run:
```bash
pip install -r requirements.txt
```

### 2. Run the Web Server
- **Windows (1-Click)**: Double-click `run_web.bat`
- **Command Line**:
  ```bash
  # Enter project folder if you are in the root directory:
  cd water

  # Start the server:
  python server.py
  ```

### 3. Open in Browser
Navigate to:
👉 **[http://127.0.0.1:8000](http://127.0.0.1:8000)** or **[http://localhost:8000](http://localhost:8000)**

---

## 📋 Prerequisites & Requirements

- **Python**: Version 3.9 or higher (Python 3.10+ recommended)
- **Dependencies**: Listed in `requirements.txt`

### Required Python Libraries:
- `fastapi` & `uvicorn` (Web API Framework & ASGI Server)
- `pydantic` & `python-multipart` (Data Validation & File Upload Handling)
- `torch` (PyTorch for Deep Learning models & FT-Transformer)
- `pytorch-tabnet` (TabNet tabular neural network classifier)
- `catboost` (High-performance gradient boosting classifier)
- `scikit-learn` & `imbalanced-learn` (Preprocessing, MICE Imputation, Metrics, & SMOTE)
- `pandas` & `numpy` (Data processing and array operations)
- `matplotlib` & `seaborn` (Visualizations & Evaluation plot exports)

---

## ⚙️ Step-by-Step Installation Guide

### Step 1: Clone or Open Project Directory
```bash
# Clone the repository
git clone https://github.com/SHAIKYASIN2003/water.git

# Navigate into the project folder
cd water
```

### Step 2: (Recommended) Create & Activate Virtual Environment

- **On Windows (PowerShell)**:
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  ```
- **On Windows (Command Prompt `cmd.exe`)**:
  ```cmd
  python -m venv venv
  venv\Scripts\activate.bat
  ```
- **On macOS / Linux**:
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### Step 3: Install Required Dependencies
Ensure `pip` is up to date, then install all packages:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🌐 How to Run the Web Server

### Option A: 1-Click Launch (Windows)
Double-click `run_web.bat` in the project folder. It will automatically navigate into the directory and launch `python server.py`.

### Option B: Direct Python Execution (Standard)
```bash
python server.py
```
This boots the FastAPI server on `http://127.0.0.1:8000` with automated model loading.

### Option C: Uvicorn with Live Auto-Reload (Development Mode)
If you are developing or modifying code, run uvicorn with `--reload`:
```bash
uvicorn server:app --reload --host 127.0.0.1 --port 8000
```

### Option D: Custom Host and Port
You can specify a different port if port 8000 is occupied:
```bash
uvicorn server:app --host 0.0.0.0 --port 8080
```

---

## 🖥️ Using the Web Application

Once the server displays `Application startup complete` and `Uvicorn running on http://127.0.0.1:8000`:

1. Open your web browser and go to **[http://127.0.0.1:8000](http://127.0.0.1:8000)**.
2. **Single Sample Analyzer**: Adjust water chemical metrics (pH, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic Carbon, Trihalomethanes, Turbidity) using interactive sliders and click **Analyze Water Quality**.
3. **Batch Prediction**: Upload a CSV file of water samples to receive real-time classification and download the augmented results.
4. **Model Benchmarks**: View live comparison metrics across Ensemble, CatBoost, TabNet, DNN, and FT-Transformer models.

---

## 🔧 Troubleshooting & Common Issues

- **Port already in use (`Errno 10048` or `Address already in use`)**:
  - Close any other running instance of the server or run on a different port:
    ```bash
    uvicorn server:app --port 8080
    ```
- **ModuleNotFoundError (e.g. `No module named 'fastapi'` or `'torch'`)**:
  - Ensure your virtual environment is activated before running `pip install -r requirements.txt`.
- **PyTorch / CUDA Support**:
  - CPU inference is enabled by default and runs extremely fast. No dedicated GPU is required.

---

## 🛠️ Complete Machine Learning Workflow

If you want to re-preprocess data, retrain models, or regenerate benchmark charts, run the following steps in sequence:

### 1. Data Preprocessing & Feature Engineering
Reads raw dataset from `dataset/water_potability.csv`, fills missing values via Iterative Imputer (MICE), generates 23 engineered features, applies SMOTE oversampling, and saves scaled datasets to `dataset/`.
```bash
python preprocess.py
```

### 2. Model Training
Trains DNN (with SE-Attention), TabNet, and FT-Transformer using Focal Loss to combat class imbalance. Saves trained model checkpoints and scalers to `models/`.
```bash
python train.py
```

### 3. Model Evaluation & Benchmark Generation
Evaluates trained models on the test set, computes metrics, generates ROC curves, confusion matrices, feature importance charts, and saves metrics to `output/benchmark_metrics.json`.
```bash
python evaluate.py
```

### 4. Serve Web App
Starts the web application with updated models and benchmarks.
```bash
python server.py
```

---

## 📊 Model Evaluation & Benchmark Results

The models were systematically evaluated on a held-out test set (`dataset/test_scaled.csv`) across key classification metrics: **Accuracy**, **Precision**, **Recall**, **F1-Score**, **ROC-AUC**, and **Optimal Decision Threshold**.

### 📈 Comparative Performance Summary

| Model Architecture | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Optimal Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **Ensemble (Soft-Voting)** | **82.48%** | 89.81% | 68.17% | **0.7751** | **0.9183** | `0.48` |
| 🥈 **CatBoost Classifier** | 82.32% | 92.60% | 65.29% | 0.7658 | 0.9145 | `0.54` |
| 🥉 **TabNet Classifier** | 82.09% | 86.21% | **70.86%** | 0.7779 | 0.9031 | `0.54` |
| 🧠 **Deep Neural Network (DNN)** | 80.73% | 87.92% | 65.47% | 0.7505 | 0.8989 | `0.49` |
| ⚡ **FT-Transformer** | 79.46% | **99.67%** | 53.78% | 0.6986 | 0.7698 | `0.39` |

---

### 🧩 Confusion Matrix Breakdown

| Model | True Negatives (TN) | False Positives (FP) | False Negatives (FN) | True Positives (TP) | Total Samples |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ensemble** | 657 | 43 | 177 | 379 | 1,256 |
| **CatBoost** | 671 | 29 | 193 | 363 | 1,256 |
| **TabNet** | 637 | 63 | 162 | 394 | 1,256 |
| **DNN** | 650 | 50 | 192 | 364 | 1,256 |
| **FT-Transformer** | 699 | 1 | 257 | 299 | 1,256 |

---

### 💡 Key Model Insights

1. **Ensemble Model (Weighted Soft-Voting)**:
   - Combines predictions: **35% CatBoost + 25% TabNet + 20% DNN + 20% FT-Transformer**.
   - Achieves the overall **highest Accuracy (82.48%)** and **ROC-AUC (0.9183)**.
   - Provides optimal stability and balanced error reduction across all water quality parameters.

2. **CatBoost Gradient Boosting**:
   - Outperforms single neural architectures in Precision (**92.60%**) and ROC-AUC (**0.9145**).
   - Highly effective at discovering complex non-linear feature interactions among chemical parameters (e.g., pH, Sulfate, Hardness ratios).

3. **TabNet Classifier**:
   - Achieves the **highest Recall (70.86%)** among all individual models, correctly identifying 394 out of 556 potable samples.
   - Leverages sequential attentive masking for feature interpretability.

4. **Deep Neural Network (DNN with SE-Attention)**:
   - Uses Squeeze-and-Excitation attention blocks and Focal Loss ($\alpha=0.5, \gamma=1.5$) to focus on hard-to-classify samples.
   - Solid baseline performance with **80.73% Accuracy** and **0.8989 ROC-AUC**.

5. **FT-Transformer (Feature Tokenizer Transformer)**:
   - Delivers extraordinary **Precision (99.67%)** with only 1 False Positive out of 700 non-potable samples.
   - Exceptional for high-consequence risk scenarios where false positive potability alerts must be strictly minimized.

---

### 🖼️ Generated Evaluation Artifacts

The evaluation script (`evaluate.py`) exports high-resolution visual plots to the `output/` directory:
- **`output/roc_curves.png`**: ROC curve plot comparing trade-offs across all 5 model configurations.
- **`output/confusion_matrices.png`**: Multi-panel heatmaps of confusion matrices at optimal classification decision thresholds.

---

## 🔌 API Endpoints

The FastAPI backend exposes the following REST API endpoints:

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the main HTML Web Application interface |
| `/api/analyze` | `POST` | Accepts single sample JSON input and returns risk score, WHO violations, and predictions |
| `/api/batch` | `POST` | Accepts CSV file upload for batch prediction processing |
| `/api/benchmark` | `GET` | Returns stored model evaluation metrics and benchmark stats |
| `/api/plots/{plot_name}` | `GET` | Returns generated visualization image files (`roc_curves.png`, `confusion_matrix.png`, etc.) |

---

## 📁 Project Structure

```
water/
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation and guide
├── run_web.bat                 # Windows 1-click web application launcher
├── server.py                   # FastAPI server & route handlers
├── agent.py                    # Water Quality AI Agent logic & WHO compliance engine
├── models_library.py           # Deep Learning architecture definitions (DNN, FT-Transformer, FocalLoss)
├── preprocess.py               # Feature engineering & dataset preparation script
├── train.py                    # Model training script
├── evaluate.py                 # Evaluation & plot generation script
├── dataset/                    # Raw & processed CSV dataset files
│   ├── water_potability.csv    # Source dataset
│   ├── train_scaled.csv        # Processed training dataset
│   └── test_scaled.csv         # Processed test dataset
├── models/                     # Saved PyTorch model checkpoints & scalers
├── output/                     # Benchmark metrics JSON & visualization plots
└── static/                     # Frontend static assets
    ├── index.html              # Main web app HTML interface
    ├── style.css               # Web app styling (Dark mode, glassmorphism)
    └── app.js                  # Frontend JavaScript interactivity & API calls
```

---

## 👤 Author & Contact

- **Author**: Shaik Yasin
- **GitHub**: [@SHAIKYASIN2003](https://github.com/SHAIKYASIN2003)
- **Repository**: [https://github.com/SHAIKYASIN2003/water](https://github.com/SHAIKYASIN2003/water)
- **Email**: [shakeyasin2003@gmail.com](mailto:shakeyasin2003@gmail.com)

---

## 📜 License & Credits

Developed for Water Quality Classification & Environmental Risk Assessment using PyTorch, FastAPI, CatBoost, and Scikit-Learn.
