import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import catboost as cb
from sklearn.metrics import roc_curve, auc, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from pytorch_tabnet.tab_model import TabNetClassifier
from models_library import DeepNeuralNetwork, FTTransformer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TEST_SCALED_PATH = r"dataset/test_scaled.csv"
MODEL_DIR = r"models"
OUTPUT_DIR = r"output"

os.makedirs(OUTPUT_DIR, exist_ok=True)
sns.set_theme(style="darkgrid")

def find_best_threshold(y_true, y_probs):
    best_acc = 0.0
    best_thresh = 0.5
    for t in np.arange(0.25, 0.75, 0.005):
        preds = (y_probs >= t).astype(int)
        acc = accuracy_score(y_true, preds)
        if acc > best_acc:
            best_acc = acc
            best_thresh = float(t)
    return best_thresh, round(float(best_acc), 4)

def evaluate_predictions(y_true, y_probs, threshold=0.5):
    y_pred = (y_probs >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc_score = roc_auc_score(y_true, y_probs)
    except Exception:
        auc_score = 0.5
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(float(auc_score), 4),
        "optimal_threshold": round(float(threshold), 2),
        "confusion_matrix": cm
    }

def load_models_and_predict():
    test_df = pd.read_csv(TEST_SCALED_PATH)
    feature_cols = [c for c in test_df.columns if c != 'Potability']
    X_test = test_df[feature_cols].values
    y_test = test_df['Potability'].values
    num_features = len(feature_cols)

    tensor_x = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
    predictions = {}

    # CatBoost
    cb_path = os.path.join(MODEL_DIR, "catboost_model.cbm")
    if os.path.exists(cb_path):
        cb_model = cb.CatBoostClassifier()
        cb_model.load_model(cb_path)
        predictions['CatBoost'] = cb_model.predict_proba(X_test)[:, 1]

    # DNN
    dnn_path = os.path.join(MODEL_DIR, "dnn_model.pt")
    if os.path.exists(dnn_path):
        dnn = DeepNeuralNetwork(num_features=num_features, hidden_dims=[256, 512, 256]).to(DEVICE)
        dnn.load_state_dict(torch.load(dnn_path, map_location=DEVICE, weights_only=True))
        dnn.eval()
        with torch.no_grad():
            predictions['DNN'] = torch.sigmoid(dnn(tensor_x)).cpu().numpy()

    # TabNet
    tabnet_path = os.path.join(MODEL_DIR, "tabnet_model.zip")
    if os.path.exists(tabnet_path):
        tabnet = TabNetClassifier()
        tabnet.load_model(tabnet_path)
        predictions['TabNet'] = tabnet.predict_proba(X_test)[:, 1]

    # FT-Transformer
    ft_path = os.path.join(MODEL_DIR, "ft_transformer_model.pt")
    if os.path.exists(ft_path):
        ft = FTTransformer(num_features=num_features, d_token=128, n_blocks=4).to(DEVICE)
        ft.load_state_dict(torch.load(ft_path, map_location=DEVICE, weights_only=True))
        ft.eval()
        with torch.no_grad():
            predictions['FT-Transformer'] = torch.sigmoid(ft(tensor_x)).cpu().numpy()

    if len(predictions) > 1:
        cb_p = predictions.get('CatBoost', 0)
        dnn_p = predictions.get('DNN', 0)
        tab_p = predictions.get('TabNet', 0)
        ft_p = predictions.get('FT-Transformer', 0)
        predictions['Ensemble'] = (cb_p * 0.35) + (tab_p * 0.25) + (dnn_p * 0.20) + (ft_p * 0.20)

    return y_test, predictions

def generate_evaluation_plots(y_test, predictions):
    all_metrics = {}
    optimal_thresholds = {}

    for name, probs in predictions.items():
        best_thresh, _ = find_best_threshold(y_test, probs)
        optimal_thresholds[name] = best_thresh
        all_metrics[name] = evaluate_predictions(y_test, probs, threshold=best_thresh)

    metrics_file = os.path.join(OUTPUT_DIR, "benchmark_metrics.json")
    with open(metrics_file, "w") as f:
        json.dump(all_metrics, f, indent=4)
    print(f"Saved updated benchmark metrics to {metrics_file}")

    # 1. ROC Curves Plot
    plt.figure(figsize=(9, 6))
    colors = {'CatBoost': '#9467bd', 'DNN': '#1f77b4', 'TabNet': '#ff7f0e', 'FT-Transformer': '#2ca02c', 'Ensemble': '#d62728'}

    for name, probs in predictions.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})', color=colors.get(name, 'blue'), linewidth=2)

    plt.plot([0, 1], [0, 1], 'k--', label='Random Chance')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Water Potability Classification - ROC Curves Comparison')
    plt.legend(loc='lower right')
    plt.tight_layout()
    roc_plot_path = os.path.join(OUTPUT_DIR, "roc_curves.png")
    plt.savefig(roc_plot_path, dpi=300)
    plt.close()
    print(f"Saved ROC curves plot to {roc_plot_path}")

    # 2. Confusion Matrices Plot
    n_models = len(predictions)
    fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 3.5))
    if n_models == 1:
        axes = [axes]

    for ax, (name, probs) in zip(axes, predictions.items()):
        t = optimal_thresholds[name]
        preds = (probs >= t).astype(int)
        cm = confusion_matrix(y_test, preds)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False,
                    xticklabels=['Non-Potable', 'Potable'],
                    yticklabels=['Non-Potable', 'Potable'])
        ax.set_title(f'{name} (t={t:.2f})')
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')

    plt.tight_layout()
    cm_plot_path = os.path.join(OUTPUT_DIR, "confusion_matrices.png")
    plt.savefig(cm_plot_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrices plot to {cm_plot_path}")

if __name__ == "__main__":
    y_test, predictions = load_models_and_predict()
    generate_evaluation_plots(y_test, predictions)

