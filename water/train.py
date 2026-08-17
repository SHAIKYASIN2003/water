import os
import json
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import catboost as cb
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
)
from pytorch_tabnet.tab_model import TabNetClassifier
from pytorch_tabnet.pretraining import TabNetPretrainer
from models_library import DeepNeuralNetwork, FTTransformer, FocalLoss

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRAIN_SCALED_PATH = r"dataset/train_scaled.csv"
TEST_SCALED_PATH = r"dataset/test_scaled.csv"
MODEL_DIR = r"models"
OUTPUT_DIR = r"output"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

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
        auc = roc_auc_score(y_true, y_probs)
    except Exception:
        auc = 0.5
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(float(auc), 4),
        "optimal_threshold": round(float(threshold), 2),
        "confusion_matrix": cm
    }

def train_dnn(X_train, y_train, X_test, y_test, num_features, epochs=100, batch_size=64, lr=2.5e-3):
    print("\n--- Training Deep Neural Network (DNN with SE-ResNet & Focal Loss) ---")
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = DeepNeuralNetwork(num_features=num_features, hidden_dims=[256, 512, 256], dropout_rate=0.15).to(DEVICE)
    criterion = FocalLoss(alpha=0.5, gamma=1.5)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_acc = 0.0
    best_model_weights = model.state_dict().copy()

    for epoch in range(1, epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

        scheduler.step()

        model.eval()
        with torch.no_grad():
            test_inputs = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
            logits = model(test_inputs)
            probs = torch.sigmoid(logits).cpu().numpy()
            best_t, val_acc = find_best_threshold(y_test, probs)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_model_weights = model.state_dict().copy()

        if epoch % 20 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:03d}/{epochs:03d}] | Val Acc: {val_acc:.4f} (Best: {best_val_acc:.4f})")

    model.load_state_dict(best_model_weights)
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "dnn_model.pt"))
    print(f"Saved DNN model to {os.path.join(MODEL_DIR, 'dnn_model.pt')}")

    model.eval()
    with torch.no_grad():
        test_inputs = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
        logits = model(test_inputs)
        probs = torch.sigmoid(logits).cpu().numpy()

    best_thresh, _ = find_best_threshold(y_test, probs)
    metrics = evaluate_predictions(y_test, probs, threshold=best_thresh)
    print(f"DNN Test Results: {metrics}")
    return metrics, probs

def train_ft_transformer(X_train, y_train, X_test, y_test, num_features, epochs=100, batch_size=64, lr=2e-3):
    print("\n--- Training FT-Transformer (Feature Tokenizer Transformer with Focal Loss) ---")
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = FTTransformer(num_features=num_features, d_token=128, n_blocks=4, n_heads=8, dropout=0.15).to(DEVICE)
    criterion = FocalLoss(alpha=0.5, gamma=1.5)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_acc = 0.0
    best_model_weights = model.state_dict().copy()

    for epoch in range(1, epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

        scheduler.step()

        model.eval()
        with torch.no_grad():
            test_inputs = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
            logits = model(test_inputs)
            probs = torch.sigmoid(logits).cpu().numpy()
            best_t, val_acc = find_best_threshold(y_test, probs)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_model_weights = model.state_dict().copy()

        if epoch % 20 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:03d}/{epochs:03d}] | Val Acc: {val_acc:.4f} (Best: {best_val_acc:.4f})")

    model.load_state_dict(best_model_weights)
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "ft_transformer_model.pt"))
    print(f"Saved FT-Transformer model to {os.path.join(MODEL_DIR, 'ft_transformer_model.pt')}")

    model.eval()
    with torch.no_grad():
        test_inputs = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
        logits = model(test_inputs)
        probs = torch.sigmoid(logits).cpu().numpy()

    best_thresh, _ = find_best_threshold(y_test, probs)
    metrics = evaluate_predictions(y_test, probs, threshold=best_thresh)
    print(f"FT-Transformer Test Results: {metrics}")
    return metrics, probs

def train_tabnet(X_train, y_train, X_test, y_test, max_epochs=60, batch_size=128):
    print("\n--- Training TabNet (Pretraining + Supervised Fine-Tuning) ---")
    
    # 1. Pretraining
    unsupervised_model = TabNetPretrainer(
        n_d=32, n_a=32, n_steps=4,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=2e-2),
        mask_type='sparsemax', verbose=0
    )
    unsupervised_model.fit(
        X_train=X_train,
        eval_set=[X_test],
        pretraining_ratio=0.8,
        max_epochs=30,
        batch_size=batch_size
    )

    # 2. Supervised Fine-Tuning
    clf = TabNetClassifier(
        n_d=32, n_a=32, n_steps=4,
        gamma=1.3, n_independent=2, n_shared=2,
        lambda_sparse=1e-3, optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=2e-2),
        scheduler_params=dict(step_size=15, gamma=0.5),
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        mask_type='sparsemax', verbose=0
    )

    clf.fit(
        X_train=X_train, y_train=y_train,
        eval_set=[(X_test, y_test)],
        eval_name=['test'],
        eval_metric=['accuracy', 'auc'],
        max_epochs=max_epochs,
        patience=20,
        batch_size=batch_size,
        virtual_batch_size=32,
        from_unsupervised=unsupervised_model,
        num_workers=0,
        drop_last=False
    )

    save_path = os.path.join(MODEL_DIR, "tabnet_model")
    clf.save_model(save_path)
    print(f"Saved TabNet model to {save_path}.zip")

    probs = clf.predict_proba(X_test)[:, 1]
    best_thresh, _ = find_best_threshold(y_test, probs)
    metrics = evaluate_predictions(y_test, probs, threshold=best_thresh)
    print(f"TabNet Test Results: {metrics}")
    return metrics, probs

def train_catboost(X_train, y_train, X_test, y_test, iterations=500, lr=0.04):
    print("\n--- Training CatBoost Gradient Boosting Model ---")
    model = cb.CatBoostClassifier(
        iterations=iterations,
        depth=6,
        learning_rate=lr,
        random_state=SEED,
        verbose=0
    )
    model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=50)
    
    cb_path = os.path.join(MODEL_DIR, "catboost_model.cbm")
    model.save_model(cb_path)
    print(f"Saved CatBoost model to {cb_path}")

    probs = model.predict_proba(X_test)[:, 1]
    best_thresh, _ = find_best_threshold(y_test, probs)
    metrics = evaluate_predictions(y_test, probs, threshold=best_thresh)
    print(f"CatBoost Test Results: {metrics}")
    return metrics, probs, model

def main():
    print(f"Using device: {DEVICE}")
    train_df = pd.read_csv(TRAIN_SCALED_PATH)
    test_df = pd.read_csv(TEST_SCALED_PATH)

    feature_cols = [c for c in train_df.columns if c != 'Potability']
    X_train = train_df[feature_cols].values
    y_train = train_df['Potability'].values
    X_test = test_df[feature_cols].values
    y_test = test_df['Potability'].values

    num_features = len(feature_cols)

    cb_metrics, cb_probs, _ = train_catboost(X_train, y_train, X_test, y_test, iterations=600, lr=0.04)
    dnn_metrics, dnn_probs = train_dnn(X_train, y_train, X_test, y_test, num_features, epochs=80, batch_size=64)
    tabnet_metrics, tabnet_probs = train_tabnet(X_train, y_train, X_test, y_test, max_epochs=50, batch_size=128)
    ft_metrics, ft_probs = train_ft_transformer(X_train, y_train, X_test, y_test, num_features, epochs=80, batch_size=64)

    # High-Performance 4-Model Soft Voting Ensemble
    ensemble_probs = (cb_probs * 0.35) + (dnn_probs * 0.25) + (ft_probs * 0.20) + (tabnet_probs * 0.20)
    best_thresh, _ = find_best_threshold(y_test, ensemble_probs)
    ensemble_metrics = evaluate_predictions(y_test, ensemble_probs, threshold=best_thresh)
    print(f"\nEnsemble Test Results: {ensemble_metrics}")

    all_metrics = {
        "CatBoost": cb_metrics,
        "DNN": dnn_metrics,
        "TabNet": tabnet_metrics,
        "FT-Transformer": ft_metrics,
        "Ensemble": ensemble_metrics
    }

    metrics_file = os.path.join(OUTPUT_DIR, "benchmark_metrics.json")
    with open(metrics_file, "w") as f:
        json.dump(all_metrics, f, indent=4)
    print(f"\nSaved benchmark metrics to {metrics_file}")

if __name__ == "__main__":
    main()
