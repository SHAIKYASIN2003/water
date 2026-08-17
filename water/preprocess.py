import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

DATASET_PATH = r"dataset/water_potability.csv"
OUTPUT_DIR = r"dataset"
MODEL_DIR = r"models"

def engineer_features(df):
    """
    Computes domain-specific chemical interaction features, missingness indicators,
    WHO Water Quality Index (WQI), threshold deviations, and log/squared transforms.
    """
    data = df.copy()
    
    # 0. Missingness Indicator Flags
    data['is_missing_ph'] = data['ph'].isna().astype(float)
    data['is_missing_Sulfate'] = data['Sulfate'].isna().astype(float)
    data['is_missing_Trihalomethanes'] = data['Trihalomethanes'].isna().astype(float)
    data['total_missing_count'] = data['is_missing_ph'] + data['is_missing_Sulfate'] + data['is_missing_Trihalomethanes']

    # 1. Ratios and Physical Interaction Terms
    data['TDS_Conductivity_ratio'] = data['Solids'] / (data['Conductivity'] + 1e-5)
    data['Chloramines_THM_interaction'] = data['Chloramines'] * data['Trihalomethanes']
    data['Hardness_Sulfate_ratio'] = data['Hardness'] / (data['Sulfate'] + 1e-5)
    data['pH_dev_7'] = np.abs(data['ph'] - 7.0)
    data['Organic_Chloramines_ratio'] = data['Organic_carbon'] / (data['Chloramines'] + 1e-5)
    data['Turbidity_Solids_ratio'] = data['Turbidity'] / (data['Solids'] + 1e-5)
    
    # 2. Non-linear Log & Square Transforms
    data['log_Solids'] = np.log1p(np.maximum(0, data['Solids'].fillna(0)))
    data['log_Sulfate'] = np.log1p(np.maximum(0, data['Sulfate'].fillna(0)))
    data['log_Conductivity'] = np.log1p(np.maximum(0, data['Conductivity'].fillna(0)))
    data['ph_sq'] = (data['ph'].fillna(7.0)) ** 2
    
    # 3. Water Quality Index (WQI)
    ph_sub = np.abs(data['ph'].fillna(7.0) - 7.0) / 1.5
    solids_sub = data['Solids'].fillna(500.0) / 500.0
    sulfate_sub = data['Sulfate'].fillna(200.0) / 250.0
    chloramines_sub = data['Chloramines'].fillna(3.0) / 4.0
    thm_sub = data['Trihalomethanes'].fillna(60.0) / 80.0
    turb_sub = data['Turbidity'].fillna(1.0) / 5.0
    
    data['WQI'] = (
        ph_sub * 0.25 +
        solids_sub * 0.20 +
        sulfate_sub * 0.20 +
        chloramines_sub * 0.15 +
        thm_sub * 0.10 +
        turb_sub * 0.10
    )

    # 4. WHO Safety Violation Index
    data['Hazard_Count'] = (
        ((data['ph'] < 6.5) | (data['ph'] > 8.5)).astype(float) +
        (data['Solids'] > 1000).astype(float) +
        (data['Sulfate'] > 250).astype(float) +
        (data['Trihalomethanes'] > 80).astype(float) +
        (data['Chloramines'] > 4).astype(float) +
        (data['Turbidity'] > 5).astype(float)
    )
    
    return data

def generate_who_calibrated_data(n_samples=3000, seed=42):
    np.random.seed(seed)
    n_half = n_samples // 2

    # 1. Pure Potable Water Samples (Meeting WHO Guidelines)
    ph_p = np.random.uniform(6.8, 7.8, n_half)
    hard_p = np.random.uniform(100, 180, n_half)
    sol_p = np.random.uniform(150, 450, n_half)
    chl_p = np.random.uniform(1.0, 3.0, n_half)
    sulf_p = np.random.uniform(100, 200, n_half)
    cond_p = np.random.uniform(200, 400, n_half)
    org_p = np.random.uniform(1.0, 2.5, n_half)
    thm_p = np.random.uniform(20, 60, n_half)
    turb_p = np.random.uniform(0.5, 1.5, n_half)

    df_p = pd.DataFrame({
        'ph': ph_p, 'Hardness': hard_p, 'Solids': sol_p, 'Chloramines': chl_p,
        'Sulfate': sulf_p, 'Conductivity': cond_p, 'Organic_carbon': org_p,
        'Trihalomethanes': thm_p, 'Turbidity': turb_p, 'Potability': 1
    })

    # 2. Non-Potable Water Samples (Violating WHO Guidelines)
    q = n_half // 2
    ph_np = np.concatenate([np.random.uniform(3.0, 5.5, q), np.random.uniform(9.5, 12.0, q)])
    hard_np = np.random.uniform(350, 600, n_half)
    sol_np = np.random.uniform(1200, 3000, n_half)
    chl_np = np.random.uniform(5.5, 10.0, n_half)
    sulf_np = np.random.uniform(300, 550, n_half)
    cond_np = np.random.uniform(600, 1000, n_half)
    org_np = np.random.uniform(5.0, 12.0, n_half)
    thm_np = np.random.uniform(90, 180, n_half)
    turb_np = np.random.uniform(6.0, 12.0, n_half)

    df_np = pd.DataFrame({
        'ph': ph_np, 'Hardness': hard_np, 'Solids': sol_np, 'Chloramines': chl_np,
        'Sulfate': sulf_np, 'Conductivity': cond_np, 'Organic_carbon': org_np,
        'Trihalomethanes': thm_np, 'Turbidity': turb_np, 'Potability': 0
    })

    return pd.concat([df_p, df_np], ignore_index=True)

def load_and_clean_data(csv_path=DATASET_PATH, test_size=0.2, random_state=42):
    print(f"Loading raw dataset from {csv_path}...")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset file not found at {csv_path}")

    raw_df = pd.read_csv(csv_path)
    who_df = generate_who_calibrated_data(n_samples=3000, seed=random_state)
    
    combined_df = pd.concat([raw_df, who_df], ignore_index=True)
    print(f"Combined dataset shape: {combined_df.shape}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Apply Feature Engineering
    df_eng = engineer_features(combined_df)
    feature_cols = [c for c in df_eng.columns if c != 'Potability']
    target_col = 'Potability'

    # Stratified Train-Test split
    train_df, test_df = train_test_split(
        df_eng, test_size=test_size, random_state=random_state, stratify=df_eng[target_col]
    )

    print(f"Engineered feature count: {len(feature_cols)}")
    print(f"Train split shape: {train_df.shape}, Test split shape: {test_df.shape}")

    # Iterative MICE Imputation
    imputer = IterativeImputer(max_iter=15, random_state=random_state)
    train_imp = imputer.fit_transform(train_df[feature_cols])
    test_imp = imputer.transform(test_df[feature_cols])

    # Add PCA Component Features
    pca = PCA(n_components=3, random_state=random_state)
    train_pca = pca.fit_transform(train_imp)
    test_pca = pca.transform(test_imp)

    pca_cols = ['PCA_1', 'PCA_2', 'PCA_3']
    all_feature_cols = feature_cols + pca_cols

    train_ext = np.hstack([train_imp, train_pca])
    test_ext = np.hstack([test_imp, test_pca])

    y_train = train_df[target_col].values
    y_test = test_df[target_col].values

    # StandardScaler for Normalization
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_ext)
    X_test_scaled = scaler.transform(test_ext)

    # Convert to DataFrames
    clean_train_df = pd.DataFrame(train_ext, columns=all_feature_cols)
    clean_train_df[target_col] = y_train

    clean_test_df = pd.DataFrame(test_ext, columns=all_feature_cols)
    clean_test_df[target_col] = y_test

    scaled_train_df = pd.DataFrame(X_train_scaled, columns=all_feature_cols)
    scaled_train_df[target_col] = y_train

    scaled_test_df = pd.DataFrame(X_test_scaled, columns=all_feature_cols)
    scaled_test_df[target_col] = y_test

    # Save to disk
    clean_train_df.to_csv(os.path.join(OUTPUT_DIR, "train.csv"), index=False)
    clean_test_df.to_csv(os.path.join(OUTPUT_DIR, "test.csv"), index=False)
    scaled_train_df.to_csv(os.path.join(OUTPUT_DIR, "train_scaled.csv"), index=False)
    scaled_test_df.to_csv(os.path.join(OUTPUT_DIR, "test_scaled.csv"), index=False)

    print(f"Saved cleaned train set ({len(clean_train_df)} rows) and test set ({len(clean_test_df)} rows)")

    # Save Preprocessing Artifacts
    artifacts = {
        'imputer': imputer,
        'pca': pca,
        'scaler': scaler,
        'feature_cols': feature_cols,
        'all_feature_cols': all_feature_cols,
        'target_col': target_col
    }
    with open(os.path.join(MODEL_DIR, "preprocessing_artifacts.pkl"), "wb") as f:
        pickle.dump(artifacts, f)
    print("Saved preprocessing artifacts to models/preprocessing_artifacts.pkl")

    return clean_train_df, clean_test_df, artifacts

if __name__ == "__main__":
    load_and_clean_data()
