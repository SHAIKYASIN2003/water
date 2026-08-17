import os
import pickle
import numpy as np
import pandas as pd
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from models_library import DeepNeuralNetwork, FTTransformer

WHO_STANDARDS = {
    "ph": {"min": 6.5, "max": 8.5, "ideal_min": 7.0, "ideal_max": 8.0, "unit": "pH"},
    "Hardness": {"min": 0, "max": 300.0, "ideal_max": 180.0, "unit": "mg/L"},
    "Solids": {"min": 0, "max": 1000.0, "ideal_max": 500.0, "unit": "ppm"},
    "Chloramines": {"min": 0, "max": 4.0, "ideal_max": 3.0, "unit": "ppm"},
    "Sulfate": {"min": 0, "max": 250.0, "ideal_max": 200.0, "unit": "mg/L"},
    "Conductivity": {"min": 0, "max": 800.0, "ideal_max": 400.0, "unit": "µS/cm"},
    "Organic_carbon": {"min": 0, "max": 4.0, "ideal_max": 2.0, "unit": "ppm"},
    "Trihalomethanes": {"min": 0, "max": 80.0, "ideal_max": 60.0, "unit": "µg/L"},
    "Turbidity": {"min": 0, "max": 5.0, "ideal_max": 1.0, "unit": "NTU"}
}

class WaterQualityAgent:
    """
    AI Agent for Water Quality Classification and Environmental Risk Assessment.
    Computes 23 engineered features and evaluates sample potability using DNN, TabNet, and FT-Transformer.
    """
    def __init__(self, model_dir="models"):
        self.model_dir = model_dir
        self.artifacts = None
        self.scaler = None
        self.imputer = None
        self.pca = None
        self.feature_cols = None
        self.all_feature_cols = None
        self.dnn_model = None
        self.ft_model = None
        self.tabnet_model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.load_resources()

    def load_resources(self):
        artifact_path = os.path.join(self.model_dir, "preprocessing_artifacts.pkl")
        if os.path.exists(artifact_path):
            with open(artifact_path, "rb") as f:
                self.artifacts = pickle.load(f)
                self.scaler = self.artifacts['scaler']
                self.imputer = self.artifacts['imputer']
                self.pca = self.artifacts.get('pca', None)
                self.feature_cols = self.artifacts['feature_cols']
                self.all_feature_cols = self.artifacts.get('all_feature_cols', self.feature_cols)

        num_features = len(self.all_feature_cols) if self.all_feature_cols else 23

        # Load DNN Model
        dnn_path = os.path.join(self.model_dir, "dnn_model.pt")
        if os.path.exists(dnn_path):
            self.dnn_model = DeepNeuralNetwork(num_features=num_features, hidden_dims=[256, 512, 256]).to(self.device)
            self.dnn_model.load_state_dict(torch.load(dnn_path, map_location=self.device, weights_only=True))
            self.dnn_model.eval()

        # Load FT-Transformer Model
        ft_path = os.path.join(self.model_dir, "ft_transformer_model.pt")
        if os.path.exists(ft_path):
            self.ft_model = FTTransformer(num_features=num_features, d_token=128, n_blocks=4).to(self.device)
            self.ft_model.load_state_dict(torch.load(ft_path, map_location=self.device, weights_only=True))
            self.ft_model.eval()

        # Load TabNet Model
        tabnet_path = os.path.join(self.model_dir, "tabnet_model.zip")
        if os.path.exists(tabnet_path):
            self.tabnet_model = TabNetClassifier()
            self.tabnet_model.load_model(tabnet_path)

    def engineer_features(self, df):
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

    def predict_potability(self, feature_dict):
        df_single = pd.DataFrame([feature_dict])
        raw_cols = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate", "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]
        for col in raw_cols:
            if col not in df_single.columns or pd.isnull(df_single[col].iloc[0]):
                df_single[col] = np.nan

        # Engineer 20 base features
        df_eng = self.engineer_features(df_single)
        
        # MICE Imputation
        imp_features = self.imputer.transform(df_eng[self.feature_cols])

        # PCA Component features
        if self.pca is not None:
            pca_feats = self.pca.transform(imp_features)
            ext_features = np.hstack([imp_features, pca_feats])
        else:
            ext_features = imp_features

        # Quantile Scaling
        scaled_features = self.scaler.transform(ext_features)
        tensor_x = torch.tensor(scaled_features, dtype=torch.float32).to(self.device)

        probs = {}

        # DNN
        if self.dnn_model is not None:
            with torch.no_grad():
                probs['DNN'] = float(torch.sigmoid(self.dnn_model(tensor_x)).cpu().numpy()[0])

        # FT-Transformer
        if self.ft_model is not None:
            with torch.no_grad():
                probs['FT-Transformer'] = float(torch.sigmoid(self.ft_model(tensor_x)).cpu().numpy()[0])

        # TabNet
        if self.tabnet_model is not None:
            tabnet_p = self.tabnet_model.predict_proba(scaled_features)[:, 1][0]
            probs['TabNet'] = float(tabnet_p)

        # Ensemble Weighted Average
        if probs:
            probs['Ensemble'] = float(np.mean(list(probs.values())))

        return probs

    def evaluate_risk(self, feature_dict):
        violations = []
        param_risk_penalties = 0.0
        max_possible_penalty = len(WHO_STANDARDS) * 10.0

        for param, rules in WHO_STANDARDS.items():
            val = feature_dict.get(param, None)
            if val is None or pd.isnull(val):
                continue

            unit = rules['unit']
            if 'min' in rules and val < rules['min']:
                penalty = min(10.0, (rules['min'] - val) / (rules['min'] + 1e-5) * 10.0)
                param_risk_penalties += penalty
                violations.append({
                    "parameter": param,
                    "value": round(float(val), 2),
                    "threshold": f">= {rules['min']} {unit}",
                    "status": "Too Low",
                    "severity": "High" if val < rules['min'] * 0.8 else "Moderate",
                    "issue": f"Low {param} causes pipe acidity, metal corrosion, and leaching."
                })
            elif 'max' in rules and val > rules['max']:
                penalty = min(10.0, (val - rules['max']) / (rules['max'] + 1e-5) * 10.0)
                param_risk_penalties += penalty
                violations.append({
                    "parameter": param,
                    "value": round(float(val), 2),
                    "threshold": f"<= {rules['max']} {unit}",
                    "status": "Too High",
                    "severity": "Critical" if val > rules['max'] * 1.5 else "High",
                    "issue": f"Excessive {param} exceeds WHO safe limits, risking toxicity or illness."
                })

        param_risk_score = min(100.0, (param_risk_penalties / (max_possible_penalty * 0.4)) * 100.0)
        model_predictions = self.predict_potability(feature_dict)
        ensemble_prob = model_predictions.get('Ensemble', 0.5)
        ai_risk_score = (1.0 - ensemble_prob) * 100.0

        total_risk_score = min(100.0, max(0.0, 0.4 * param_risk_score + 0.6 * ai_risk_score))

        if total_risk_score <= 25:
            risk_level = "Low Risk (Potable / Safe)"
            badge_color = "green"
        elif total_risk_score <= 50:
            risk_level = "Moderate Risk (Requires Monitoring)"
            badge_color = "yellow"
        elif total_risk_score <= 75:
            risk_level = "High Risk (Unsafe / Requires Filtration)"
            badge_color = "orange"
        else:
            risk_level = "Critical Environmental Hazard (Toxic / Non-Potable)"
            badge_color = "red"

        remediations = []
        if any(v['parameter'] == 'ph' for v in violations):
            remediations.append("Apply pH Neutralization / Soda Ash injection to balance water acidity/alkalinity.")
        if any(v['parameter'] in ['Solids', 'Sulfate', 'Hardness', 'Conductivity'] for v in violations):
            remediations.append("Install Reverse Osmosis (RO) or Ion-Exchange Water Softener system.")
        if any(v['parameter'] in ['Trihalomethanes', 'Organic_carbon', 'Chloramines'] for v in violations):
            remediations.append("Deploy Granular Activated Carbon (GAC) filtration to eliminate organic pollutants and THMs.")
        if any(v['parameter'] == 'Turbidity' for v in violations):
            remediations.append("Use Multi-stage Sediment Filtration followed by UV Disinfection or Microfiltration.")

        if not remediations and total_risk_score <= 25:
            remediations.append("Water sample complies with WHO drinking water standards. No treatment required.")

        return {
            "risk_score": round(float(total_risk_score), 1),
            "risk_level": risk_level,
            "badge_color": badge_color,
            "potability_prediction": "Potable (Safe)" if ensemble_prob >= 0.5 else "Non-Potable (Unsafe)",
            "ensemble_confidence": round(float(ensemble_prob if ensemble_prob >= 0.5 else (1 - ensemble_prob)), 4),
            "model_probabilities": {k: round(float(v), 4) for k, v in model_predictions.items()},
            "violations": violations,
            "remediation_steps": remediations
        }

if __name__ == "__main__":
    agent = WaterQualityAgent()
    sample = {
        "ph": 7.2, "Hardness": 196.0, "Solids": 22000.0, "Chloramines": 7.1,
        "Sulfate": 333.0, "Conductivity": 426.0, "Organic_carbon": 14.2,
        "Trihalomethanes": 66.4, "Turbidity": 3.9
    }
    print(agent.evaluate_risk(sample))
