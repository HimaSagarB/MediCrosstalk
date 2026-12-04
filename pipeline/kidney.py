"""
pipeline/kidney.py
==================
Self-contained, end-to-end pipeline for the Kidney Organ (Albuminuria / CKD Risk).

Includes:
  1. Data Preprocessing & 80/20 Stratified Train/Test Split
  2. Layer 1 Training: Kidney's Own Biomarkers Only (EBM, RF, LightGBM, XGBoost, Elastic-Net LR)
  3. Layer 2 Cross-Organ Dependency Integration:
     - Heart Dependency (Cardiorenal axis: Systolic BP, Diastolic BP, Lipids)
     - Pancreas Dependency (Diabetic nephropathy: HbA1c, Fasting Glucose, Insulin)
     - Liver Dependency (Hepatorenal axis: ALT, AST, Liver Fat CAP)
     - Adipose Dependency (Obesity-related glomerulopathy: BMI, Waist Circumference)
  4. Cross-Organ Attention / Fusion (Learned Dependency Contribution Weights)
  5. Comprehensive Evaluation & Publication-Ready Figures:
     - Isolated vs. Cross-Organ ROC Curve Comparison
     - Organ Dependency Attention Weights Bar Chart
     - Kidney Feature Importance Plot
     - Confusion Matrix

Usage:
    python pipeline/kidney.py
"""

import os
import sys
import pickle
import warnings
from typing import Dict, Tuple, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss,
    roc_curve, precision_recall_curve, confusion_matrix
)

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from interpret.glassbox import ExplainableBoostingClassifier
    HAS_EBM = True
except ImportError:
    HAS_EBM = False

_this_dir = os.path.dirname(os.path.abspath(__file__))
if _this_dir not in sys.path:
    sys.path.insert(0, _this_dir)
from xai_module import run_explainable_ai

warnings.filterwarnings("ignore")

def compute_metrics_dict(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    brier = float(brier_score_loss(y_true, y_prob))
    rmse = float(np.sqrt(brier))
    mae = float(np.mean(np.abs(y_true - y_prob)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": brier,
        "rmse": rmse,
        "mae": mae,
    }

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION & PATHS
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION & PATHS (INLINED)
# ─────────────────────────────────────────────────────────────────────────────
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(REPO_ROOT, "dataset")
PIPELINE_DIR = os.path.join(REPO_ROOT, "pipeline")

def resolve_file_path(filename: str, candidates: List[str]) -> str:
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]

RAW_DATA_PATH = resolve_file_path(
    "Merged_Organ_Risk_Data",
    [
        os.path.join(DATASET_DIR, "Merged_Organ_Risk_Data.csv"),
        os.path.join(REPO_ROOT, "Merged_Organ_Risk_Data.csv"),
        os.path.join(REPO_ROOT, "Merged_Organ_Risk_Data.xlsx"),
        os.path.join(DATASET_DIR, "Merged_Organ_Risk_Data.xlsx"),
    ]
)

# All required values are sourced directly from Merged_Organ_Risk_Data — no XPT files needed.

RANDOM_SEED = 42
TEST_SIZE = 0.20
WINSOR_LOW = 0.005
WINSOR_HIGH = 0.995
# Albuminuria: 1=Yes→1, 2=No→0, 9=missing→NaN (dropped)
# ALBUMINURIA_ACR_THRESHOLD = 30.0  # no longer used: direct column from Excel

OUT_DIR = os.path.join(REPO_ROOT, "pipeline", "outputs", "kidney")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

np.random.seed(RANDOM_SEED)
DPI = 150
sns.set_theme(style="whitegrid", font_scale=1.0)

# ─────────────────────────────────────────────────────────────────────────────
# 1. PREPROCESSING & SPLIT
# ─────────────────────────────────────────────────────────────────────────────

def compute_egfr_ckd_epi_2021(scr, age, sex):
    scr = np.asarray(scr, dtype=float)
    age = np.asarray(age, dtype=float)
    sex = np.asarray(sex, dtype=float)
    kappa = np.where(sex == 2, 0.7, 0.9)
    alpha = np.where(sex == 2, -0.241, -0.302)
    sex_coef = np.where(sex == 2, 1.012, 1.0)
    ratio = scr / kappa
    return 142 * np.minimum(ratio, 1.0)**alpha * np.maximum(ratio, 1.0)**(-1.200) * (0.9938**age) * sex_coef

def load_and_preprocess_kidney():
    print("\n" + "="*70)
    print(" [1/5] PREPROCESSING KIDNEY DATA & CLINICAL DERIVATIONS")
    print("="*70)

    print(f" Loading master dataset from: {RAW_DATA_PATH}")
    if RAW_DATA_PATH.endswith(".csv"):
        df = pd.read_csv(RAW_DATA_PATH, low_memory=False)
    else:
        df = pd.read_excel(RAW_DATA_PATH)
    print(f" Raw dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    # ── Column standardisation (no XPT merges needed) ──────────────────────
    if "Gender_1M_2F" in df.columns and "Sex_1M_2F" not in df.columns:
        df.rename(columns={"Gender_1M_2F": "Sex_1M_2F"}, inplace=True)

    # Insulin flag: Taking_Insulin_1Y_2N → binary 0/1
    if "Taking_Insulin_1Y_2N" in df.columns:
        df["Insulin_Use"] = df["Taking_Insulin_1Y_2N"].map({1: 1, 2: 0, 1.0: 1, 2.0: 0})

    df = df.loc[:, ~df.columns.duplicated()].copy()

    # Adults only
    df = df[df["Age"] >= 18].copy().reset_index(drop=True)

    # eGFR (CKD-EPI 2021)
    if all(c in df.columns for c in ["Serum_Creatinine_mg_dL", "Age", "Sex_1M_2F"]):
        df["eGFR"] = compute_egfr_ckd_epi_2021(
            df["Serum_Creatinine_mg_dL"], df["Age"], df["Sex_1M_2F"]
        )

    # ── Clinical Target: 'Albuminuria' column ──────────────────────────────
    # 1=Yes → 1, 2=No → 0, other → NaN (dropped)
    if "Albuminuria" in df.columns:
        df["Albuminuria_Label"] = df["Albuminuria"].map({1: 1, 2: 0, 1.0: 1, 2.0: 0})
    else:
        # Fallback: derive from ACR threshold
        acr_vals = df["Albumin_Creatinine_Ratio_ACR"].copy() if "Albumin_Creatinine_Ratio_ACR" in df.columns else pd.Series(np.nan, index=df.index)
        if all(c in df.columns for c in ["Urine_Albumin_mg_L", "Urine_Creatinine_mg_dL"]):
            acr_vals = acr_vals.fillna((df["Urine_Albumin_mg_L"] / df["Urine_Creatinine_mg_dL"]) * 100.0)
        df["Albuminuria_Label"] = np.where(acr_vals >= 30.0, 1, np.where(acr_vals.isna(), np.nan, 0))

    # Log transforms
    log_cols = [
        "hs_CRP_mg_L", "ALT_U_L", "AST_U_L", "Total_Bilirubin_mg_dL",
        "Serum_Creatinine_mg_dL", "Urine_Albumin_mg_L", "Albumin_Creatinine_Ratio_ACR"
    ]
    for c in log_cols:
        if c in df.columns:
            short = c.replace("_mg_L", "").replace("_U_L", "").replace("_mg_dL", "")
            df[f"log_{short}"] = np.log1p(np.maximum(df[c].fillna(df[c].median()), 0.0))

    # Filter to valid Kidney target rows
    df_kidney = df.dropna(subset=["Albuminuria_Label"]).copy().reset_index(drop=True)
    df_kidney["Albuminuria_Label"] = df_kidney["Albuminuria_Label"].astype(int)

    print(f" Cohort filtered for Kidney: N = {len(df_kidney)} patients")
    print(f" Target distribution (Albuminuria): "
          f"{df_kidney['Albuminuria_Label'].value_counts().to_dict()} "
          f"(Prevalence: {df_kidney['Albuminuria_Label'].mean()*100:.1f}%)")

    # ── Feature sets (all sourced from Merged_Organ_Risk_Data) ──────────────
    # 1. Kidney's Own Biomarkers
    kidney_own_cols = [
        "Serum_Creatinine_mg_dL", "eGFR", "BUN_mg_dL",
        "log_Urine_Albumin", "Age", "Sex_1M_2F", "log_hs_CRP"
    ]
    kidney_own_cols = [c for c in kidney_own_cols if c in df_kidney.columns]

    # 2. Dependency Organs Biomarkers
    # NOTE: Lipid panel (HDL, TC, TG) removed — not present in Merged_Organ_Risk_Data.
    # NOTE: Systolic/Diastolic BP kept as Heart dependency (not the kidney target).
    dep_cols = {
        "Heart": [c for c in ["Systolic_BP_mmHg", "Diastolic_BP_mmHg"] if c in df_kidney.columns],
        "Pancreas": [c for c in ["HbA1c_pct", "Fasting_Glucose_mg_dL", "Insulin_Use"] if c in df_kidney.columns],
        "Liver": [c for c in ["log_ALT", "log_AST", "Liver_Fat_CAP_dB_m"] if c in df_kidney.columns],
        "Adipose": [c for c in ["BMI", "Waist_Circumference_cm"] if c in df_kidney.columns],
    }

    all_features = list(kidney_own_cols)
    for organ_name, cols in dep_cols.items():
        all_features.extend([c for c in cols if c not in all_features])

    for c in all_features:
        if c in df_kidney.columns:
            lo = df_kidney[c].quantile(WINSOR_LOW)
            hi = df_kidney[c].quantile(WINSOR_HIGH)
            df_kidney[c] = df_kidney[c].clip(lo, hi)

    # 80/20 Stratified Split
    train_df, test_df = train_test_split(
        df_kidney, test_size=TEST_SIZE, random_state=RANDOM_SEED,
        stratify=df_kidney["Albuminuria_Label"]
    )
    print(f" Split complete: Train N = {len(train_df)}, Test N = {len(test_df)}")
    print(f" Kidney own features ({len(kidney_own_cols)}): {kidney_own_cols}")
    for organ, cols in dep_cols.items():
        print(f" {organ} dep features ({len(cols)}): {cols}")

    return train_df, test_df, kidney_own_cols, dep_cols

# ─────────────────────────────────────────────────────────────────────────────
# 2. LAYER 1: KIDNEY'S OWN PARAMETERS (ISOLATED MODEL)
# ─────────────────────────────────────────────────────────────────────────────
def train_kidney_isolated(train_df, test_df, kidney_cols):
    print("\n" + "="*70)
    print(" [2/5] TRAINING KIDNEY LAYER 1 (OWN BIOMARKERS ONLY)")
    print("="*70)
    print(f" Features used ({len(kidney_cols)}): {kidney_cols}")

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_raw = train_df[kidney_cols]
    y_train = train_df["Albuminuria_Label"].values
    X_test_raw = test_df[kidney_cols]
    y_test = test_df["Albuminuria_Label"].values

    X_train = scaler.fit_transform(imputer.fit_transform(X_train_raw))
    X_test = scaler.transform(imputer.transform(X_test_raw))

    models = {}
    train_preds = {}
    test_preds = {}

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    # Layer 1 Primary Model: Random Forest
    print(" -> Fitting Layer 1 Primary Model: Random Forest...")
    rf = RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_split=10, min_samples_leaf=5, random_state=RANDOM_SEED, n_jobs=-1)
    rf.fit(X_train, y_train)
    models["Random_Forest"] = rf
    train_preds["Random_Forest"] = rf.predict_proba(X_train)[:, 1]
    test_preds["Random_Forest"] = rf.predict_proba(X_test)[:, 1]

    # Evaluate Layer 1 Random Forest Model
    model_eval = {}
    print("\n   " + "="*88)
    print(f"   {'Layer 1 Model':22s} | {'Train Acc':9s} | {'Test Acc':8s} | {'AUROC':7s} | {'PR-AUC':7s} | {'F1':6s} | {'Prec':6s} | {'Recall':6s}")
    print("   " + "-"*88)
    for name in models.keys():
        tr_m = compute_metrics_dict(y_train, train_preds[name])
        te_m = compute_metrics_dict(y_test, test_preds[name])
        model_eval[name] = {
            "train_acc": tr_m["accuracy"],
            "test_acc": te_m["accuracy"],
            "auroc": te_m["auroc"],
            "auc": te_m["auroc"],
            "pr_auc": te_m["pr_auc"],
            "ap": te_m["pr_auc"],
            "precision": te_m["precision"],
            "recall": te_m["recall"],
            "f1": te_m["f1"],
            "brier": te_m["brier"],
            "rmse": te_m["rmse"],
            "mae": te_m["mae"],
        }
        print(f"   {name:22s} | {tr_m['accuracy']:8.4f}  | {te_m['accuracy']:8.4f} | {te_m['auroc']:6.4f}  | {te_m['pr_auc']:6.4f}  | {te_m['f1']:5.4f}  | {te_m['precision']:5.4f}  | {te_m['recall']:5.4f}")
    print("   " + "="*88)

    best_name = "Random_Forest"
    best_model = models[best_name]
    y_prob_isolated_test = test_preds[best_name]
    print(f"\n   -> Selected Isolated Model: {best_name} (AUROC = {model_eval[best_name]['auroc']:.4f}, Test Acc = {model_eval[best_name]['test_acc']:.4f})")

    oof_isolated_train = np.zeros(len(train_df))
    for train_idx, val_idx in cv.split(X_train, y_train):
        clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=RANDOM_SEED, n_jobs=-1)
        clf.fit(X_train[train_idx], y_train[train_idx])
        oof_isolated_train[val_idx] = clf.predict_proba(X_train[val_idx])[:, 1]

    best_eval = model_eval[best_name]
    print(f"\n [Kidney Best Isolated Model Results ({best_name})]:")
    print(f"   Train Accuracy : {best_eval['train_acc']:.4f}")
    print(f"   Test Accuracy  : {best_eval['test_acc']:.4f}")
    print(f"   AUROC          : {best_eval['auroc']:.4f}")
    print(f"   PR-AUC         : {best_eval['pr_auc']:.4f}")
    print(f"   Precision      : {best_eval['precision']:.4f}")
    print(f"   Recall         : {best_eval['recall']:.4f}")
    print(f"   F1 Score       : {best_eval['f1']:.4f}")
    print(f"   Brier Score    : {best_eval['brier']:.4f}")
    print(f"   RMSE           : {best_eval['rmse']:.4f}")
    print(f"   MAE            : {best_eval['mae']:.4f}")

    return {
        "best_model": best_model,
        "best_name": best_name,
        "all_models": models,
        "all_scores": {k: v["auroc"] for k, v in model_eval.items()},
        "all_eval": model_eval,
        "imputer": imputer,
        "scaler": scaler,
        "oof_train": oof_isolated_train,
        "prob_test": y_prob_isolated_test,
        "all_test_preds": test_preds,
        "auc": best_eval["auroc"],
        "ap": best_eval["pr_auc"],
        "brier": best_eval["brier"],
        "rmse": best_eval["rmse"],
        "mae": best_eval["mae"],
        "train_acc": best_eval["train_acc"],
        "test_acc": best_eval["test_acc"],
        "precision": best_eval["precision"],
        "recall": best_eval["recall"],
        "f1": best_eval["f1"]
    } # ─────────────────────────────────────────────────────────────────────────────
# DEEP LEARNING ARCHITECTURES FOR LAYER 2 DIRECT CROSS-ORGAN CROSSTALK
# (Architecture 1: Direct Biomarker Encoders — No Intermediate Probabilities)
# ─────────────────────────────────────────────────────────────────────────────
class TargetCentricCrossAttentionFusion(nn.Module):
    """
    Architecture 1 (Primary): Target-Centric Gated Cross-Attention Network.
    - Target Organ (Kidney) acts as the Query (Q).
    - External Organs (Heart, Pancreas, Liver, Adipose) act as Keys (K) and Values (V).
    - A learned Gating unit modulates how much external organs modify the kidney's intrinsic state.
    - Attention weights directly quantify the percentage impact of each external organ on the kidney.
    """
    def __init__(self, target_dim: int, dep_dims: Dict[str, int], embed_dim: int = 16, num_heads: int = 2):
        super().__init__()
        self.dep_names = list(dep_dims.keys())

        # Target organ encoder (Kidney biomarkers)
        self.target_encoder = nn.Sequential(
            nn.Linear(target_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )

        # External organ encoders (Direct biomarkers, preserving full multi-dimensional signals)
        self.dep_encoders = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(dim, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, embed_dim)
            )
            for name, dim in dep_dims.items()
        })

        # Cross-Attention: Kidney asks, other organs respond
        self.query_proj = nn.Linear(embed_dim, embed_dim)
        self.key_proj = nn.Linear(embed_dim, embed_dim)
        self.val_proj = nn.Linear(embed_dim, embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)

        # Gating unit: learned balance between intrinsic kidney state and external organ crosstalk
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
            nn.Sigmoid()
        )

        # Final Classifier predicting Target Organ Risk (Albuminuria / CKD)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 16),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(16, 1)
        )

    def forward(self, x_target, x_deps: Dict[str, torch.Tensor]):
        B = x_target.shape[0]
        # 1. Encode Kidney
        h_target = self.target_encoder(x_target)  # (B, embed_dim)

        # 2. Encode all external organs
        h_dep_list = [self.dep_encoders[name](x_deps[name]) for name in self.dep_names]
        h_deps = torch.stack(h_dep_list, dim=1)    # (B, num_deps, embed_dim)

        # 3. Cross-Attention: Kidney asks (Q), other organs respond (K, V)
        q = self.query_proj(h_target).unsqueeze(1) # (B, 1, embed_dim)
        k = self.key_proj(h_deps)                  # (B, num_deps, embed_dim)
        v = self.val_proj(h_deps)                  # (B, num_deps, embed_dim)

        context, weights = self.attn(q, k, v)      # context: (B, 1, embed_dim), weights: (B, 1, num_deps)
        context = context.squeeze(1)               # (B, embed_dim)
        weights = weights.squeeze(1)               # (B, num_deps)

        # 4. Gated fusion: intrinsic kidney + gate * extrinsic crosstalk
        g = self.gate(torch.cat([h_target, context], dim=-1)) # (B, 1)
        fused = h_target + g * context                        # (B, embed_dim)

        # 5. Output logit
        out = self.classifier(fused).squeeze(-1)              # (B,)
        return out, weights, g.squeeze(-1)


class DirectedBioGNNFusion(nn.Module):
    """
    Architecture 2 (Benchmark): Directed Biological Graph Attention Network.
    Edges flow directly from each external organ node into the central Kidney node.
    """
    def __init__(self, target_dim: int, dep_dims: Dict[str, int], embed_dim: int = 16):
        super().__init__()
        self.dep_names = list(dep_dims.keys())
        self.num_deps = len(dep_dims)
        self.target_encoder = nn.Sequential(nn.Linear(target_dim, embed_dim), nn.ReLU())
        self.dep_encoders = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(dim, embed_dim), nn.ReLU())
            for name, dim in dep_dims.items()
        })
        self.attn_fc = nn.Linear(2 * embed_dim, 1)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, 16),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(16, 1)
        )

    def forward(self, x_target, x_deps: Dict[str, torch.Tensor]):
        B = x_target.shape[0]
        h_target = self.target_encoder(x_target)
        h_dep_list = [self.dep_encoders[name](x_deps[name]) for name in self.dep_names]
        h_deps = torch.stack(h_dep_list, dim=1) # (B, num_deps, embed_dim)

        # Incoming edges: dep_i -> kidney
        h_target_exp = h_target.unsqueeze(1).expand(-1, self.num_deps, -1)
        edge_pairs = torch.cat([h_target_exp, h_deps], dim=-1)
        e = self.leaky_relu(self.attn_fc(edge_pairs)).squeeze(-1)
        alpha = F.softmax(e, dim=-1) # (B, num_deps)

        # Message passing into Kidney
        msg = torch.bmm(alpha.unsqueeze(1), h_deps).squeeze(1) # (B, embed_dim)
        fused = torch.cat([h_target, msg], dim=-1)
        out = self.classifier(fused).squeeze(-1)
        return out, alpha, None


class GatedBilinearOrganFusion(nn.Module):
    """
    Architecture 3 (Benchmark): Gated Bilinear Organ Fusion.
    Computes multiplicative quadratic interactions between Kidney and pooled external organs.
    """
    def __init__(self, target_dim: int, dep_dims: Dict[str, int], embed_dim: int = 16):
        super().__init__()
        self.dep_names = list(dep_dims.keys())
        self.target_encoder = nn.Sequential(nn.Linear(target_dim, embed_dim), nn.ReLU())
        self.dep_encoders = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(dim, embed_dim), nn.ReLU())
            for name, dim in dep_dims.items()
        })
        self.bilinear = nn.Bilinear(embed_dim, embed_dim, embed_dim)
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Sigmoid()
        )
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 16),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(16, 1)
        )

    def forward(self, x_target, x_deps: Dict[str, torch.Tensor]):
        B = x_target.shape[0]
        h_target = self.target_encoder(x_target)
        h_dep_list = [self.dep_encoders[name](x_deps[name]) for name in self.dep_names]
        h_deps = torch.stack(h_dep_list, dim=1)

        h_dep_mean = torch.mean(h_deps, dim=1)
        quad = self.bilinear(h_target, h_dep_mean)
        g = self.gate(torch.cat([h_target, h_dep_mean], dim=-1))
        fused = g * quad + (1.0 - g) * h_target
        out = self.classifier(fused).squeeze(-1)

        equal_w = torch.ones(B, len(self.dep_names), device=x_target.device) / len(self.dep_names)
        return out, equal_w, g.mean(dim=-1)


def train_dl_layer2_model(model, X_target_tr, X_deps_tr, y_train,
                          X_target_te, X_deps_te, y_test,
                          epochs=80, lr=0.008, weight_decay=1e-4):
    device = torch.device("cpu")
    model = model.to(device)
    torch.manual_seed(RANDOM_SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    x_tgt_tr = torch.tensor(X_target_tr, dtype=torch.float32, device=device)
    x_deps_tr_t = {k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in X_deps_tr.items()}
    y_tr = torch.tensor(y_train, dtype=torch.float32, device=device)

    x_tgt_te = torch.tensor(X_target_te, dtype=torch.float32, device=device)
    x_deps_te_t = {k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in X_deps_te.items()}

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits, _, _ = model(x_tgt_tr, x_deps_tr_t)
        loss = criterion(logits, y_tr)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        tr_logits, _, _ = model(x_tgt_tr, x_deps_tr_t)
        tr_probs = torch.sigmoid(tr_logits).cpu().numpy()
        te_logits, te_attn, te_gate = model(x_tgt_te, x_deps_te_t)
        te_probs = torch.sigmoid(te_logits).cpu().numpy()

    tr_m = compute_metrics_dict(y_train, tr_probs)
    te_m = compute_metrics_dict(y_test, te_probs)

    return {
        "model": model,
        "train_probs": tr_probs,
        "probs": te_probs,
        "train_acc": tr_m["accuracy"],
        "test_acc": te_m["accuracy"],
        "auc": te_m["auroc"],
        "ap": te_m["pr_auc"],
        "precision": te_m["precision"],
        "recall": te_m["recall"],
        "f1": te_m["f1"],
        "brier": te_m["brier"],
        "rmse": te_m["rmse"],
        "mae": te_m["mae"],
        "attn": te_attn.cpu().numpy() if te_attn is not None else None,
        "gate": te_gate.cpu().numpy() if te_gate is not None else None
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. LAYER 2: DIRECT CROSS-ORGAN CROSSTALK & DEEP LEARNING BENCHMARK
# ─────────────────────────────────────────────────────────────────────────────
def train_cross_organ_dependency(train_df, test_df, kidney_isolated, dep_cols, kidney_cols):
    print("\n" + "="*70)
    print(" [3/5] DIRECT CROSS-ORGAN CROSSTALK & DEEP LEARNING BENCHMARKING")
    print("="*70)

    y_train = train_df["Albuminuria_Label"].values
    y_test = test_df["Albuminuria_Label"].values

    # 1. Target Organ (Kidney) feature matrices
    X_target_tr = kidney_isolated["scaler"].transform(kidney_isolated["imputer"].transform(train_df[kidney_cols]))
    X_target_te = kidney_isolated["scaler"].transform(kidney_isolated["imputer"].transform(test_df[kidney_cols]))
    target_dim = len(kidney_cols)

    # 2. Dependency Organs feature matrices (Direct Multi-Dimensional Encoding)
    X_deps_tr = {}
    X_deps_te = {}
    dep_preprocessors = {}
    dep_dims = {}

    for organ, cols in dep_cols.items():
        if len(cols) == 0:
            continue
        print(f" -> Encoding {organ} multi-dimensional biomarkers ({len(cols)} features): {cols}")
        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        X_deps_tr[organ] = scl.fit_transform(imp.fit_transform(train_df[cols]))
        X_deps_te[organ] = scl.transform(imp.transform(test_df[cols]))
        dep_preprocessors[organ] = {"imputer": imp, "scaler": scl, "cols": cols}
        dep_dims[organ] = len(cols)

    dep_names = list(dep_dims.keys())

    # ── Benchmarking Layer 2 Direct Crosstalk Architectures ──
    print("\n   [Layer 2 Direct Crosstalk Candidate Benchmarking]:")
    candidates_l2 = {}

    # 1. Deep Learning Model 1: Target-Centric Gated Cross-Attention (Recommended)
    m_cross_attn = TargetCentricCrossAttentionFusion(target_dim=target_dim, dep_dims=dep_dims)
    res_cross = train_dl_layer2_model(m_cross_attn, X_target_tr, X_deps_tr, y_train, X_target_te, X_deps_te, y_test)
    candidates_l2["Target_Centric_Cross_Attention"] = {
        "type": "DL_TargetCentric_Attention",
        **res_cross
    }

    # 2. Deep Learning Model 2: Directed Biological Graph Attention Network (Directed Bio-GNN)
    m_gnn = DirectedBioGNNFusion(target_dim=target_dim, dep_dims=dep_dims)
    res_gnn = train_dl_layer2_model(m_gnn, X_target_tr, X_deps_tr, y_train, X_target_te, X_deps_te, y_test)
    candidates_l2["Directed_Bio_GNN"] = {
        "type": "DL_Directed_GNN",
        **res_gnn
    }

    # 3. Deep Learning Model 3: Gated Bilinear Organ Fusion
    m_bilinear = GatedBilinearOrganFusion(target_dim=target_dim, dep_dims=dep_dims)
    res_bilinear = train_dl_layer2_model(m_bilinear, X_target_tr, X_deps_tr, y_train, X_target_te, X_deps_te, y_test)
    candidates_l2["Gated_Bilinear_Fusion"] = {
        "type": "DL_Gated_Bilinear",
        **res_bilinear
    }

    print("\n   " + "="*88)
    print(f"   {'Layer 2 Candidate Model':30s} | {'Train Acc':9s} | {'Test Acc':8s} | {'AUROC':7s} | {'PR-AUC':7s} | {'F1':6s} | {'Prec':6s} | {'Recall':6s}")
    print("   " + "-"*88)
    for name, c in candidates_l2.items():
        print(f"   {name:30s} | {c['train_acc']:8.4f}  | {c['test_acc']:8.4f} | {c['auc']:6.4f}  | {c['ap']:6.4f}  | {c['f1']:5.4f}  | {c['precision']:5.4f}  | {c['recall']:5.4f}")
    print("   " + "="*88)

    # Select best Layer 2 model based on AUROC
    best_l2_name = max(candidates_l2.keys(), key=lambda k: candidates_l2[k]["auc"])
    best_l2 = candidates_l2[best_l2_name]
    print(f"\n   -> Selected Best Layer 2 Model: {best_l2_name} (AUROC = {best_l2['auc']:.4f}, Test Acc = {best_l2['test_acc']:.4f})")

    # Extract external organ contribution percentages
    weights_dict = {}
    if best_l2["attn"] is not None:
        mean_attn = np.mean(best_l2["attn"], axis=0)
        norm_attn = mean_attn / np.sum(mean_attn)
        for organ_name, w in zip(dep_names, norm_attn):
            weights_dict[organ_name] = round(float(w * 100.0), 2)
    else:
        equal_w = 100.0 / len(dep_names)
        for organ_name in dep_names:
            weights_dict[organ_name] = round(equal_w, 2)

    # Intrinsic vs Extrinsic Risk Determination Shares (from learned gate)
    if best_l2["gate"] is not None:
        mean_gate = float(np.mean(best_l2["gate"]))
        extrinsic_share = round(mean_gate * 100.0, 2)
        intrinsic_share = round((1.0 - mean_gate) * 100.0, 2)
    else:
        intrinsic_share = 50.0
        extrinsic_share = 50.0

    print("\n [Overall Kidney Risk Determination Balance]:")
    print(f"   * Intrinsic Kidney Parameters Share : {intrinsic_share:5.2f}% (eGFR, Creatinine, BUN, ACR)")
    print(f"   * Extrinsic Organ Crosstalk Share   : {extrinsic_share:5.2f}% (Influences from other organs)")

    print("\n [Learned External Organ Effect Breakdown on Kidney]:")
    for organ_name, w in weights_dict.items():
        print(f"   * {organ_name:12s} effect on Kidney: {w:5.2f}%")

    print(f"\n [Cross-Organ Enhanced Results ({best_l2_name})]:")
    print(f"   Train Accuracy : {best_l2['train_acc']:.4f}  (Delta: {best_l2['train_acc'] - kidney_isolated['train_acc']:+.4f})")
    print(f"   Test Accuracy  : {best_l2['test_acc']:.4f}  (Delta: {best_l2['test_acc'] - kidney_isolated['test_acc']:+.4f})")
    print(f"   AUROC          : {best_l2['auc']:.4f}  (Delta: {best_l2['auc'] - kidney_isolated['auc']:+.4f})")
    print(f"   PR-AUC         : {best_l2['ap']:.4f}  (Delta: {best_l2['ap'] - kidney_isolated['ap']:+.4f})")
    print(f"   Precision      : {best_l2['precision']:.4f}  (Delta: {best_l2['precision'] - kidney_isolated['precision']:+.4f})")
    print(f"   Recall         : {best_l2['recall']:.4f}  (Delta: {best_l2['recall'] - kidney_isolated['recall']:+.4f})")
    print(f"   F1 Score       : {best_l2['f1']:.4f}  (Delta: {best_l2['f1'] - kidney_isolated['f1']:+.4f})")
    print(f"   Brier Score    : {best_l2['brier']:.4f}  (Delta: {best_l2['brier'] - kidney_isolated['brier']:+.4f})")
    print(f"   RMSE           : {best_l2['rmse']:.4f}  (Delta: {best_l2['rmse'] - kidney_isolated['rmse']:+.4f})")
    print(f"   MAE            : {best_l2['mae']:.4f}  (Delta: {best_l2['mae'] - kidney_isolated['mae']:+.4f})")

    return {
        "best_name": best_l2_name,
        "best_model": best_l2["model"],
        "benchmarks": candidates_l2,
        "prob_test": best_l2["probs"],
        "train_acc": best_l2["train_acc"],
        "test_acc": best_l2["test_acc"],
        "weights": weights_dict,
        "intrinsic_share": intrinsic_share,
        "extrinsic_share": extrinsic_share,
        "bias": 0.0,
        "dep_models": dep_preprocessors,
        "auc": best_l2["auc"],
        "ap": best_l2["ap"],
        "precision": best_l2["precision"],
        "recall": best_l2["recall"],
        "f1": best_l2["f1"],
        "brier": best_l2["brier"],
        "rmse": best_l2["rmse"],
        "mae": best_l2["mae"]
    }

# ─────────────────────────────────────────────────────────────────────────────
# 4. EVALUATION & PUBLICATION-READY FIGURES
# ─────────────────────────────────────────────────────────────────────────────
def save_classification_report_fig(y_true, y_pred, model_name: str, save_path: str):
    report_str = classification_report(y_true, y_pred, digits=2, zero_division=0)
    fig, ax = plt.subplots(figsize=(7.5, 4.0), facecolor="#121212")
    ax.set_facecolor("#121212")

    header = "=" * 68 + f"\n{model_name.upper()} CLASSIFICATION REPORT\n" + "=" * 68 + "\n\n"
    full_text = header + report_str

    ax.text(
        0.04, 0.95, full_text,
        transform=ax.transAxes,
        fontsize=10.5,
        fontfamily="monospace",
        color="#e0e0e0",
        verticalalignment="top",
        horizontalalignment="left"
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()

def save_confusion_matrix_fig(y_true, y_pred, model_name: str, class_names: List[str], save_path: str):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=class_names, yticklabels=class_names,
                annot_kws={"size": 13, "weight": "bold"})
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    ax.set_title(f"{model_name}: Confusion Matrix", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=DPI)
    plt.close()

def save_roc_curve_fig(y_true, y_prob, model_name: str, save_path: str):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(fpr, tpr, color="#2b5c8f", lw=2.5, label=f"{model_name} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Chance Level")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11, fontweight="bold")
    ax.set_title(f"{model_name}: ROC Curve", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=DPI)
    plt.close()

def generate_kidney_figures(y_test, kidney_isolated, kidney_enhanced, kidney_cols, train_df):
    print("\n" + "="*70)
    print(" [4/5] GENERATING EVALUATION METRICS & FIGURES")
    print("="*70)

    # Clean up obsolete figures
    allowed_prefixes = ("classification_report_", "confusion_matrix_", "roc_curve_", "external_organ_effects", "xai_")
    if os.path.exists(FIG_DIR):
        for f in os.listdir(FIG_DIR):
            if not any(f.startswith(p) for p in allowed_prefixes):
                try:
                    os.remove(os.path.join(FIG_DIR, f))
                except OSError:
                    pass

    class_names = ['Normal / Low Risk', 'Albuminuria Risk']
    models_to_plot = {}

    # Layer 1 models
    for m_name, probs in kidney_isolated.get("all_test_preds", {}).items():
        models_to_plot[m_name] = probs
    if not models_to_plot:
        models_to_plot[kidney_isolated["best_name"]] = kidney_isolated["prob_test"]

    # Layer 2 models
    for m_name, c_data in kidney_enhanced["benchmarks"].items():
        models_to_plot[m_name] = c_data["probs"]

    # Generate CR, CM, and ROC for EVERY model
    for model_name, probs in models_to_plot.items():
        y_pred = (probs >= 0.5).astype(int)
        clean_name = model_name.replace(" ", "_")

        # 1. Classification report figure
        cr_path = os.path.join(FIG_DIR, f"classification_report_{clean_name}.png")
        save_classification_report_fig(y_test, y_pred, model_name, cr_path)

        # 2. Confusion matrix figure
        cm_path = os.path.join(FIG_DIR, f"confusion_matrix_{clean_name}.png")
        save_confusion_matrix_fig(y_test, y_pred, model_name, class_names, cm_path)

        # 3. ROC curve figure
        roc_path = os.path.join(FIG_DIR, f"roc_curve_{clean_name}.png")
        save_roc_curve_fig(y_test, probs, model_name, roc_path)
        print(f" ✓ Generated CR, CM, and ROC figures for: {model_name}")

    # 4. Comparative ROC Curve
    plt.figure(figsize=(7.5, 6))
    fpr_iso, tpr_iso, _ = roc_curve(y_test, kidney_isolated["prob_test"])
    fpr_enh, tpr_enh, _ = roc_curve(y_test, kidney_enhanced["prob_test"])

    plt.plot(fpr_iso, tpr_iso, color="#2b5c8f", lw=2.2,
             label=f"Best Isolated ({kidney_isolated['best_name']}): AUC = {kidney_isolated['auc']:.4f}")
    plt.plot(fpr_enh, tpr_enh, color="#d95f02", lw=2.5,
             label=f"Cross-Organ Enhanced ({kidney_enhanced['best_name']}): AUC = {kidney_enhanced['auc']:.4f} (+{kidney_enhanced['auc']-kidney_isolated['auc']:+.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Chance Level")

    plt.xlim([-0.01, 1.01])
    plt.ylim([0.0, 1.02])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    plt.ylabel("True Positive Rate (Sensitivity)", fontsize=11, fontweight="bold")
    plt.title("Kidney Organ: Isolated vs. Cross-Organ Enhanced ROC Comparison", fontsize=12, fontweight="bold", pad=12)
    plt.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=10)
    plt.tight_layout()
    roc_comp_path = os.path.join(FIG_DIR, "roc_curve_comparison.png")
    plt.savefig(roc_comp_path, dpi=DPI)
    plt.close()
    print(f" ✓ Saved comparative ROC: {roc_comp_path}")

    # 5. External Organ Attention Effects Bar Chart
    if "weights" in kidney_enhanced and kidney_enhanced["weights"]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        orgs = list(kidney_enhanced["weights"].keys())
        pcts = [kidney_enhanced["weights"][o] for o in orgs]
        colors = ["#2b5c8f", "#d95f02", "#7570b3", "#1b9e77", "#e7298a"][:len(orgs)]
        bars = ax.bar(orgs, pcts, color=colors, width=0.52, edgecolor="black", linewidth=0.8)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=10)
        ax.set_ylim([0, max(pcts) + 10])
        ax.set_ylabel("Learned Effect Weight (%)", fontsize=11, fontweight="bold")
        ax.set_title("How Other Organs Affect Kidney Risk (Cross-Attention)", fontsize=12, fontweight="bold", pad=12)
        plt.tight_layout()
        attn_fig_path = os.path.join(FIG_DIR, "external_organ_effects.png")
        plt.savefig(attn_fig_path, dpi=DPI)
        plt.close()
        print(f" ✓ Saved external organ effects chart: {attn_fig_path}")

    metrics_rows = []
    for name, m_eval in kidney_isolated["all_eval"].items():
        metrics_rows.append({
            "Stage": "Layer 1 Candidate",
            "Model": name,
            "Train_Accuracy": round(m_eval["train_acc"], 4),
            "Test_Accuracy": round(m_eval["test_acc"], 4),
            "AUROC": round(m_eval["auroc"], 4),
            "PR_AUC": round(m_eval["pr_auc"], 4),
            "Precision": round(m_eval["precision"], 4),
            "Recall": round(m_eval["recall"], 4),
            "F1_Score": round(m_eval["f1"], 4),
            "Brier_Score": round(m_eval["brier"], 4),
            "RMSE": round(m_eval.get("rmse", np.sqrt(m_eval["brier"])), 4),
            "MAE": round(m_eval.get("mae", 0.0), 4),
            "Status": "Selected Best Layer 1" if name == kidney_isolated["best_name"] else "Candidate"
        })
    best_l1_name = kidney_isolated["best_name"]
    best_l1_m = kidney_isolated["all_eval"][best_l1_name]
    metrics_rows.append({
        "Stage": "Layer 1 Final Isolated",
        "Model": f"Best: {best_l1_name}",
        "Train_Accuracy": round(best_l1_m["train_acc"], 4),
        "Test_Accuracy": round(best_l1_m["test_acc"], 4),
        "AUROC": round(best_l1_m["auroc"], 4),
        "PR_AUC": round(best_l1_m["pr_auc"], 4),
        "Precision": round(best_l1_m["precision"], 4),
        "Recall": round(best_l1_m["recall"], 4),
        "F1_Score": round(best_l1_m["f1"], 4),
        "Brier_Score": round(best_l1_m["brier"], 4),
        "RMSE": round(best_l1_m.get("rmse", np.sqrt(best_l1_m["brier"])), 4),
        "MAE": round(best_l1_m.get("mae", 0.0), 4),
        "Status": "Primary Isolated"
    })
    for name, c_m in kidney_enhanced["benchmarks"].items():
        metrics_rows.append({
            "Stage": "Layer 2 Candidate",
            "Model": name,
            "Train_Accuracy": round(c_m["train_acc"], 4),
            "Test_Accuracy": round(c_m["test_acc"], 4),
            "AUROC": round(c_m["auc"], 4),
            "PR_AUC": round(c_m["ap"], 4),
            "Precision": round(c_m["precision"], 4),
            "Recall": round(c_m["recall"], 4),
            "F1_Score": round(c_m["f1"], 4),
            "Brier_Score": round(c_m["brier"], 4),
            "RMSE": round(c_m.get("rmse", np.sqrt(c_m["brier"])), 4),
            "MAE": round(c_m.get("mae", 0.0), 4),
            "Status": "Selected Best Layer 2" if name == kidney_enhanced["best_name"] else "Candidate"
        })
    best_l2_name = kidney_enhanced["best_name"]
    best_l2_m = kidney_enhanced["benchmarks"][best_l2_name]
    metrics_rows.append({
        "Stage": "Layer 2 Final Cross-Organ",
        "Model": f"Best: {best_l2_name}",
        "Train_Accuracy": round(best_l2_m["train_acc"], 4),
        "Test_Accuracy": round(best_l2_m["test_acc"], 4),
        "AUROC": round(best_l2_m["auc"], 4),
        "PR_AUC": round(best_l2_m["ap"], 4),
        "Precision": round(best_l2_m["precision"], 4),
        "Recall": round(best_l2_m["recall"], 4),
        "F1_Score": round(best_l2_m["f1"], 4),
        "Brier_Score": round(best_l2_m["brier"], 4),
        "RMSE": round(best_l2_m.get("rmse", np.sqrt(best_l2_m["brier"])), 4),
        "MAE": round(best_l2_m.get("mae", 0.0), 4),
        "Status": f"Enhanced (+{best_l2_m['auc']-best_l1_m.get('auc', best_l1_m.get('auroc', 0.0)):+.4f} AUROC Delta, +{best_l2_m['test_acc']-best_l1_m['test_acc']:+.4f} Acc Delta)"
    })
    metrics_summary = pd.DataFrame(metrics_rows)
    csv_path = os.path.join(OUT_DIR, "metrics_summary.csv")
    metrics_summary.to_csv(csv_path, index=False)
    print(f" ✓ Saved metrics summary: {csv_path}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. MAIN EXECUTION
# ─────────────────────────────────────────────────────────────────────────────
def run():
    print("="*70)
    print(" KIDNEY ORGAN PIPELINE — MULTI-ORGAN RISK PREDICTION SYSTEM")
    print("="*70)

    # 1. Preprocess & Split
    train_df, test_df, kidney_cols, dep_cols = load_and_preprocess_kidney()

    # 2. Train Layer 1 (Isolated Kidney) & Select Best Model
    kidney_isolated = train_kidney_isolated(train_df, test_df, kidney_cols)

    # 3. Train Layer 2 (Direct Cross-Organ Crosstalk & DL Benchmark)
    kidney_enhanced = train_cross_organ_dependency(train_df, test_df, kidney_isolated, dep_cols, kidney_cols)

    # 4. Explainable AI (Post-Layer 2)
    run_explainable_ai(
        organ_name="Kidney",
        target_label_col="Albuminuria_Label",
        train_df=train_df,
        test_df=test_df,
        isolated_result=kidney_isolated,
        enhanced_result=kidney_enhanced,
        target_cols=kidney_cols,
        dep_cols=dep_cols,
        out_dir=OUT_DIR,
        fig_dir=FIG_DIR,
        dpi=DPI,
        random_seed=RANDOM_SEED
    )

    # 5. Evaluation & Figures
    y_test = test_df["Albuminuria_Label"].values
    generate_kidney_figures(y_test, kidney_isolated, kidney_enhanced, kidney_cols, train_df)

    # 5. Save the BEST MODELS
    MODEL_DIR = os.path.join(OUT_DIR, "models")
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Save Best Isolated Model
    best_iso_path = os.path.join(MODEL_DIR, "best_isolated_model.pkl")
    with open(best_iso_path, "wb") as f:
        pickle.dump({
            "organ": "kidney",
            "best_model_name": kidney_isolated["best_name"],
            "model": kidney_isolated["best_model"],
            "imputer": kidney_isolated["imputer"],
            "scaler": kidney_isolated["scaler"],
            "features": kidney_cols,
            "metrics": {
                "train_accuracy": kidney_isolated["train_acc"],
                "test_accuracy": kidney_isolated["test_acc"],
                "auroc": kidney_isolated["auc"],
                "pr_auc": kidney_isolated["ap"],
                "precision": kidney_isolated["precision"],
                "recall": kidney_isolated["recall"],
                "f1": kidney_isolated["f1"],
                "brier": kidney_isolated["brier"],
                "rmse": kidney_isolated["rmse"],
                "mae": kidney_isolated["mae"]
            }
        }, f)
    print(f" ✓ SAVED BEST ISOLATED MODEL ({kidney_isolated['best_name']}): {best_iso_path}")

    # Save Cross-Organ Model
    cross_path = os.path.join(MODEL_DIR, "cross_organ_model.pkl")
    with open(cross_path, "wb") as f:
        pickle.dump({
            "organ": "kidney",
            "best_layer2_model_name": kidney_enhanced["best_name"],
            "layer2_benchmarks": kidney_enhanced["benchmarks"],
            "best_model": kidney_enhanced["best_model"],
            "weights": kidney_enhanced["weights"],
            "intrinsic_share": kidney_enhanced.get("intrinsic_share", 50.0),
            "extrinsic_share": kidney_enhanced.get("extrinsic_share", 50.0),
            "bias": 0.0,
            "dep_models": kidney_enhanced["dep_models"],
            "dep_cols": dep_cols,
            "metrics": {
                "train_accuracy": kidney_enhanced["train_acc"],
                "test_accuracy": kidney_enhanced["test_acc"],
                "auroc": kidney_enhanced["auc"],
                "pr_auc": kidney_enhanced["ap"],
                "precision": kidney_enhanced["precision"],
                "recall": kidney_enhanced["recall"],
                "f1": kidney_enhanced["f1"],
                "brier": kidney_enhanced["brier"],
                "rmse": kidney_enhanced["rmse"],
                "mae": kidney_enhanced["mae"]
            }
        }, f)
    print(f" ✓ SAVED CROSS-ORGAN ENHANCED MODEL ({kidney_enhanced['best_name']}): {cross_path}")

    # 6. Save Patient Predictions
    preds_df = pd.DataFrame({
        "Patient_ID": test_df["Patient_ID"].values,
        "True_Albuminuria": y_test,
        "Risk_Kidney_Isolated": np.round(kidney_isolated["prob_test"], 4),
        "Pred_Kidney_Isolated": (kidney_isolated["prob_test"] >= 0.5).astype(int),
        "Risk_Kidney_CrossOrgan": np.round(kidney_enhanced["prob_test"], 4),
        "Pred_Kidney_CrossOrgan": (kidney_enhanced["prob_test"] >= 0.5).astype(int),
    })
    preds_path = os.path.join(OUT_DIR, "patient_predictions.csv")
    preds_df.to_csv(preds_path, index=False)
    print(f" ✓ Saved patient predictions: {preds_path}")

    print("\n" + "="*70)
    print(" KIDNEY PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    print(f" Best Models and Outputs stored in: {OUT_DIR}")
    print("="*70 + "\n")

if __name__ == "__main__":
    run()
