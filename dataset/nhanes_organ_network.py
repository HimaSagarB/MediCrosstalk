import os

import pandas as pd


def export_dataframe(df, base_path, filename_stem, file_type):
    """Save a dataframe to CSV or Excel, falling back to a timestamped filename if the target is locked."""
    extension = ".csv" if file_type.lower() == "csv" else ".xlsx"
    target_path = os.path.join(base_path, f"{filename_stem}{extension}")

    try:
        if extension == ".csv":
            df.to_csv(target_path, index=False)
        else:
            df.to_excel(target_path, index=False)
        return target_path
    except PermissionError:
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        fallback_path = os.path.join(base_path, f"{filename_stem}_{timestamp}{extension}")
        print(f"Could not write to {target_path} because it is open or locked. Saving to {fallback_path} instead.")
        if extension == ".csv":
            df.to_csv(fallback_path, index=False)
        else:
            df.to_excel(fallback_path, index=False)
        return fallback_path


def build_nhanes_organ_network():
    """Load NHANES XPT files, merge them by patient ID, rename columns, and export the result."""
    base_path = r"C:\Users\pavan\OneDrive\Documents\projectphase2\dataset"

    print("Loading and filtering NHANES datasets (this might take a few moments)...")

    demo = pd.read_sas(os.path.join(base_path, "P_DEMO.XPT"))[["SEQN", "RIDAGEYR", "RIAGENDR"]]

    bmx = pd.read_sas(os.path.join(base_path, "Adipose", "P_BMX.XPT"))[["SEQN", "BMXWAIST", "BMXBMI"]]
    hscrp = pd.read_sas(os.path.join(base_path, "Adipose", "P_HSCRP.XPT"))[["SEQN", "LBXHSCRP"]]

    glu = pd.read_sas(os.path.join(base_path, "Pancreas", "P_GLU.XPT"))[["SEQN", "LBXGLU"]]
    ghb = pd.read_sas(os.path.join(base_path, "Pancreas", "P_GHB.XPT"))[["SEQN", "LBXGH"]]
    diq = pd.read_sas(os.path.join(base_path, "Pancreas", "P_DIQ.XPT"))[["SEQN", "DIQ010", "DIQ050"]]

    biopro = pd.read_sas(os.path.join(base_path, "Liver", "P_BIOPRO.XPT"))[
        ["SEQN", "LBXSCR", "LBXSBU", "LBXSATSI", "LBXSASSI", "LBXSTB"]
    ]
    lux = pd.read_sas(os.path.join(base_path, "Liver", "P_LUX.XPT"))[["SEQN", "LUXCAPM", "LUXSMED"]]
    alb_cr = pd.read_sas(os.path.join(base_path, "Kidney", "P_ALB_CR.XPT"))[["SEQN", "URXUMA", "URXUCR", "URDACT"]]

    bpxo = pd.read_sas(os.path.join(base_path, "Heart", "P_BPXO.XPT"))[["SEQN", "BPXOSY1", "BPXODI1"]]

    print("Merging all datasets on the SEQN (Patient ID) column...")

    dataframes = [demo, bmx, hscrp, glu, ghb, diq, biopro, lux, alb_cr, bpxo]

    master_dataset = dataframes[0]
    for df in dataframes[1:]:
        master_dataset = pd.merge(master_dataset, df, on="SEQN", how="outer")

    print(f"Merge complete! Final dataset shape: {master_dataset.shape[0]} patients, {master_dataset.shape[1]} variables.")

    rename_mapping = {
        "SEQN": "Patient_ID",
        "RIDAGEYR": "Age",
        "RIAGENDR": "Gender_1M_2F",
        "BMXWAIST": "Waist_Circumference_cm",
        "BMXBMI": "BMI",
        "LBXHSCRP": "hs_CRP_mg_L",
        "LBXGLU": "Fasting_Glucose_mg_dL",
        "LBXGH": "HbA1c_pct",
        "DIQ010": "Diabetes_Diagnosis_1Y_2N",
        "DIQ050": "Taking_Insulin_1Y_2N",
        "LUXCAPM": "Liver_Fat_CAP_dB_m",
        "LUXSMED": "Liver_Stiffness_Fibrosis_kPa",
        "LBXSATSI": "ALT_U_L",
        "LBXSASSI": "AST_U_L",
        "LBXSTB": "Total_Bilirubin_mg_dL",
        "LBXSCR": "Serum_Creatinine_mg_dL",
        "LBXSBU": "BUN_mg_dL",
        "URXUMA": "Urine_Albumin_mg_L",
        "URXUCR": "Urine_Creatinine_mg_dL",
        "URDACT": "Albumin_Creatinine_Ratio_ACR",
        "BPXOSY1": "Systolic_BP_mmHg",
        "BPXODI1": "Diastolic_BP_mmHg",
    }

    master_dataset.rename(columns=rename_mapping, inplace=True)
    print("Columns renamed successfully!")

    print("Exporting to CSV...")
    csv_file_path = export_dataframe(master_dataset, base_path, "Merged_Organ_Risk_Data", "csv")
    print(f"CSV saved to: {csv_file_path}")

    print("Exporting to Excel (this may take a minute depending on your computer)...")
    excel_file_path = export_dataframe(master_dataset, base_path, "Merged_Organ_Risk_Data", "excel")
    print(f"Excel saved to: {excel_file_path}")

    print("\nSUCCESS! Your master dataset is ready to be used for your risk algorithm.")
    return master_dataset


if __name__ == "__main__":
    build_nhanes_organ_network()