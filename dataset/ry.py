import pandas as pd
import os

def build_nhanes_organ_network():
    # 1. Define your base path where all the folders are located
    base_path = r"C:\Users\pavan\OneDrive\Documents\projectphase2\dataset"

    print("Loading and filtering NHANES datasets (this might take a few moments)...")

    # 2. Demographics (Base file - required to get Age and Gender for all patients)
    # Assuming you kept P_DEMO.XPT in the main dataset folder. 
    # If it is inside a folder, update this path.
    demo_path = os.path.join(base_path, "P_DEMO.XPT")
    demo = pd.read_sas(demo_path)[['SEQN', 'RIDAGEYR', 'RIAGENDR']]

    # 3. Adipose / Inflammation
    bmx = pd.read_sas(os.path.join(base_path, "Adipose", "P_BMX.XPT"))[['SEQN', 'BMXWAIST', 'BMXBMI']]
    hscrp = pd.read_sas(os.path.join(base_path, "Adipose", "P_HSCRP.XPT"))[['SEQN', 'LBXHSCRP']]

    # 4. Pancreas
    glu = pd.read_sas(os.path.join(base_path, "Pancreas", "P_GLU.XPT"))[['SEQN', 'LBXGLU']]
    ghb = pd.read_sas(os.path.join(base_path, "Pancreas", "P_GHB.XPT"))[['SEQN', 'LBXGH']]
    diq = pd.read_sas(os.path.join(base_path, "Pancreas", "P_DIQ.XPT"))[['SEQN', 'DIQ010', 'DIQ050']]

    # 5. Liver & Kidney
    biopro = pd.read_sas(os.path.join(base_path, "Liver", "P_BIOPRO.XPT"))[['SEQN', 'LBXSCR', 'LBXSBU', 'LBXSATSI', 'LBXSASSI', 'LBXSTB']]
    lux = pd.read_sas(os.path.join(base_path, "Liver", "P_LUX.XPT"))[['SEQN', 'LUXCAPM', 'LUXSMED']]
    alb_cr = pd.read_sas(os.path.join(base_path, "Kidney", "P_ALB_CR.XPT"))[['SEQN', 'URXUMA', 'URXUCR', 'URDACT']]

    # 6. Heart
    bpxo = pd.read_sas(os.path.join(base_path, "Heart", "P_BPXO.XPT"))[['SEQN', 'BPXOSY1', 'BPXODI1']]

    print("Merging all datasets on the SEQN (Patient ID) column...")
    
    # Put all dataframes into a list to merge them iteratively
    dataframes = [demo, bmx, hscrp, glu, ghb, diq, biopro, lux, alb_cr, bpxo]

    # Merge all dataframes using an outer join so we don't lose patients who missed one specific test
    master_dataset = dataframes[0]
    for df in dataframes[1:]:
        master_dataset = pd.merge(master_dataset, df, on='SEQN', how='outer')

    print(f"Merge complete! Final dataset shape: {master_dataset.shape[0]} patients, {master_dataset.shape[1]} variables.")

    # 7. Export the merged data
    excel_file_path = os.path.join(base_path, "Merged_Organ_Risk_Data.xlsx")
    csv_file_path = os.path.join(base_path, "Merged_Organ_Risk_Data.csv")
    
    print(f"Exporting to CSV at {csv_file_path} (Fast)...")
    master_dataset.to_csv(csv_file_path, index=False)

    print(f"Exporting to Excel at {excel_file_path} (This may take a minute depending on your computer)...")
    master_dataset.to_excel(excel_file_path, index=False)
    
    print("\nSUCCESS! Your master dataset is ready to be used for your risk algorithm.")

if __name__ == "__main__":
    build_nhanes_organ_network()