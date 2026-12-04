from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCES = ["P_DEMO.xpt", "P_KIQ_U.xpt", "P_MCQ.xpt"]


def load_xpt(filename: str) -> pd.DataFrame:
    frame = pd.read_sas(ROOT / filename, format="xport", encoding="utf-8")
    if "SEQN" in frame.columns:
        frame = frame.rename(columns={"SEQN": "patient_id"})
    return frame


demo = load_xpt("P_DEMO.xpt")
kiq = load_xpt("P_KIQ_U.xpt")
mcq = load_xpt("P_MCQ.xpt")

# NHANES response codes: 1=Yes, 2=No, 7=Refused, 9=Don't know.
# These are reported-history proxies, not clinical diagnoses.
if "KIQ022" in kiq:
    kiq["Kidney_Status_Proxy"] = kiq["KIQ022"].map(
        {1: "Reported weak/failing kidneys", 2: "No reported weak/failing kidneys", 7: "Refused", 9: "Don't know"}
    ).fillna("Not available / not asked")
    kiq["Albuminuria_CKD_Clinical_Status"] = "Not determinable: urine albumin and kidney-function labs are not in these files"

if "MCQ160L" in mcq and "MCQ170L" in mcq and "MCQ510A" in mcq:
    def liver_status(row):
        fatty_liver = row["MCQ510A"]
        current = row["MCQ170L"]
        ever = row["MCQ160L"]
        if fatty_liver == 1:
            return "Fatty liver reported (self-reported type; MCQ510A)"
        if fatty_liver == 77777:
            return "Fatty liver item refused"
        if fatty_liver == 99999:
            return "Don't know (fatty liver item)"
        if current == 1:
            return "Current liver condition reported (type unspecified)"
        if current == 2:
            return "Past liver condition reported; not current"
        if ever == 2:
            return "No liver condition reported"
        if ever == 1:
            return "Liver condition reported; current status unknown"
        if ever == 7:
            return "Refused"
        if ever == 9:
            return "Don't know"
        return "Not available / not asked"

    mcq["Liver_Status_Proxy"] = mcq.apply(liver_status, axis=1)
    mcq["Steatosis_MASLD_Clinical_Status"] = (
        "MCQ510A can indicate self-reported fatty liver; it does not establish MASLD or confirm a normal liver"
    )
    mcq["Fatty_Liver_Reported"] = mcq["MCQ510A"].map(
        {1: "Yes — fatty liver reported", 77777: "Refused", 99999: "Don't know"}
    ).fillna("No affirmative code / skipped; not evidence of a normal liver")

notes = pd.DataFrame(
    [
        ["patient_id", "NHANES respondent sequence number (source variable SEQN). Use this to join the files."],
        ["Liver_Status_Proxy", "Uses MCQ510A when fatty liver was reported; otherwise summarizes MCQ160L/MCQ170L. Self-reported, not a clinical diagnosis."],
        ["Fatty_Liver_Reported", "MCQ510A=1 means fatty liver was selected as a reported liver-condition type. Blank/skipped is not evidence of a normal liver."],
        ["Steatosis_MASLD_Clinical_Status", "MCQ510A identifies self-reported fatty liver, but these fields do not establish MASLD or confirm a normal liver."],
        ["Kidney_Status_Proxy", "Based on KIQ022 (ever told of weak or failing kidneys); self-reported proxy only."],
        ["Albuminuria_CKD_Clinical_Status", "These XPT files lack urine albumin and kidney-function laboratory measurements, so albuminuria/CKD cannot be classified."],
        ["Response codes", "For relevant yes/no items: 1=Yes, 2=No, 7=Refused, 9=Don't know; blank=not available/not asked."],
        ["Important", "Do not interpret proxy categories as clinical diagnoses or infer normal health from a No response."],
    ],
    columns=["Field", "Meaning / limitation"],
)

for source in SOURCES:
    frame = {"P_DEMO.xpt": demo, "P_KIQ_U.xpt": kiq, "P_MCQ.xpt": mcq}[source]
    output = ROOT / f"{Path(source).stem}.xlsx"
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        frame.to_excel(writer, sheet_name="Data", index=False)
        notes.to_excel(writer, sheet_name="Field Notes", index=False)

combined = demo.merge(kiq, on="patient_id", how="outer", suffixes=("", "_KIQ"))
combined = combined.merge(mcq, on="patient_id", how="outer", suffixes=("", "_MCQ"))
output = ROOT / "NHANES_patient_status.xlsx"
with pd.ExcelWriter(output, engine="openpyxl") as writer:
    combined.to_excel(writer, sheet_name="Combined Data", index=False)
    notes.to_excel(writer, sheet_name="Field Notes", index=False)

print(f"Created {len(SOURCES)} converted workbooks and {output.name}; combined rows={len(combined)}")
