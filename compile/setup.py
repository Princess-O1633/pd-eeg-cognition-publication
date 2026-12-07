from pathlib import Path
import pandas as pd

PARTICIPANT_FILE = Path(
    r"C:\Users\User\Documents\pd-eeg-cognition-publication"
    r"\rEEG\participants.csv"
)

OUTPUT_FILE = Path(
    r"C:\Users\User\Documents\pd-eeg-cognition-publication"
    r"\compile\MLFeatureMatrix.csv"
)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

participants = pd.read_csv(PARTICIPANT_FILE)

base_cols = [
    "participant_id", "GROUP", "AGE",
    "GENDER", "MOCA", "UPDRS"
]

ml = participants.loc[
    participants["GROUP"].astype(str).str.strip().str.upper() == "PD",
    base_cols
].copy()

assert len(ml) == 100
assert not ml["participant_id"].duplicated().any()

ml.to_csv(OUTPUT_FILE, index=False)

if not OUTPUT_FILE.is_file():
    raise RuntimeError("The CSV was not created")

check = pd.read_csv(OUTPUT_FILE)

print(f"Saved successfully: {OUTPUT_FILE.resolve()}")
print(f"Rows: {len(check)}")
print(f"Columns: {check.columns.tolist()}")
print(f"File size: {OUTPUT_FILE.stat().st_size} bytes")