"""
load.py  -  L of ETL
Writes the validated data to a CSV file (and the rejected rows to a second CSV).

index=False  : do not write the DataFrame's row numbers (0,1,2...) as an extra column.
Re-running   : to_csv opens the file in "write" mode, so the old file is REPLACED,
               never appended. Together with the duplicate-id removal in transform.py,
               running the pipeline twice gives the same file, without duplicates.
"""
import pandas as pd

from config import PROCESSED_CSV, REJECTED_CSV


def _dates_as_text(df):
    out = df.copy()
    out["listed_date"] = pd.to_datetime(out["listed_date"]).dt.strftime("%Y-%m-%d")
    return out


def load(valid_df, rejected_df):
    """Save both tables as CSV. Returns a report dict."""
    PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)

    _dates_as_text(valid_df).to_csv(PROCESSED_CSV, index=False)
    _dates_as_text(rejected_df).to_csv(REJECTED_CSV, index=False)

    print(f"[LOAD] {len(valid_df)} rows -> {PROCESSED_CSV.name}, {len(rejected_df)} rejected -> {REJECTED_CSV.name}")
    return {"rows_loaded": int(len(valid_df)), "rows_rejected": int(len(rejected_df)),
            "csv_file": PROCESSED_CSV.name, "rejected_file": REJECTED_CSV.name}
