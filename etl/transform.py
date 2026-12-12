"""
transform.py  -  T of ETL
Cleans the data with pandas. Every step writes one line to `log` that says
WHAT was done, WHY, and the row count before and after the step.
"""
import numpy as np
import pandas as pd

from utils import iqr_bounds

# API (camelCase) name -> our (snake_case) name
RENAME = {"formattedAddress": "address", "zipCode": "zip_code", "propertyType": "property_type",
          "squareFootage": "square_footage", "lotSize": "lot_size", "yearBuilt": "year_built",
          "listedDate": "listed_date", "daysOnMarket": "days_on_market", "sqftAbove": "sqft_above"}

NUMERIC = ["bedrooms", "bathrooms", "square_footage", "lot_size", "year_built", "price", "days_on_market",
           "floors", "waterfront", "view", "condition", "grade", "sqft_above"]      # last 6: Phase 3 (optional)
WHOLE_NUMBERS = ["bedrooms", "square_footage", "lot_size", "year_built", "days_on_market",
                 "waterfront", "view", "condition", "grade", "sqft_above"]
MUST_EXIST = ["id", "price", "square_footage", "listed_date"]     # rows without these are useless


def _note(log, step, action, reason, before, after):
    log.append({"step": step, "action": action, "reason": reason,
                "rows_before": int(before), "rows_after": int(after)})


# ---------------------------------------------------------------- step 1
def fix_data_types(df, log):
    n = len(df)
    df = df.rename(columns=RENAME)
    missing_before = int(df.isnull().sum().sum())

    df["id"] = df["id"].astype(str)
    df["listed_date"] = pd.to_datetime(df["listed_date"], errors="coerce", utc=True).dt.tz_localize(None)
    # zip code is a label, not a number to calculate with -> text with 5 digits
    df["zip_code"] = df["zip_code"].astype("string").str.strip().str.zfill(5)
    numeric = [c for c in NUMERIC if c in df.columns]        # optional columns may be absent
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")     # bad value -> NaN

    new_missing = int(df.isnull().sum().sum()) - missing_before
    _note(log, "Fix data types",
          f"listed_date -> datetime, zip_code -> text, {len(numeric)} columns -> numbers "
          f"({new_missing} unreadable values became missing)",
          "Dates must be real dates and prices real numbers; a zip code is a label, so averaging it makes no sense.",
          n, len(df))
    return df


# ---------------------------------------------------------------- step 2
def remove_duplicates(df, log):
    before = len(df)
    df = df.drop_duplicates()
    _note(log, "Remove duplicate rows", f"Removed {before - len(df)} identical rows",
          "Exact copies add no information and would bias the statistics.", before, len(df))

    before = len(df)
    df = df.drop_duplicates(subset="id", keep="first")
    _note(log, "Remove duplicate ids", f"Removed {before - len(df)} rows with a repeated listing id",
          "The id identifies a house listing. Source CSVs may contain the same listing more than once, "
          "so keep one copy per ID to avoid counting the same house repeatedly.", before, len(df))
    return df


# ---------------------------------------------------------------- step 3
def handle_missing_values(df, log):
    before = len(df)
    df = df.dropna(subset=MUST_EXIST)
    _note(log, "Drop rows missing key fields",
          f"Dropped {before - len(df)} rows with no {', '.join(MUST_EXIST)}",
          "These values cannot be guessed; without them the row is useless.", before, len(df))

    before, filled = len(df), 0
    for col in df.columns:
        n_missing = int(df[col].isnull().sum())
        if n_missing == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())          # median is not hurt by extreme values
        else:
            df[col] = df[col].fillna(df[col].mode()[0])         # most common text value
        filled += n_missing
    _note(log, "Fill other missing values",
          f"Filled {filled} cells (median for numbers, most common value for text)",
          "Small gaps are filled with a typical value so the row can still be used.", before, len(df))

    for col in WHOLE_NUMBERS:                                   # median can be 2.5 -> make whole again
        if col in df.columns:
            df[col] = df[col].round().astype(int)
    return df


# ---------------------------------------------------------------- step 4
def add_features(df, log):
    n = len(df)
    listed_year = df["listed_date"].dt.year
    df["property_age"] = np.clip(listed_year - df["year_built"], 0, None)    # never negative
    df["price_per_sqft"] = np.round(np.where(df["square_footage"] > 0,
                                             df["price"] / df["square_footage"], np.nan), 2)
    _note(log, "Add features", "Added property_age and price_per_sqft",
          "Useful for EDA now and as model inputs in a later phase.", n, len(df))
    return df


# ---------------------------------------------------------------- step 5
def flag_outliers(df, log):
    n = len(df)
    lower, upper = iqr_bounds(df["price"].to_numpy())
    df["price_outlier"] = ((df["price"] < lower) | (df["price"] > upper)).astype(int)
    _note(log, "Flag price outliers (IQR)", f"{int(df['price_outlier'].sum())} rows flagged, NOT removed",
          "Expensive homes are real listings. Flagging keeps them; only impossible values are rejected "
          "in the validation step.", n, len(df))
    return df


# ---------------------------------------------------------------- main
def transform(df):
    """Run all steps. Returns (clean_df, report_dict)."""
    log = []
    rows_in, cols_in = df.shape
    df = df.copy()

    df = fix_data_types(df, log)
    df = remove_duplicates(df, log)
    df = handle_missing_values(df, log)
    df = add_features(df, log)
    df = flag_outliers(df, log)
    df = df.reset_index(drop=True)

    print(f"[TRANSFORM] {rows_in} -> {len(df)} rows, {cols_in} -> {df.shape[1]} columns")
    report = {"rows_in": int(rows_in), "rows_out": int(len(df)),
              "columns_in": int(cols_in), "columns_out": int(df.shape[1]), "log": log}
    return df, report
