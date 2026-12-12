# Viva notes (simple language)

**ETL** = Extract, Transform, Load: get data, clean it, store it. **EDA** = look at the clean data with statistics and plots.

## Extract (API)
- Endpoint: `/listings/sale` on the base URL. Query parameters: `city`, `state` (area), `status` (active only), `limit` (rows per call), `offset` (skip rows = next page).
- Status codes: 200 ok, 401 wrong key, 404 wrong URL, 429 too many requests, 500 server error.
- 429 / 500: `_get_json()` in `etl/extract.py` waits and retries (up to 3 times), then stops with a clear error.
- The key is in `.env`, not in the code, because code goes to GitHub and anyone could use the key. `.env` is in `.gitignore`.
  `pydantic-settings` (`config.py`) reads `.env` into a typed `Settings` class and complains if the key is missing.

## Transform (pandas)
- Steps: fix types, remove duplicates, drop rows without key fields, fill other missing values, add features, flag outliers.
- The dashboard (Transform tab) shows the row count before and after every step.
- Median for numbers (extreme prices do not move it), most common value for text.
- Outliers are flagged, not removed: expensive homes are real listings.

## Validate (Pydantic)
- `ListingRecord(BaseModel)` in `models/schemas.py`; `Field(gt=0)` means greater than 0, `ge` = greater or equal, `le` = less or equal, `pattern` = regex.
- A bad row is not crashing the pipeline: `validate.py` catches `ValidationError`, writes the reason, and saves the row in `rejected_records.csv`.
- The Validate tab has a form to break a rule live (e.g. price = -5).

## Load (CSV)
- `df.to_csv(path, index=False)`: `index=False` leaves out pandas' row numbers (0, 1, 2...), otherwise an extra unnamed column appears when the file is read again.
- A re-run replaces the file (write mode) and repeated ids are removed in transform, so there are no duplicates.
- Reload with `pd.read_csv` (Load tab).

## EDA
- Question -> statistic or plot -> finding. The findings are generated from the data, nothing is typed by hand.
- Live question: Live query tab (filter + `groupby`), or in code: `df[df["price"] > 500000].groupby("property_type")["price"].median()`.

## Why each library
requests (API) | pydantic-settings (.env) | pandas (tables) | NumPy (percentile for IQR, np.where, np.clip) | Pydantic (validation) | matplotlib (plots) | Streamlit (dashboard).
