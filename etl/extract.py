"""
extract.py  -  E of ETL
Calls the listings API with the `requests` library and returns a pandas DataFrame.

Request  : GET {API_BASE_URL}{API_ENDPOINT}?city=..&state=..&status=..&limit=..&offset=..
Auth     : API key sent in a header (the key is read from .env, never from the code)
Errors   : 401/403/404 -> stop with a clear message
           429 (too many requests) and 500/502/503/504 (server problem) -> wait and retry
"""
import time

import pandas as pd
import requests

from config import API_COLUMNS, API_OPTIONAL_COLUMNS, get_settings


class ExtractError(Exception):
    """Raised when the API call cannot be completed."""


RETRY_STATUS = {429, 500, 502, 503, 504}

STATUS_HELP = {
    400: "Bad request - one of the query parameters is wrong.",
    401: "Unauthorized - the API key is missing or wrong. Check API_KEY in .env.",
    403: "Forbidden - the key has no access (plan or quota problem).",
    404: "Not found - check API_BASE_URL and API_ENDPOINT.",
}


def _get_json(session, url, params, settings, calls, meta=None):
    """One GET request with retry. Every attempt is recorded in `calls`."""
    for attempt in range(settings.max_retries + 1):
        try:
            response = session.get(url, params=params, timeout=settings.request_timeout)
        except (requests.Timeout, requests.ConnectionError) as exc:
            calls.append({"offset": params["offset"], "attempt": attempt + 1, "status": "network error"})
            if attempt == settings.max_retries:
                raise ExtractError(f"Network problem after {attempt + 1} tries: {exc}. "
                                   f"Is the FastAPI server running?  ->  python -m uvicorn api_server:app --port 8000") from exc
            time.sleep(settings.retry_backoff_seconds * 2 ** attempt)
            continue

        code = response.status_code
        calls.append({"offset": params["offset"], "attempt": attempt + 1, "status": code})

        if code == 200:                                   # success
            if meta is not None:                          # which CSV did the API pick this run?
                meta["source_file"] = response.headers.get("X-Source-File", "")
            return response.json()

        if code in RETRY_STATUS and attempt < settings.max_retries:
            # 429: the API tells us how long to wait in the Retry-After header
            wait = settings.retry_backoff_seconds * 2 ** attempt
            retry_after = response.headers.get("Retry-After", "")
            if code == 429 and retry_after.isdigit():
                wait = int(retry_after)
            print(f"[EXTRACT] status {code}, retry {attempt + 1}/{settings.max_retries} in {wait}s")
            time.sleep(wait)
            continue

        message = STATUS_HELP.get(code, "Unexpected response from the API.")
        raise ExtractError(f"HTTP {code}: {message}")

    raise ExtractError("Request failed")                  # not reached, keeps the function complete


def extract(settings=None):
    """Download the listings and return (dataframe, report_dict)."""
    settings = settings or get_settings()
    url = settings.api_base_url.rstrip("/") + "/" + settings.api_endpoint.lstrip("/")

    session = requests.Session()
    session.headers.update({settings.api_key_header: settings.api_key.get_secret_value(),
                            "Accept": "application/json"})

    query = {}                                            # our API needs no filters

    # The API returns at most `limit` rows per call, so we page with offset.
    records, calls, offset, meta = [], [], 0, {}
    while len(records) < settings.max_records:
        limit = min(settings.page_limit, settings.max_records - len(records))
        page = _get_json(session, url, {**query, "limit": limit, "offset": offset}, settings, calls, meta)
        if not isinstance(page, list):
            raise ExtractError("The API did not return a list of listings.")
        records.extend(page)
        if len(page) < limit:                             # last page
            break
        offset += len(page)

    if not records:
        raise ExtractError(f"The API returned 0 listings for {settings.search_city}, "
                           f"{settings.search_state}. Try another city in .env.")

    df = pd.json_normalize(records)                       # list of dicts -> table

    if "id" not in df or "price" not in df:
        raise ExtractError("The response has no 'id' or 'price' field - is this the right endpoint?")

    # Keep only the columns we need. A column the API left out becomes empty (NaN),
    # and the Transform step handles it like any other missing value.
    absent = [c for c in API_COLUMNS if c not in df.columns]
    for col in absent:
        df[col] = pd.NA
    keep = API_COLUMNS + [c for c in API_OPTIONAL_COLUMNS if c in df.columns]   # extra model inputs, if sent
    df = df[keep].copy()

    report = {
        "endpoint": url,
        "query_parameters": {**query, "limit": settings.page_limit},
        "source_file": meta.get("source_file", ""),   # CSV used by the API in this run
        "calls": calls,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": int(df.isnull().sum().sum()),
        "missing_by_column": {c: int(n) for c, n in df.isnull().sum().items() if n > 0},
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": int(df.duplicated("id").sum()),
        "columns_absent_in_response": absent,
        "sample": df.head(10).astype(str).to_dict("records"),
    }
    print(f"[EXTRACT] {report['rows']} rows x {report['columns']} columns from {url} (file: {report['source_file']})")
    return df, report
