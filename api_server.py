"""
api_server.py  -  OUR OWN listings API (FastAPI)

Har nayi pipeline run (offset=0) par yeh server data/raw/ ki tamam CSV files
(original 6 + added 50) ko mix karke 3,000 se 10,000 random rows chunta hai
aur JSON list ki shakal mein wapas deta hai. Is tarah har run par sample change hota hai.

Start (project folder me):
    python -m uvicorn api_server:app --reload --port 8000

Docs (browser):  http://127.0.0.1:8000/docs
Key: .env ki API_KEY (generate_key.py se banao). Header: X-Api-Key
"""
import random
import secrets
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import JSONResponse

from config import BASE_DIR, get_settings

RAW_DIR = BASE_DIR / "data" / "raw"

app = FastAPI(title="House Sales API", version="1.0")

# ---- key: same .env file jisse extract.py padhta hai ----
_API_KEY = get_settings().api_key.get_secret_value().strip()

# ---- startup par data/raw ki tamam CSV files memory mein load hoti hain ----
# Is folder mein original 6 CSVs + naye 50 CSVs = 56 files honi chahiye.
CSV_PATHS = sorted(RAW_DIR.glob("*.csv"))
FILES = {p.name: pd.read_csv(p) for p in CSV_PATHS}
if not FILES:
    raise RuntimeError(f"{RAW_DIR} mein koi CSV file nahi mili.")

# Har file ka schema same hona zaroori hai, warna API data mix nahi kar sakti.
EXPECTED_COLUMNS = [
    "id", "date", "price", "bedrooms", "bathrooms", "sqft_living", "sqft_lot",
    "floors", "waterfront", "view", "condition", "grade", "sqft_above",
    "yr_built", "zipcode",
]
for name, df in FILES.items():
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise RuntimeError(f"{name} mein required columns missing hain: {missing}")

# Tamam 56 files aik dataset mein combine hoti hain.
# src_file se pata chalta hai ke har row kis CSV se aayi hai.
ALL = pd.concat(
    [df[EXPECTED_COLUMNS].assign(src_file=name) for name, df in FILES.items()],
    ignore_index=True
)

MIN_ROWS, MAX_ROWS = 3000, 10000  # har pipeline run mein unique IDs ka random sample

_state = {"sample": None, "label": "", "last_sample_ids": None}
# last_sample_ids se consecutive pipeline runs mein same sample dobara select nahi hota.


def check_key(x_api_key: str = Header(default="")):
    """401 agar key missing ya ghalat ho."""
    if not secrets.compare_digest(x_api_key, _API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def to_records(df: pd.DataFrame) -> list[dict]:
    """CSV columns -> wohi field names jo extract/transform expect karte hain."""
    dates = pd.to_datetime(df["date"], format="%Y%m%dT%H%M%S")
    out = []
    for row, listed in zip(df.itertuples(index=False), dates):
        out.append({
            "id": str(row.id),
            # CSV me address/city nahi hai (King County dataset) -> simple label banaya
            "formattedAddress": f"House {row.id}, Seattle, WA {int(row.zipcode)}",
            "city": "Seattle",
            "state": "WA",
            "zipCode": str(int(row.zipcode)),
            "propertyType": "Single Family",
            "bedrooms": int(row.bedrooms),
            "bathrooms": float(row.bathrooms),
            "squareFootage": int(row.sqft_living),
            "lotSize": int(row.sqft_lot),
            "yearBuilt": int(row.yr_built),
            "price": float(row.price),
            "listedDate": listed.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
            # CSV me days-on-market nahi hai -> id se fixed (repeatable) value
            "daysOnMarket": random.Random(int(row.id)).randint(1, 120),
            "status": "Sold",
            # Phase 3: extra house-quality columns from the same CSV (used as model inputs)
            "floors": float(row.floors),
            "waterfront": int(row.waterfront),
            "view": int(row.view),
            "condition": int(row.condition),
            "grade": int(row.grade),
            "sqftAbove": int(row.sqft_above),
        })
    return out


@app.get("/")
def health():
    return {"status": "ok", "files": list(FILES)}


@app.get("/files", dependencies=[Depends(check_key)])
def list_files():
    return {name: len(df) for name, df in FILES.items()}


@app.get("/listings/sale", dependencies=[Depends(check_key)])
def listings(limit: int = Query(500, ge=1, le=500),
             offset: int = Query(0, ge=0),
             file: str | None = Query(None, description="Optional: kisi khaas CSV ka naam"),
             city: str | None = None, state: str | None = None, status: str | None = None):
    """Har run mein tamam CSV files se unique house IDs ka naya random sample.
    city/state/status parameters sirf API compatibility ke liye hain."""
    from_file = file
    if from_file is not None and from_file not in FILES:
        raise HTTPException(status_code=404, detail=f"Unknown file. Choose from: {list(FILES)}")

    if offset == 0 or _state.get("sample") is None:   # har nayi pipeline run -> naya sample
        pool = ALL if from_file is None else ALL[ALL["src_file"] == from_file]

        # Same house multiple CSVs mein ho sakta hai. Pehle rows ko shuffle karke
        # har house ID ki sirf aik copy rakho; phir unique houses mein se sample lo.
        # Random representative choose karne se src_file counts bhi different ho sakte hain.
        pool = pool.sample(frac=1, random_state=secrets.randbits(32))
        pool = pool.drop_duplicates(subset="id", keep="first")
        n = min(random.randint(MIN_ROWS, MAX_ROWS), len(pool))

        # Bohat rare case mein same IDs ka sample dobara aa jaye to re-sample karo.
        chosen = None
        chosen_ids = None
        for _ in range(10):
            candidate = pool.sample(n=n, random_state=secrets.randbits(32))
            candidate_ids = frozenset(candidate["id"].astype(str))
            chosen, chosen_ids = candidate, candidate_ids
            if candidate_ids != _state.get("last_sample_ids"):
                break
        _state["sample"] = chosen.reset_index(drop=True)
        _state["last_sample_ids"] = chosen_ids
        counts = _state["sample"]["src_file"].value_counts()
        _state["label"] = (
            f"{len(FILES)} CSV files mixed: "
            + ", ".join(f"{Path(k).stem}:{v}" for k, v in sorted(counts.items()))
        )

    page = _state["sample"].iloc[offset:offset + limit]
    return JSONResponse(content=to_records(page), headers={"X-Source-File": _state["label"]})
