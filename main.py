"""
main.py  -  run the Phase-01 pipeline from the terminal.

    python main.py          -> ETL (API -> clean -> validate -> CSV) + EDA summary
    python main.py etl      -> only ETL
    python main.py eda      -> only EDA (needs the CSV from the ETL)
    python main.py train    -> Phase 3: train + tune the PyTorch model, track with MLflow (same as python train.py)

The dashboard:  streamlit run app.py
"""
import json
import sys
import time

from config import ETL_REPORT, get_settings
from etl.extract import extract
from etl.load import load
from etl.transform import transform
from etl.validate import validate
from eda.analysis import run_eda


def run_etl():
    """API -> Extract -> Transform -> Validate -> Load. Returns the report dict."""
    start = time.time()
    settings = get_settings()                      # reads .env (API key)
    raw_df, extract_report = extract(settings)
    clean_df, transform_report = transform(raw_df)
    valid_df, rejected_df, validate_report = validate(clean_df)
    load_report = load(valid_df, rejected_df)

    report = {"extract": extract_report, "transform": transform_report,
              "validate": validate_report, "load": load_report,
              "seconds": round(time.time() - start, 2)}
    ETL_REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(ETL_REPORT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    return report


def print_eda():
    for result in run_eda():
        print(f"\n{result['question']}\n  -> {result['finding']}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "all"
    if command == "etl":
        run_etl()
    elif command == "eda":
        print_eda()
    elif command == "train":
        from ml.tune import run_experiment          # imported here so the ETL does not need torch to start
        run_experiment(progress=lambda e: print(f"[{e['stage'].upper()}] {e.get('message', '')}"))
    else:
        run_etl()
        print_eda()
