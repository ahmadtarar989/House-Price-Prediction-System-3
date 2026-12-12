"""
validate.py  -  checks between Transform and Load
Every row is checked with the Pydantic model ListingRecord.
Valid rows continue; invalid rows are kept separately with the reason.
"""
from collections import Counter

from pydantic import ValidationError

from models.schemas import ListingRecord, rule_table


def validate(df):
    """Return (valid_df, rejected_df, report_dict)."""
    rejected_index, reasons = [], {}
    errors_by_field = Counter()

    for idx, record in zip(df.index, df.to_dict("records")):
        try:
            ListingRecord.model_validate(record)
        except ValidationError as exc:
            messages = []
            for err in exc.errors():
                field = str(err["loc"][0]) if err["loc"] else "record"
                errors_by_field[field] += 1
                messages.append(f"{field}: {err['msg']} (got {err['input']!r})")
            rejected_index.append(idx)
            reasons[idx] = "; ".join(messages)

    rejected_df = df.loc[rejected_index].copy()
    rejected_df["error_reason"] = rejected_df.index.map(reasons)
    valid_df = df.drop(index=rejected_index).reset_index(drop=True)
    rejected_df = rejected_df.reset_index(drop=True)

    print(f"[VALIDATE] {len(valid_df)} valid, {len(rejected_df)} rejected")
    report = {"checked": int(len(df)), "passed": int(len(valid_df)), "failed": int(len(rejected_df)),
              "errors_by_field": dict(errors_by_field), "rules": rule_table()}
    return valid_df, rejected_df, report
