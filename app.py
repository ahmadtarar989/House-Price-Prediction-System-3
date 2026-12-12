"""
app.py  -  Streamlit dashboard for Phase-01 (ETL + EDA)

Run:  streamlit run app.py

Pages (sidebar):  Overview | Pipeline | Insights | Explorer | Model | Train and tune | Experiments | Predict
Look and feel (CSS, cards, chart style) is in ui.py and charts.py.
The data work itself is unchanged: main.run_etl(), eda.analysis and models.schemas.
"""
import socket, subprocess, sys, time, atexit
import streamlit as st

API_HOST = "127.0.0.1"
API_PORT = 8000          # har project ke liye alag: 8000, 8001, 8002
API_APP = "api_server:app"

def _api_up():
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((API_HOST, API_PORT)) == 0

@st.cache_resource
def start_api():
    if _api_up():
        return None
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", API_APP,
         "--host", API_HOST, "--port", str(API_PORT)],
    )
    atexit.register(proc.terminate)   # streamlit band ho to API bhi band
    for _ in range(40):               # max 20 sec wait
        if _api_up():
            return proc
        time.sleep(0.5)
    raise RuntimeError("API server start nahi hua")

start_api()

import json
from datetime import datetime

import pandas as pd
import streamlit as st
from pydantic import ValidationError

import charts
import ui
from config import ConfigError, ETL_REPORT, PROCESSED_CSV, REJECTED_CSV, get_settings
from eda.analysis import EDA_QUESTIONS, data_summary, load_clean_data, run_eda
from etl.extract import ExtractError, STATUS_HELP
from main import run_etl
from models.schemas import ListingRecord
from pages_ml import page_experiments, page_model, page_predict, page_tune

# CHANGED: MLflow ko cloud par writable folder (/tmp) mein ready karo, kisi bhi page se pehle
from ml.tracking import connect
connect()

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="wide",
                   initial_sidebar_state="auto")
# colour theme can also come from the link, e.g.  http://localhost:8501/?theme=Ocean
if "accent" not in st.session_state:
    wanted = str(st.query_params.get("theme", "")).capitalize()
    if wanted in ui.ACCENTS:
        st.session_state["accent"] = wanted
ui.inject_css()
try:
    st.logo("assets/logo.svg")
except Exception:                               # older Streamlit versions have no st.logo
    pass


# ---------------------------------------------------------------- data helpers
def load_report():
    if ETL_REPORT.exists():
        with open(ETL_REPORT, encoding="utf-8") as fh:
            return json.load(fh)
    return None


@st.cache_data
def cached_clean_data(file_stamp):
    """Reload the CSV only when the file changes (file_stamp = last modified time)."""
    return load_clean_data()


def clean_data():
    return cached_clean_data(PROCESSED_CSV.stat().st_mtime)


def last_run_text():
    if not ETL_REPORT.exists():
        return "never"
    return datetime.fromtimestamp(ETL_REPORT.stat().st_mtime).strftime("%d %b %Y, %H:%M")


def load_or_stop():
    """Every page needs the report and the clean CSV; show a friendly message if they are missing."""
    report = load_report()
    if report is None or not PROCESSED_CSV.exists():
        ui.page_header("No data yet", "The dashboard fills itself after the first pipeline run.")
        ui.empty_state("Add your API key to the .env file, start the API (run_api.bat), "
                       "then click Run pipeline in the sidebar.")
        st.stop()
    return report, clean_data()


# ---------------------------------------------------------------- sidebar actions (visible on every page)
try:
    settings = get_settings()
    settings_error = None
except ConfigError as exc:
    settings, settings_error = None, str(exc)


def sidebar_actions():
    with st.sidebar:
        st.markdown("**Pipeline**")
        if settings_error:
            st.error(settings_error)
        else:
            st.markdown('<span class="chip ok">API key <b>loaded</b></span>', unsafe_allow_html=True)
        st.caption(f"Last run: {last_run_text()}")

        if st.button("Run pipeline", type="primary", disabled=settings is None,
                     help="Calls the API, cleans, validates and saves the data again.",
                     key="btn_run"):
            try:
                with st.spinner("Extract, transform, validate, load..."):
                    run_etl()
                cached_clean_data.clear()
                st.toast("Pipeline finished", icon="✅")
            except (ExtractError, ConfigError) as exc:
                st.error(f"Pipeline stopped: {exc}")

        if st.button("Reload data", help="Clear the cache and read the CSV again.", key="btn_reload"):
            cached_clean_data.clear()
            st.toast("Data reloaded", icon="🔄")

        st.markdown("**Appearance**")
        st.selectbox("Colour theme", list(ui.ACCENTS), key="accent")

        if PROCESSED_CSV.exists():
            st.markdown("**Export**")
            st.download_button("Download cleaned CSV", PROCESSED_CSV.read_bytes(),
                               file_name=PROCESSED_CSV.name, mime="text/csv", key="dl_clean")
        if ETL_REPORT.exists():
            st.download_button("Download ETL report", ETL_REPORT.read_bytes(),
                               file_name=ETL_REPORT.name, mime="application/json", key="dl_report")


# ================================================================= PAGE 1: Overview
def page_overview():
    report, df = load_or_stop()
    city = f"{df['city'].mode()[0]}, {df['state'].mode()[0]}" if len(df) else "-"
    ui.page_header("House Price Prediction", "Cleaned listings from the API at a glance: prices, sizes and where the market is moving.",
                   [("Market", city, True), ("Listings", f"{len(df):,}", False),
                    ("Last run", last_run_text(), False), ("Run time", f"{report['seconds']} s", False)])

    ui.stepper(report)

    c1, c2, c3, c4, c5 = st.columns(5)
    ui.kpi(c1, "Median price", ui.money(df["price"].median()), f"Mean {ui.money(df['price'].mean())}", accent=True)
    ui.kpi(c2, "Price per sq ft", f"${df['price_per_sqft'].median():,.0f}", "Median")
    ui.kpi(c3, "Typical size", f"{df['square_footage'].median():,.0f} sq ft", f"{df['bedrooms'].median():.0f} bedrooms (median)")
    ui.kpi(c4, "Days on market", f"{df['days_on_market'].median():.0f}", "Median days")
    ui.kpi(c5, "Price outliers", f"{int(df['price_outlier'].sum()):,}", f"{df['price_outlier'].mean() * 100:.1f}% of listings")

    left, right = st.columns(2)
    with left:
        ui.section("How prices are spread", "Most homes sit on the left; a few expensive ones pull the mean up.")
        ui.show(charts.price_histogram(df))
    with right:
        ui.section("Median price by month listed")
        ui.show(charts.monthly_median(df))

    left, right = st.columns(2)
    with left:
        ui.section("Median price by bedrooms", "Only groups with at least 5 listings.")
        ui.show(charts.bar_from_table(charts.median_by(df, "bedrooms", sort_by_key=True), horizontal=False, x_title="Bedrooms"))
    with right:
        ui.section("Most expensive zip codes", "Top 10 by median price, at least 5 listings.")
        ui.show(charts.bar_from_table(charts.median_by(df, "zip_code", top=10), x_title="Zip code"))

    ui.section("Newest listings")
    latest = df.sort_values("listed_date", ascending=False).head(10)
    ui.table(latest[["address", "zip_code", "bedrooms", "bathrooms", "square_footage", "price", "listed_date"]],
             hide_index=True, column_config={
                 "price": st.column_config.NumberColumn("Price", format="$%d"),
                 "square_footage": st.column_config.NumberColumn("Sq ft", format="%d"),
                 "listed_date": st.column_config.DateColumn("Listed", format="DD MMM YYYY")})


# ================================================================= PAGE 2: Pipeline
def page_pipeline():
    report, df = load_or_stop()
    ui.page_header("Pipeline", "Every ETL step with what it did, why, and the row counts. The same report is saved in outputs/etl_report.json.")
    ui.stepper(report)

    tab_extract, tab_transform, tab_validate, tab_load = st.tabs(["Extract", "Transform", "Validate", "Load"])

    # ---- Extract
    with tab_extract:
        ex = report["extract"]
        st.write(f"**Endpoint:** `{ex['endpoint']}`")
        st.write(f"**Source used by the API in this run:** `{ex.get('source_file') or 'unknown'}`")
        st.caption("The API key is sent in a request header and is never shown or saved here.")
        c1, c2, c3, c4 = st.columns(4)
        ui.kpi(c1, "Rows", f"{ex['rows']:,}")
        ui.kpi(c2, "Columns", ex["columns"])
        ui.kpi(c3, "Missing values", f"{ex['missing_values']:,}")
        ui.kpi(c4, "Duplicate ids", f"{ex['duplicate_ids']:,}")

        ui.section("HTTP calls", "Status code of every attempt.")
        ui.table(pd.DataFrame(ex["calls"]), hide_index=True)
        if ex["columns_absent_in_response"]:
            st.warning("Not returned by the API (treated as missing): " + ", ".join(ex["columns_absent_in_response"]))

        with st.expander("Status codes and how the code handles them (etl/extract.py)"):
            st.write("**200** OK, data is read.")
            for code, text in STATUS_HELP.items():
                st.write(f"**{code}** {text} The pipeline stops with this message.")
            st.write("**429** Too many requests. The code waits (Retry-After header, or 2, 4, 8 seconds) and tries again.")
            st.write("**500 / 502 / 503 / 504** Server problem. Same wait-and-retry, up to `max_retries` times.")
        with st.expander("Why is the API key in .env and read with pydantic-settings?"):
            st.write("A key in the code would be uploaded to GitHub and anyone could use (and exhaust) it. "
                     "The .env file is listed in .gitignore, so it stays on this computer. "
                     "pydantic-settings (config.py) reads it into a typed Settings class and fails with a clear "
                     "message if the key is missing.")

        ui.section("Raw data", "First 10 rows from the API.")
        ui.table(pd.DataFrame(ex["sample"]), hide_index=True)
        ui.section("Column types and missing values")
        types = pd.DataFrame({"dtype": ex["dtypes"]})
        types["missing"] = pd.Series(ex["missing_by_column"]).reindex(types.index).fillna(0).astype(int)
        ui.table(types)

    # ---- Transform
    with tab_transform:
        tr = report["transform"]
        c1, c2, c3 = st.columns(3)
        ui.kpi(c1, "Rows before", f"{tr['rows_in']:,}")
        ui.kpi(c2, "Rows after", f"{tr['rows_out']:,}", f"{tr['rows_out'] - tr['rows_in']:+,} rows", accent=True)
        ui.kpi(c3, "Columns", f"{tr['columns_in']} to {tr['columns_out']}")
        ui.section("Cleaning steps", "What was done, why, and the row count before and after.")
        ui.table(pd.DataFrame(tr["log"]), hide_index=True)

    # ---- Validate
    with tab_validate:
        va = report["validate"]
        c1, c2, c3 = st.columns(3)
        ui.kpi(c1, "Checked", f"{va['checked']:,}")
        ui.kpi(c2, "Passed", f"{va['passed']:,}", accent=True)
        ui.kpi(c3, "Rejected", f"{va['failed']:,}")

        ui.section("ListingRecord rules", "Pydantic BaseModel and its Field constraints.")
        ui.table(pd.DataFrame(va["rules"]), hide_index=True)

        ui.section("Rejected records", "With the constraint that failed.")
        if REJECTED_CSV.exists() and va["failed"] > 0:
            ui.table(pd.read_csv(REJECTED_CSV, dtype={"zip_code": str}), hide_index=True)
            st.download_button("Download rejected records", REJECTED_CSV.read_bytes(),
                               file_name=REJECTED_CSV.name, mime="text/csv", key="dl_rejected")
        else:
            st.info("No record was rejected in this run. Use the form below to see a rejection.")

        ui.section("Try the validator", "Change a value and see which constraint fails.")
        base = df.iloc[0].to_dict()
        with st.form("validator_form"):
            a, b, c, d = st.columns(4)
            price = a.number_input("price", value=float(base.get("price", 300000)))
            bedrooms = b.number_input("bedrooms", value=int(base.get("bedrooms", 3)), step=1)
            sqft = c.number_input("square_footage", value=int(base.get("square_footage", 1500)), step=1)
            year = d.number_input("year_built", value=int(base.get("year_built", 2000)), step=1)
            zip_code = a.text_input("zip_code", value=str(base.get("zip_code", "98101")))
            submitted = st.form_submit_button("Validate this record", type="primary")
        if submitted:
            record = {**base, "price": price, "bedrooms": bedrooms, "square_footage": sqft,
                      "year_built": year, "zip_code": zip_code}
            try:
                ListingRecord.model_validate(record)
                st.success("Valid record: all constraints passed.")
            except ValidationError as exc:
                for err in exc.errors():
                    st.error(f"Field `{err['loc'][0]}` failed: {err['msg']} (got {err['input']!r})")

    # ---- Load
    with tab_load:
        lo = report["load"]
        c1, c2 = st.columns(2)
        ui.kpi(c1, "Rows loaded", f"{lo['rows_loaded']:,}", f"data/processed/{lo['csv_file']}", accent=True)
        ui.kpi(c2, "Rows rejected", f"{lo['rows_rejected']:,}", f"data/processed/{lo['rejected_file']}")
        ui.section("How the file is written")
        st.code("valid_df.to_csv(PROCESSED_CSV, index=False)", language="python")
        st.write("- `index=False` keeps pandas' row numbers (0, 1, 2, ...) out of the file, so no extra column appears.")
        st.write("- `to_csv` replaces the old file; and duplicate ids are removed in the transform step. "
                 "So running the pipeline twice does not add duplicates.")
        reloaded = pd.read_csv(PROCESSED_CSV, dtype={"zip_code": str})
        ui.section("Reloaded with pd.read_csv", f"{reloaded.shape[0]:,} rows x {reloaded.shape[1]} columns. First 20 rows:")
        ui.table(reloaded.head(20), hide_index=True)


# ================================================================= PAGE 3: Insights (EDA)
def _eda_figure(name, df, table):
    if name == "q_price_distribution":
        return charts.price_histogram(df)
    if name == "q_size_vs_price":
        return charts.size_vs_price(df)
    if name == "q_type_vs_price":
        return charts.bar_from_table(table, x_title="Property type")
    if name == "q_zip_vs_price":
        return charts.bar_from_table(table, x_title="Zip code")
    if name == "q_bedrooms_vs_price":
        return charts.bar_from_table(table, horizontal=False, x_title="Bedrooms")
    if name == "q_outliers":
        return charts.price_boxplot(df)
    return None


def page_insights():
    report, df = load_or_stop()
    s = data_summary(df)
    ui.page_header("Insights", "Six questions about the market. Each one has a chart, the numbers behind it, and a finding written from those numbers.")
    c1, c2, c3, c4 = st.columns(4)
    ui.kpi(c1, "Rows", f"{s['rows']:,}")
    ui.kpi(c2, "Columns", s["columns"])
    ui.kpi(c3, "Missing values", f"{s['missing']:,}")
    ui.kpi(c4, "Duplicate rows", f"{s['duplicates']:,}")

    results = run_eda(df)
    labels = [r["question"] for r in results]
    chosen = st.pills("Jump to a question", ["All questions"] + labels, default="All questions", key="eda_pick") \
        if hasattr(st, "pills") else "All questions"
    chosen = chosen or "All questions"

    for func, result in zip(EDA_QUESTIONS, results):
        if chosen != "All questions" and result["question"] != chosen:
            continue
        with st.container(border=True):
            st.markdown(f"#### {result['question']}")
            fig = _eda_figure(func.__name__, df, result["table"])
            left, right = st.columns([3, 2])
            with left:
                if fig is not None:
                    ui.show(fig)
            with right:
                ui.table(result["table"])
            ui.finding(result["finding"])


# ================================================================= PAGE 4: Explorer
FILTER_KEYS = ["f_price", "f_sqft", "f_year", "f_beds", "f_baths", "f_zip"]


def reset_filters():
    for key in FILTER_KEYS:
        st.session_state.pop(key, None)


def page_explorer():
    report, df = load_or_stop()
    ui.page_header("Explorer", "Filter the listings, group them with a statistic, and download exactly what you see.")

    p_lo, p_hi = int(df["price"].min()), int(df["price"].max())
    s_lo, s_hi = int(df["square_footage"].min()), int(df["square_footage"].max())
    y_lo, y_hi = int(df["year_built"].min()), int(df["year_built"].max())

    with st.container(border=True):
        a, b, c = st.columns(3)
        price_range = a.slider("Price", p_lo, p_hi, (p_lo, p_hi), step=5000, format="$%d", key="f_price")
        sqft_range = b.slider("Square footage", s_lo, s_hi, (s_lo, s_hi), step=10, key="f_sqft")
        year_range = c.slider("Year built", y_lo, y_hi, (y_lo, y_hi), key="f_year")
        d, e, f = st.columns([2, 1, 2])
        beds = d.multiselect("Bedrooms", sorted(df["bedrooms"].unique()), key="f_beds", placeholder="All")
        min_baths = e.number_input("Min bathrooms", 0.0, float(df["bathrooms"].max()), 0.0, step=0.25, key="f_baths")
        zips = f.multiselect("Zip code", sorted(df["zip_code"].unique()), key="f_zip", placeholder="All")
        st.button("Reset filters", on_click=reset_filters, key="btn_reset")

    filtered = df[df["price"].between(*price_range) & df["square_footage"].between(*sqft_range)
                  & df["year_built"].between(*year_range) & (df["bathrooms"] >= min_baths)]
    code = (f'filtered = df[df["price"].between({price_range[0]}, {price_range[1]})'
            f' & df["square_footage"].between({sqft_range[0]}, {sqft_range[1]})'
            f' & df["year_built"].between({year_range[0]}, {year_range[1]})'
            f' & (df["bathrooms"] >= {min_baths})]')
    if beds:
        filtered = filtered[filtered["bedrooms"].isin(beds)]
        code += f'\nfiltered = filtered[filtered["bedrooms"].isin({beds})]'
    if zips:
        filtered = filtered[filtered["zip_code"].isin(zips)]
        code += f'\nfiltered = filtered[filtered["zip_code"].isin({zips})]'

    if filtered.empty:
        st.warning("No listing matches these filters. Widen a range or click Reset filters.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    ui.kpi(c1, "Matching listings", f"{len(filtered):,}", f"{len(filtered) / len(df) * 100:.0f}% of all", accent=True)
    ui.kpi(c2, "Median price", ui.money(filtered["price"].median()))
    ui.kpi(c3, "Price per sq ft", f"${filtered['price_per_sqft'].median():,.0f}", "Median")
    ui.kpi(c4, "Median size", f"{filtered['square_footage'].median():,.0f} sq ft")

    ui.section("Size vs price", "Each dot is a listing. Hover for details, drag to zoom.")
    ui.show(charts.size_vs_price(filtered, color="bedrooms"))

    ui.section("Group and compare", "Pick what to group by, which column, and which statistic.")
    g1, g2, g3 = st.columns(3)
    group_col = g1.selectbox("Group by", ["bedrooms", "zip_code", "bathrooms", "property_type", "status"])
    value_col = g2.selectbox("Column", ["price", "price_per_sqft", "square_footage", "days_on_market"])
    agg = g3.selectbox("Statistic", ["median", "mean", "count", "min", "max"])
    result = filtered.groupby(group_col)[value_col].agg(agg)
    result = result.sort_index() if group_col in ("bedrooms", "bathrooms") else result.sort_values(ascending=False).head(20)
    code += f'\nfiltered.groupby("{group_col}")["{value_col}"].{agg}().sort_values(ascending=False)'

    left, right = st.columns([3, 2])
    with left:
        ui.show(charts.group_chart(result, agg, value_col, group_col))
    with right:
        ui.table(result.round(2).to_frame(f"{agg} of {value_col}"))
    with st.expander("Show the pandas code for this view"):
        st.code(code, language="python")

    ui.section("Listings", f"{len(filtered):,} rows, most expensive first.")
    shown = filtered.sort_values("price", ascending=False)
    ui.table(shown[["address", "zip_code", "bedrooms", "bathrooms", "square_footage", "year_built",
                    "price", "price_per_sqft", "days_on_market", "listed_date"]],
             hide_index=True, column_config={
                 "price": st.column_config.NumberColumn("Price", format="$%d"),
                 "price_per_sqft": st.column_config.NumberColumn("Price / sq ft", format="$%.0f"),
                 "square_footage": st.column_config.NumberColumn("Sq ft", format="%d"),
                 "year_built": st.column_config.NumberColumn("Year built", format="%d"),
                 "listed_date": st.column_config.DateColumn("Listed", format="DD MMM YYYY")})
    st.download_button("Download these listings (CSV)", shown.to_csv(index=False).encode("utf-8"),
                       file_name="filtered_listings.csv", mime="text/csv", type="primary", key="dl_filtered")


# ================================================================= navigation
pages = [
    st.Page(page_overview, title="Overview", icon=":material/dashboard:", url_path="overview", default=True),
    st.Page(page_pipeline, title="Pipeline", icon=":material/account_tree:", url_path="pipeline"),
    st.Page(page_insights, title="Insights", icon=":material/insights:", url_path="insights"),
    st.Page(page_explorer, title="Explorer", icon=":material/travel_explore:", url_path="explorer"),
    # Phase 3: PyTorch + MLflow
    st.Page(page_model, title="Model", icon=":material/neurology:", url_path="model"),
    st.Page(page_tune, title="Train and tune", icon=":material/tune:", url_path="train"),
    st.Page(page_experiments, title="Experiments", icon=":material/science:", url_path="experiments"),
    st.Page(page_predict, title="Predict", icon=":material/sell:", url_path="predict"),
]
current = st.navigation(pages)
sidebar_actions()
current.run()