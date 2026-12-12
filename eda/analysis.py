"""
analysis.py  -  Structured EDA
Each EDA function answers ONE question and returns:
    question  - the question in words
    table     - the statistic that answers it (pandas)
    figure    - the plot that shows it (matplotlib)
    finding   - one sentence written from the real numbers (nothing is hard-coded)
The cleaned CSV written by the ETL is the input.
"""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from config import PROCESSED_CSV, TARGET
from utils import iqr_bounds

BLUE = "#1d4f7a"
MIN_GROUP = 5          # a group needs at least this many listings to be compared


def load_clean_data():
    """Reload the CSV written by the ETL (zip_code stays text)."""
    if not PROCESSED_CSV.exists():
        raise FileNotFoundError("Cleaned CSV not found. Run the pipeline first: python main.py")
    return pd.read_csv(PROCESSED_CSV, parse_dates=["listed_date"], dtype={"zip_code": str})


def _result(question, table, fig, finding):
    return {"question": question, "table": table, "figure": fig, "finding": finding}


def _bar(series, xlabel="", ylabel="", horizontal=False, figsize=(7, 4)):
    fig = Figure(figsize=figsize)
    ax = fig.subplots()
    if horizontal:
        ax.barh(series.index.astype(str), series.values, color=BLUE)
        ax.set_xlabel(ylabel)
    else:
        ax.bar(series.index.astype(str), series.values, color=BLUE)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- questions
def q_price_distribution(df):
    stats = df[TARGET].describe().round(0).to_frame("price")
    mean, median, skew = df[TARGET].mean(), df[TARGET].median(), df[TARGET].skew()
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    ax.hist(df[TARGET], bins=40, color=BLUE)
    ax.axvline(median, color="orange", label=f"median {median:,.0f}")
    ax.axvline(mean, color="red", label=f"mean {mean:,.0f}")
    ax.set_xlabel("price")
    ax.set_ylabel("listings")
    ax.legend()
    fig.tight_layout()
    shape = "right-skewed (a few very expensive homes)" if skew > 0.5 else "fairly symmetric"
    return _result("What does the price distribution look like?", stats, fig,
                   f"The mean (${mean:,.0f}) is {'above' if mean > median else 'below'} the median "
                   f"(${median:,.0f}); skewness is {skew:.2f}, so the distribution is {shape}.")


def q_size_vs_price(df):
    corr = df[["square_footage", TARGET]].corr().round(3)
    r = corr.loc["square_footage", TARGET]
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    ax.scatter(df["square_footage"], df[TARGET], s=8, alpha=0.4, color=BLUE)
    ax.set_xlabel("square_footage")
    ax.set_ylabel("price")
    fig.tight_layout()
    strength = "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.4 else "weak"
    return _result("Does a bigger home cost more?", corr, fig,
                   f"Correlation between square_footage and price is {r:.2f}, a {strength} "
                   f"{'positive' if r > 0 else 'negative'} linear relationship.")


def q_type_vs_price(df):
    g = df.groupby("property_type")[TARGET].agg(["median", "count"]).sort_values("median", ascending=False)
    g = g[g["count"] >= MIN_GROUP] if (g["count"] >= MIN_GROUP).any() else g
    fig = _bar(g["median"], ylabel="median price", horizontal=True)
    return _result("Which property type has the highest median price?", g.round(0), fig,
                   f"{g.index[0]} has the highest median price (${g['median'].iloc[0]:,.0f}, {int(g['count'].iloc[0])} "
                   f"listings); {g.index[-1]} the lowest (${g['median'].iloc[-1]:,.0f}).")


def q_zip_vs_price(df):
    g = df.groupby("zip_code")[TARGET].agg(["median", "count"])
    g = g[g["count"] >= MIN_GROUP].sort_values("median", ascending=False)
    if g.empty:
        g = df.groupby("zip_code")[TARGET].agg(["median", "count"]).sort_values("median", ascending=False)
    top = g.head(10)
    fig = _bar(top["median"].iloc[::-1], ylabel="median price", horizontal=True)
    return _result(f"Which zip codes are the most expensive? (at least {MIN_GROUP} listings)", top.round(0), fig,
                   f"Zip code {top.index[0]} has the highest median price (${top['median'].iloc[0]:,.0f}); "
                   f"zip code {g.index[-1]} the lowest (${g['median'].iloc[-1]:,.0f}).")


def q_bedrooms_vs_price(df):
    g = df.groupby("bedrooms")[TARGET].agg(["median", "count"])
    g = g[g["count"] >= MIN_GROUP] if (g["count"] >= MIN_GROUP).any() else g
    fig = _bar(g["median"], xlabel="bedrooms", ylabel="median price")
    return _result("How does the number of bedrooms affect the median price?", g.round(0), fig,
                   f"Median price goes from ${g['median'].iloc[0]:,.0f} at {g.index[0]} bedrooms to "
                   f"${g['median'].iloc[-1]:,.0f} at {g.index[-1]} bedrooms.")


def q_outliers(df):
    lower, upper = iqr_bounds(df[TARGET].to_numpy())
    mask = (df[TARGET] < lower) | (df[TARGET] > upper)
    table = pd.DataFrame({"lower_limit": [round(lower)], "upper_limit": [round(upper)],
                          "outliers": [int(mask.sum())], "percent": [round(mask.mean() * 100, 2)]})
    fig = Figure(figsize=(7, 3))
    ax = fig.subplots()
    ax.boxplot(df[TARGET], vert=False, flierprops={"markersize": 3})
    ax.set_xlabel("price")
    ax.set_yticks([])
    fig.tight_layout()
    return _result("Are there price outliers?", table, fig,
                   f"{int(mask.sum())} listings ({mask.mean() * 100:.1f}%) are above the IQR limit of "
                   f"${upper:,.0f}. They are kept (flagged), because they are real expensive homes.")


EDA_QUESTIONS = [q_price_distribution, q_size_vs_price, q_type_vs_price,
                 q_zip_vs_price, q_bedrooms_vs_price, q_outliers]


def run_eda(df=None):
    """Run every EDA question. Returns a list of result dicts."""
    df = load_clean_data() if df is None else df
    return [q(df) for q in EDA_QUESTIONS]


def data_summary(df):
    """Quick overview used at the top of the EDA page."""
    return {"rows": int(df.shape[0]), "columns": int(df.shape[1]),
            "missing": int(df.isnull().sum().sum()), "duplicates": int(df.duplicated().sum())}
