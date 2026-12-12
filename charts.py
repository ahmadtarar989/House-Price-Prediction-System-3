"""
charts.py  -  interactive Plotly charts for the dashboard.

Yeh sirf dikhane ke liye hain. Asal EDA (tables + findings) ab bhi eda/analysis.py me hai;
yahan wohi numbers Plotly se hover / zoom wale charts me dikhaye jaty hain.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from ui import money, palette, style

TARGET = "price"


def price_histogram(df):
    p = palette()
    med, mean = df[TARGET].median(), df[TARGET].mean()
    cap = float(df[TARGET].quantile(0.99))
    fig = px.histogram(df[df[TARGET] <= cap], x=TARGET, nbins=40, labels={TARGET: "Price"})
    fig.update_traces(marker_color=p["brand"], hovertemplate="Price $%{x}<br>%{y} listings<extra></extra>")
    fig.add_vline(x=med, line_color=p["warm"], line_dash="dash", annotation_text=f"Median {money(med)}",
                  annotation_position="top left", annotation_font_color=p["warm"])
    fig.add_vline(x=mean, line_color=p["bad"], line_dash="dot", annotation_text=f"Mean {money(mean)}",
                  annotation_position="top right", annotation_font_color=p["bad"])
    fig.update_yaxes(title="Listings")
    # zoom to the 99th percentile so the few very expensive homes do not squash the chart
    fig.update_xaxes(title="Price (axis stops at the 99th percentile)", tickprefix="$",
                     range=[0, cap * 1.05])
    return style(fig)


def size_vs_price(df, color=None, max_points=2500):
    p = palette()
    d = df.sample(min(len(df), max_points), random_state=1)
    if color:
        order = [str(v) for v in sorted(d[color].unique())]
        d = d.assign(**{color: d[color].astype(str)})
        fig = px.scatter(d, x="square_footage", y=TARGET, color=color, opacity=0.6,
                         category_orders={color: order}, color_discrete_sequence=px.colors.qualitative.Safe,
                         hover_data=["zip_code", "bedrooms", "bathrooms"])
    else:
        fig = px.scatter(d, x="square_footage", y=TARGET, opacity=0.45,
                         hover_data=["zip_code", "bedrooms", "bathrooms"])
        fig.update_traces(marker=dict(color=p["brand"], size=6))
    slope, intercept = np.polyfit(df["square_footage"], df[TARGET], 1)
    xs = np.array([df["square_footage"].min(), df["square_footage"].max()])
    fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines", name="Trend",
                             line=dict(color=p["warm"], width=3)))
    fig.update_xaxes(title="Square footage")
    fig.update_yaxes(title="Price", tickprefix="$")
    return style(fig, height=380, legend=bool(color))


def bar_from_table(tbl, value_col="median", horizontal=True, x_title="", y_title="Median price", height=340):
    """Bar chart from the EDA result tables (index = category)."""
    p = palette()
    labels = tbl.index.astype(str)
    vals = tbl[value_col]
    if horizontal:
        fig = go.Figure(go.Bar(x=vals, y=labels, orientation="h", marker_color=p["brand"],
                               hovertemplate="%{y}<br>$%{x:,.0f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", type="category", title=x_title)
        fig.update_xaxes(title=y_title, tickprefix="$")
    else:
        fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=p["brand"],
                               hovertemplate="%{x}<br>$%{y:,.0f}<extra></extra>"))
        fig.update_xaxes(title=x_title, type="category")
        fig.update_yaxes(title=y_title, tickprefix="$")
    return style(fig, height=height)


def price_boxplot(df):
    p = palette()
    fig = px.box(df, x=TARGET, points="outliers")
    fig.update_traces(marker=dict(color=p["warm"], size=4), line_color=p["brand"], fillcolor=p["brand_soft"])
    fig.update_xaxes(title="Price", tickprefix="$")
    return style(fig, height=260)


def monthly_median(df):
    p = palette()
    m = df.groupby(df["listed_date"].dt.to_period("M").dt.to_timestamp())[TARGET].agg(["median", "count"]).reset_index()
    fig = go.Figure(go.Scatter(x=m["listed_date"], y=m["median"], mode="lines+markers",
                               line=dict(color=p["brand"], width=3), marker=dict(size=7),
                               customdata=m["count"],
                               hovertemplate="%{x|%b %Y}<br>Median $%{y:,.0f}<br>%{customdata} listings<extra></extra>"))
    fig.update_yaxes(title="Median price", tickprefix="$")
    fig.update_xaxes(title="")
    return style(fig)


def median_by(df, col, top=None, sort_by_key=False, min_count=5):
    g = df.groupby(col)[TARGET].agg(["median", "count"])
    g = g[g["count"] >= min_count] if (g["count"] >= min_count).any() else g
    g = g.sort_index() if sort_by_key else g.sort_values("median", ascending=False)
    return g.head(top) if top else g


def group_chart(result, agg, value_col, group_col):
    """Chart for the Explorer 'Group by' tool. result = pandas Series."""
    p = palette()
    fig = go.Figure(go.Bar(x=result.index.astype(str), y=result.values, marker_color=p["brand"],
                           hovertemplate="%{x}<br>%{y:,.2f}<extra></extra>"))
    fig.update_xaxes(title=group_col, type="category")
    fig.update_yaxes(title=f"{agg} of {value_col}")
    return style(fig, height=330)
