"""
ui.py  -  look and feel of the Streamlit dashboard (app.py).

Is file me sirf design hai: colours, CSS, KPI cards, pipeline stepper aur Plotly chart style.
Data / ETL / EDA ka koi logic yahan nahi hai, isliye project ka kaam is se nahi badalta.
"""
import colorsys
import html

import plotly.graph_objects as go
import streamlit as st

LIGHT = dict(bg="#F4F6F9", surface="#FFFFFF", ink="#12222F", muted="#5B6B7A", line="#E1E7EC",
             brand="#0E7C86", brand_soft="#DDF1F2", warm="#E08A1E", good="#1F9D6B", bad="#D64545")
DARK = dict(bg="#0E1A22", surface="#15252F", ink="#E8F1F5", muted="#9BB0BE", line="#243947",
            brand="#3CC4CF", brand_soft="#17363D", warm="#F0A24A", good="#3DC48F", bad="#EF6B6B")


# colour themes: (light brand, light soft, dark brand, dark soft, second colour used in charts)
ACCENTS = {
    "Teal":   ("#0E7C86", "#DDF1F2", "#3CC4CF", "#17363D", "#E08A1E"),
    "Ocean":  ("#1D5FD1", "#E0EAFB", "#6AA2FF", "#1B2D4F", "#E0891E"),
    "Forest": ("#1F7A4D", "#DCF1E5", "#4CC38A", "#173A2A", "#D9822B"),
    "Sunset": ("#D9531E", "#FBE5DA", "#FF8A5C", "#3F2218", "#1F8A9E"),
    "Rose":   ("#C2185B", "#FBE0EA", "#F06292", "#3F1A2B", "#E0891E"),
    "Violet": ("#6D44C9", "#E9E1F8", "#A98BFF", "#2A2147", "#E0891E"),
}
DEFAULT_ACCENT = "Teal"


def mix(a, b, t):
    """Blend colour a towards colour b by t (0..1)."""
    pa = [int(a.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    pb = [int(b.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(pa, pb))


def shade(color, factor):
    """Darken a colour (factor < 1) keeping its hue."""
    h = color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    hh, ss, vv = colorsys.rgb_to_hsv(r, g, b)
    r, g, b = colorsys.hsv_to_rgb(hh, min(1.0, ss * 1.05), vv * factor)
    return "#{:02X}{:02X}{:02X}".format(round(r * 255), round(g * 255), round(b * 255))


def palette():
    """Colours of the chosen colour theme. The dashboard always uses the light design, so the look
    never flips between the first load and a rerun (e.g. after clicking Run pipeline)."""
    name = st.session_state.get("accent", DEFAULT_ACCENT)
    lb, ls, _db, _ds, warm = ACCENTS.get(name, ACCENTS[DEFAULT_ACCENT])
    return {**LIGHT, "brand": lb, "brand_soft": ls, "warm": warm,
            "bg": mix("#FFFFFF", lb, 0.07), "deep": shade(lb, 0.36), "mid": shade(lb, 0.78)}


# ---------------------------------------------------------------- CSS
BASE_PRIMARY = "#0E7C86"          # primaryColor in .streamlit/config.toml (slider colour of Streamlit itself)


def _hue(hex_color):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return colorsys.rgb_to_hsv(r, g, b)[0] * 360


def inject_css():
    p = palette()
    # Streamlit paints sliders with its own primaryColor. We rotate that colour towards the chosen accent.
    light_brand = ACCENTS.get(st.session_state.get("accent", DEFAULT_ACCENT), ACCENTS[DEFAULT_ACCENT])[0]
    hue_shift = round(_hue(light_brand) - _hue(BASE_PRIMARY))
    shade_dark = shade(light_brand, 0.22)
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, button, input, textarea {{ font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif; }}

.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1280px; }}
h1, h2, h3 {{ letter-spacing: -0.02em; }}

/* page header */
.page-head {{ margin-bottom: 1.4rem; }}
.page-head h1 {{ font-size: 2rem; font-weight: 800; margin: 0 0 .25rem 0; padding: 0; color: {p['ink']}; }}
.page-head p {{ color: {p['muted']}; margin: 0; font-size: 1rem; max-width: 62ch; }}
.chips {{ display: flex; flex-wrap: wrap; gap: .5rem; margin-top: .9rem; }}
.chip {{ background: {p['surface']}; border: 1px solid {p['line']}; border-radius: 999px;
         padding: .25rem .8rem; font-size: .82rem; color: {p['muted']}; }}
.chip b {{ color: {p['ink']}; font-weight: 600; }}
.chip.ok {{ background: {p['brand_soft']}; border-color: transparent; color: {p['brand']}; }}
.chip.ok b {{ color: {p['brand']}; }}

/* KPI cards */
.kpi {{ background: {p['surface']}; border: 1px solid {p['line']}; border-radius: 14px;
        padding: 1rem 1.1rem; height: 100%; }}
.kpi-label {{ color: {p['muted']}; font-size: .85rem; font-weight: 500; }}
.kpi-value {{ color: {p['ink']}; font-size: 1.75rem; font-weight: 800; letter-spacing: -0.02em; margin-top: .15rem; }}
.kpi-note {{ color: {p['muted']}; font-size: .78rem; margin-top: .2rem; }}
.stPills, [data-testid="stPills"] {{ margin-top: .8rem; }}
.kpi.accent {{ border-left: 4px solid {p['brand']}; }}

/* pipeline stepper (the one signature element) */
.stepper {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: .75rem; margin: 0 0 1.4rem 0; }}
.step {{ position: relative; background: {p['surface']}; border: 1px solid {p['line']}; border-radius: 14px; padding: .9rem 1rem; }}
.step:not(:last-child)::after {{ content: ""; position: absolute; right: -.75rem; top: 50%; width: .75rem; height: 2px; background: {p['brand']}; }}
.step-top {{ display: flex; align-items: center; gap: .55rem; font-weight: 700; color: {p['ink']}; }}
.step-dot {{ width: 1.5rem; height: 1.5rem; border-radius: 50%; background: {p['brand']}; color: #fff;
             display: inline-flex; align-items: center; justify-content: center; font-size: .78rem; font-weight: 700; }}
.step-dot.warn {{ background: {p['warm']}; }}
.step-num {{ font-size: 1.35rem; font-weight: 800; color: {p['ink']}; margin-top: .45rem; }}
.step-sub {{ font-size: .78rem; color: {p['muted']}; }}

/* insight / finding callout */
.finding {{ background: {p['brand_soft']}; border-radius: 12px; padding: .8rem 1rem; color: {p['ink']}; font-size: .95rem; }}

/* section titles */
.section-title {{ font-size: 1.15rem; font-weight: 700; margin: 1.6rem 0 .6rem 0; color: {p['ink']}; }}
.section-sub {{ color: {p['muted']}; font-size: .88rem; margin: -.4rem 0 .8rem 0; }}


/* page background follows the colour theme */
.stApp, [data-testid="stAppViewContainer"] {{ background: {p['bg']} !important; }}
[data-testid="stHeader"] {{ background: transparent; }}

/* hero banner (every page header) */
.page-head {{ background: linear-gradient(120deg, {p['deep']} 0%, {p['mid']} 55%, {p['brand']} 100%);
              border-radius: 18px; padding: 1.7rem 2rem 1.5rem 2rem; margin-bottom: 1.5rem;
              box-shadow: 0 8px 24px -12px {p['deep']}; }}
.page-head h1 {{ color: #FFFFFF !important; }}
.page-head p {{ color: rgba(255,255,255,.86) !important; }}
.page-head .chip {{ background: rgba(255,255,255,.16); border-color: rgba(255,255,255,.28); color: rgba(255,255,255,.9); }}
.page-head .chip b {{ color: #FFFFFF; }}
.page-head .chip.ok {{ background: #FFFFFF; color: {p['deep']}; border-color: #FFFFFF; }}
.page-head .chip.ok b {{ color: {p['deep']}; }}

/* cards get a soft shadow so they lift off the tinted page */
.kpi, .step {{ box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 6px 16px -10px {p['deep']}; }}
[data-testid="stPlotlyChart"] {{ background: {p['surface']}; border: 1px solid {p['line']}; border-radius: 14px;
                                 padding: .4rem .5rem; box-shadow: 0 6px 16px -12px {p['deep']}; }}

/* coloured sidebar */
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {p['deep']} 0%, {shade_dark} 100%) !important; border-right: none; }}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *, [data-testid="stSidebar"] [data-testid="stCaptionContainer"] *,
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] * {{ color: rgba(255,255,255,.92); }}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {{ color: rgba(255,255,255,.62); }}
[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,.18); }}
[data-testid="stSidebar"] svg {{ color: rgba(255,255,255,.92); }}
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {{ border-radius: 10px; }}
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover {{ background: rgba(255,255,255,.10); }}
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {{ background: rgba(255,255,255,.20); }}
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] * {{ color: #FFFFFF; font-weight: 700; }}
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {{ background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.35); }}
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] * {{ color: #FFFFFF; }}
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {{ background: rgba(255,255,255,.18); }}
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {{ background: #FFFFFF; border-color: #FFFFFF; }}
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] * {{ color: {p['deep']}; font-weight: 700; }}
/* colour-theme dropdown: white box, dark text (always readable) */
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"], [data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {{ background: #FFFFFF !important; }}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"] *, [data-testid="stSidebar"] [data-testid="stSelectbox"] input,
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] * {{ color: #12222F !important; -webkit-text-fill-color: #12222F !important; }}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"] svg {{ color: #12222F !important; }}
[data-testid="stSidebar"] [data-testid="stSelectbox"] label svg {{ color: rgba(255,255,255,.92) !important; }}
[role="listbox"], [role="listbox"] * {{ color: #12222F !important; }}
[role="listbox"] {{ background: #FFFFFF !important; }}
[data-testid="stSidebar"] .chip.ok {{ background: rgba(255,255,255,.16); color: #FFFFFF; }}
[data-testid="stSidebar"] .chip.ok b {{ color: #FFFFFF; }}

/* native widgets follow the chosen accent */
button[data-testid="stBaseButton-primary"], .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"],
button[data-testid="stBaseButton-primaryFormSubmit"] {{ background-color: {p['brand']}; border-color: {p['brand']}; color: #fff; }}
button[data-testid="stBaseButton-primary"]:hover, button[data-testid="stBaseButton-primaryFormSubmit"]:hover {{ filter: brightness(1.08); }}
[data-baseweb="slider"] [role="slider"] {{ background-color: {p['brand']} !important; }}
[data-testid="stSlider"] [role="group"] > [data-orientation="horizontal"] {{ filter: hue-rotate({hue_shift}deg); }}
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBar"] {{ color: {p['muted']} !important; }}
[data-baseweb="tab-highlight"] {{ background-color: {p['brand']} !important; }}
[data-baseweb="tab-list"] button[aria-selected="true"] {{ color: {p['brand']} !important; }}
[data-baseweb="tag"] {{ background-color: {p['brand']} !important; color: #fff !important; }}
[data-testid="stPills"] button[aria-checked="true"], [data-testid="stPills"] button[aria-pressed="true"] {{ background-color: {p['brand_soft']}; border-color: {p['brand']}; color: {p['brand']}; }}
a {{ color: {p['brand']}; }}

/* native widgets */
div[data-testid="stTabs"] button[role="tab"] {{ font-weight: 600; }}
.stButton > button, .stDownloadButton > button {{ border-radius: 10px; font-weight: 600; }}
[data-testid="stDataFrame"] {{ border: 1px solid {p['line']}; border-radius: 12px; overflow: hidden; }}
[data-testid="stExpander"] {{ border-radius: 12px; }}
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"] .chart-card) {{ border-radius: 14px; }}

@media (max-width: 900px) {{
  .stepper {{ grid-template-columns: repeat(2, 1fr); }}
  .step:not(:last-child)::after {{ display: none; }}
  .page-head h1 {{ font-size: 1.6rem; }}
}}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- small building blocks
def page_header(title, subtitle, chips=None):
    chip_html = "".join(f'<span class="chip{" ok" if ok else ""}">{html.escape(label)} <b>{html.escape(value)}</b></span>'
                        for label, value, ok in (chips or []))
    st.markdown(f'<div class="page-head"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p>'
                f'{f"<div class=chips>{chip_html}</div>" if chip_html else ""}</div>', unsafe_allow_html=True)


def section(title, sub=None):
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    if sub:
        st.markdown(f'<div class="section-sub">{html.escape(sub)}</div>', unsafe_allow_html=True)


def kpi(col, label, value, note="", accent=False):
    col.markdown(f'<div class="kpi{" accent" if accent else ""}"><div class="kpi-label">{html.escape(label)}</div>'
                 f'<div class="kpi-value">{html.escape(str(value))}</div>'
                 f'<div class="kpi-note">{html.escape(note)}</div></div>', unsafe_allow_html=True)


def finding(text):
    st.markdown(f'<div class="finding"><b>Finding:</b> {html.escape(text)}</div>', unsafe_allow_html=True)


def stepper(report):
    """Extract -> Transform -> Validate -> Load with the real row counts of the last run."""
    ex, tr, va, lo = report["extract"], report["transform"], report["validate"], report["load"]
    steps = [
        ("Extract", f"{ex['rows']:,} rows", f"{ex['columns']} columns from the API", False),
        ("Transform", f"{tr['rows_out']:,} rows", f"{tr['columns_in']} to {tr['columns_out']} columns", False),
        ("Validate", f"{va['passed']:,} passed", f"{va['failed']:,} rejected", va["failed"] > 0),
        ("Load", f"{lo['rows_loaded']:,} rows", f"saved to {lo['csv_file']}", False),
    ]
    cells = "".join(
        f'<div class="step"><div class="step-top"><span class="step-dot{" warn" if warn else ""}">{i}</span>{name}</div>'
        f'<div class="step-num">{num}</div><div class="step-sub">{html.escape(sub)}</div></div>'
        for i, (name, num, sub, warn) in enumerate(steps, 1))
    st.markdown(f'<div class="stepper">{cells}</div>', unsafe_allow_html=True)


def empty_state(message):
    st.markdown(f'<div class="kpi" style="text-align:center;padding:2.2rem 1rem;">'
                f'<div class="kpi-value" style="font-size:1.25rem">No data yet</div>'
                f'<div class="kpi-note" style="font-size:.95rem;margin-top:.4rem">{html.escape(message)}</div></div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------- charts
def style(fig, height=340, legend=False):
    """Apply the dashboard look to any Plotly figure."""
    p = palette()
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=28, b=8), showlegend=legend,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", color=p["ink"], size=12),
        colorway=[p["brand"], p["warm"], p["good"], p["bad"]],
        hoverlabel=dict(bgcolor=p["surface"], font_color=p["ink"], bordercolor=p["line"]),
    )
    fig.update_xaxes(gridcolor=p["line"], zerolinecolor=p["line"], linecolor=p["line"])
    fig.update_yaxes(gridcolor=p["line"], zerolinecolor=p["line"], linecolor=p["line"])
    return fig


def _new_width_api():
    """Streamlit 1.50+ uses width="stretch"; older versions use use_container_width=True."""
    try:
        major, minor = (int(x) for x in st.__version__.split(".")[:2])
        return (major, minor) >= (1, 50)
    except ValueError:
        return False


_WIDTH = {"width": "stretch"} if _new_width_api() else {"use_container_width": True}


def show(fig):
    """st.plotly_chart full width (works on old and new Streamlit versions)."""
    st.plotly_chart(fig, config={"displaylogo": False}, **_WIDTH)


def table(data, **kwargs):
    """st.dataframe full width (works on old and new Streamlit versions)."""
    st.dataframe(data, **_WIDTH, **kwargs)


def money(x):
    x = float(x)
    return f"${x / 1e6:.2f}M" if abs(x) >= 1e6 else f"${x / 1e3:,.0f}K" if abs(x) >= 1e4 else f"${x:,.0f}"
