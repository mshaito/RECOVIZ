# BEGINNER READING GUIDE (RECOVIZ 2.1.4). Run this file with streamlit run recoviz_v2.py, not by
# executing individual functions. Streamlit reruns the script from top to bottom after most widget
# interactions. Start by reading the imports, data loaders, feature builder, ranking functions,
# then the page router at the bottom. The seven page functions connect the calculations to the
# interface. A DataFrame is a table, a Series is a single labelled column, and a NumPy array is a
# numerical grid. FIPS is a five-character county identifier; keep leading zeros. X is normally
# the standardized county-by-feature matrix, with county FIPS as its row index. A focus county is
# the county the user selects; peers are other counties ranked by distance. NaN means missing
# numeric data, not zero. Comments explain the existing program only; they do not change
# execution.
# RECOVIZ 2.1.4 | Beginner-documented interface edition
# Read README.md, USER_GUIDE.md and DEVELOPER_GUIDE.md before modifying the application.
# Comments describe the current implementation; the historical header below is retained for provenance.
# ─────────────────────────────────────────────────────────────────────────────
# recoviz_v2.py — RECOVIZ (Overview • Peer Finder • 2D Explorer • Clustering)
# Production version – 2025-11-08 (refined, final)
# - Safe popover wrapper (works across Streamlit versions)
# - ℹ️ icons render without pill background or chevron
# - About only on Overview
# - Full data loaders (NYT/ILI/CHR/Gazetteer) with fallbacks
# - Peer Finder: state filter + optional in-state peers only
# - 2D Projection (UMAP/PCA), HDBSCAN/KMeans
# - Per-cap normalization, coverage filter, alignment window
# - Time-series overlay (cases+deaths) for focus vs peers
# - Overview peers CSV download
# - Figure export buttons (PNG/SVG/PDF) via Kaleido
# - Unique widget keys
# - NEW (2025-11-08): Removed sidebar info boxes for sections; added per-page ℹ️ beside titles
# ─────────────────────────────────────────────────────────────────────────────

# Allows modern type annotations to be stored without immediately evaluating their types. Type
# hints describe expected inputs and outputs; they do not validate values at runtime.
from __future__ import annotations

# Path objects make file paths portable between a Mac, Windows and the Linux cloud server.
from pathlib import Path
# A dataclass is a convenient way to define a class that mainly stores data. Some imports remain
# from older releases.
from dataclasses import dataclass
# These names describe expected data structures, such as a list or a value that may be None.
from typing import List, Tuple, Optional
from datetime import date, timedelta
# A context manager supports the with statement and handles entering and leaving a block.
from contextlib import contextmanager
import io, hashlib

# NumPy performs numerical array operations; broadcasting lets one county vector be compared with
# every row at once.
import numpy as np
# Pandas reads CSV files and provides labelled tables, joins, grouping and missing-value
# operations.
import pandas as pd
# Streamlit creates the browser interface from Python code. The alias st is used throughout the
# file.
import streamlit as st
# Plotly Express makes common charts from tables; graph_objects provides finer control over traces
# and layout.
import plotly.express as px
import plotly.graph_objects as go
# RECOVIZ 2.1.4: explicit chart styling, independent of Streamlit theme.
import plotly.io as pio
pio.templates.default = "plotly_white"
px.defaults.template = "plotly_white"
_CLUSTER_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#6A3D9A", "#8C564B", "#B59B00", "#17BECF", "#E377C2", "#505050"]

def _cluster_style(labels):
    order = sorted(set(map(str, labels)), key=int)
    palette = _CLUSTER_COLORS + list(px.colors.qualitative.Dark24)
    return order, {label: ("#999999" if label == "-1" else palette[int(label) % len(palette)]) for label in order}

def _projection_style(fig, method):
    fig.update_layout(template="plotly_white", paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(color="#263746"), legend_title_text="Cluster" if any(t.legendgroup not in (None, "", "Other", "Focused") for t in fig.data) else "Selection")
    fig.update_xaxes(title_text=f"{method} Dimension 1", zeroline=False, showgrid=True, gridcolor="#E6E6E6", automargin=True)
    fig.update_yaxes(title_text=f"{method} Dimension 2", zeroline=False, showgrid=True, gridcolor="#E6E6E6", automargin=True)
    return fig

def _county_labels(gaz, ids):
    names = gaz.drop_duplicates("GEOID").copy()
    names["GEOID"] = names["GEOID"].astype(str).str.zfill(5)
    lookup = dict(zip(names["GEOID"], names["NAME"].astype(str) + ", " + names["USPS"].astype(str)))
    return [lookup.get(str(fid).zfill(5), str(fid).zfill(5)) for fid in ids]

def _publication_figure(fig):
    # Convert Cartesian WebGL traces to SVG traces for true vector scatter exports.
    spec = fig.to_dict()
    for trace in spec["data"]:
        if trace.get("type") == "scattergl":
            trace["type"] = "scatter"
    return go.Figure(spec)


# Optional libraries (graceful fallbacks)
# Optional dependencies are imported inside try/except blocks so a missing package does not
# necessarily prevent the entire app from starting. HAS_ flags are checked by later code.
try: import requests
except Exception: requests = None
try: import umap; HAS_UMAP = True
except Exception: HAS_UMAP = False
try: from sklearn.decomposition import PCA; HAS_PCA = True
except Exception: HAS_PCA = False
try: from sklearn.cluster import KMeans; HAS_KMEANS = True
except Exception: HAS_KMEANS = False
try: import hdbscan; HAS_HDBSCAN = True
except Exception: HAS_HDBSCAN = False
try: import faiss; HAS_FAISS = True
except Exception: HAS_FAISS = False
try: import kaleido; HAS_KALEIDO = True
except Exception: HAS_KALEIDO = False
try: from sklearn.preprocessing import StandardScaler; HAS_SCALER = True
except Exception: HAS_SCALER = False

# Configure the page before drawing widgets. Wide layout gives charts and tables more horizontal
# space.
st.set_page_config(page_title="RECOVIZ — Recommender System for Comparative Mapping",
                   layout="wide")

# ─────────────────────────────────────────────────────────────────────────────
# Popover fallback wrapper
# ─────────────────────────────────────────────────────────────────────────────
# Compatibility wrapper for contextual help. Use the native popover when available, otherwise an
# expander.
# BEGINNER: def defines a reusable function. Inputs: label. Indented statements form its body;
# return (when present) sends the result back to the caller.
@contextmanager
def safe_popover(label: str):
    """Use st.popover if available; fall back to st.expander on older Streamlit."""
    # getattr checks whether the installed Streamlit exposes popover. The default None avoids an
    # AttributeError.
    pop = getattr(st, "popover", None)
    if callable(pop):
        with pop(label):
            yield
    else:
        with st.expander(label, expanded=False):
            yield

# ─────────────────────────────────────────────────────────────────────────────
# Globals / constants
# ─────────────────────────────────────────────────────────────────────────────

# __file__ is the path of this Python script. resolve() makes it absolute and parent finds its
# containing directory.
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
# Create the data directory if it does not exist. exist_ok=True avoids an error when it is already
# present.
DATA_DIR.mkdir(parents=True, exist_ok=True)

GAZ_LOCAL_SAMEFOLDER = BASE_DIR / "2023_Gaz_counties_national.txt"
GAZ_LOCAL_DATADIR   = DATA_DIR / "2023_Gaz_counties_national.txt"

DEFAULT_HEIGHT  = 480
SQM_PER_SQMI    = 2_589_988.110336
START_SUNDAY    = pd.Timestamp("2020-01-26")

# Derive deterministic widget keys from section, label and suffix to avoid duplicate Streamlit
# widget IDs.
# BEGINNER: def defines a reusable function. Inputs: prefix, label, extra. Indented statements
# form its body; return (when present) sends the result back to the caller.
def _unique_key(prefix: str, label: str, extra: str = "") -> str:
    # Session state is a per-user dictionary-like store that survives Streamlit reruns. get
    # supplies a default if the key is absent.
    nav = st.session_state.get("active_analysis", st.session_state.get("nav_section", "Overview"))
    base = f"{prefix}::{nav}::{label}::{extra}"
    # An f-string inserts calculated values inside braces. Hashing the widget identity produces a
    # compact key, not a security credential.
    return f"k_{hashlib.md5(base.encode()).hexdigest()[:10]}"

# Sidebar info (kept as constants for reuse in-page)
# A dictionary maps internal setting names to user-facing help text; edit the values to change
# explanations, not calculations.
HELPER_INFO = {
    "focus_weeks": "Choose how many trailing weeks of data to include in the analysis window.",
    "align_mode": "Align the analysis window to the latest available week or pick a specific Sunday.",
    "align_date": "Select the Sunday that will serve as the end of the analysis window.",
    "percap": "Normalize weekly cases & deaths per 100,000 population for fair comparisons.",
    "coverage": "Filter out counties with insufficient data coverage (0–1).",
    "k_neighbors": "How many peer counties to recommend for the selected county.",
    "proj_method": "How high-dimensional features are projected to 2D (UMAP or PCA).",
    "use_hdb": "If available, apply HDBSCAN clustering on the 2D projection.",
    "state_filter": "Limit the county picker (and optionally the peer search) to one state.",
    "limit_peers_state": "If enabled, recommended peers are searched only within the selected state.",
}

# Section guides used in sidebar popovers and page headers.
# Keep navigation labels and explanations in one dictionary so sidebar and page-header help can
# share them.
NAV_INFO = {
    "Overview": "View the available data coverage and find counties most similar to your selected county. Use the sidebar to configure the analysis window, preprocessing and peer count.",
    "Peer Finder": "Find similar counties using weighted features and your selected distance metric. Inspect feature contributions, compare county characteristics, and explore weekly disease trends and peer locations.",
    "2D Explorer": "Explore county similarity in two dimensions using PCA or UMAP. Highlight a focus county or restrict the view to nearby counties in feature space. Axes are not geographic coordinates.",
    "Clustering": "Explore groups of counties based on Gazetteer features using dimensionality reduction and K-Means. Optional HDBSCAN on recommendation features is available in the 2D Explorer. Clusters are exploratory, not clinical classifications.",
    "Temporal Explorer": "Compare complete weekly disease trajectories using Dynamic Time Warping (DTW). Choose an available outcome, a maximum alignment shift, and whether to compare shape only. This is not forecasting.",
    "Robustness Analysis": "Test peer membership and ordering under changes in feature weights, distance metrics, or observation windows. Stability is not accuracy.",
    "Research & Evaluation": "Generate downloadable research tables for dataset characteristics, distance-metric agreement, clustering quality and PCA/UMAP projection quality. Results provide internal validation, not external recommendation accuracy.",
}

# Practical steps shared by the sidebar and page-header information buttons.
NAV_STEPS = {
    'Overview': ' **How to use:** Set the dates, coverage and peer count, then select a county. **Interpretation:** Lower distance means a closer weighted match, not a geographic neighbor.',
    'Peer Finder': ' **How to use:** Choose the county and optional state scope, set weights and metric, then select a peer to explain. **Interpretation:** Contributions describe dissimilarity; maps show locations, not causal relationships.',
    '2D Explorer': ' **How to use:** Select PCA or UMAP and a focus county; optionally enable focus view or HDBSCAN. **Interpretation:** Nearby points suggest similar profiles, but projection can distort distances.',
    'Clustering': ' **How to use:** Select PCA or UMAP and a county to highlight. **Interpretation:** The displayed K-Means groups are based on projected geographic features, not necessarily disease similarity.',
    'Temporal Explorer': ' **How to use:** Choose an outcome, shift limit and shape-only option, then click Run temporal matching. **Interpretation:** Smaller DTW distance means closer aligned trajectories under the chosen settings.',
    'Robustness Analysis': ' **How to use:** Select a county, sensitivity method and settings, then run the analysis. Weight sensitivity requires at least two positively weighted groups. **Interpretation:** Higher overlap and retention indicate stability under tested perturbations only.',
    'Research & Evaluation': ' **How to use:** Set your analysis configuration, choose a county, then generate evaluation tables and download the CSVs. **Interpretation:** Compare metrics under consistent settings; internal agreement and quality do not establish real-world accuracy.',
}
# Keep navigation labels and explanations in one dictionary so sidebar and page-header help can
# share them.
NAV_INFO = {name: description + NAV_STEPS[name] for name, description in NAV_INFO.items()}

# Five main workspaces keep the sidebar short. The two grouped workspaces
# offer a second selection in the main panel, so only one analysis runs at a time.
# The original page functions are reused rather than duplicating their calculations.
WORKSPACE_PAGES = {
    "Overview": ("Overview",),
    "Peer Finder": ("Peer Finder",),
    "County Explorer": ("2D Explorer", "Clustering"),
    "Temporal Explorer": ("Temporal Explorer",),
    "Research & Evaluation": ("Robustness Analysis", "Research & Evaluation"),
}
WORKSPACE_HELP = {
    "Overview": NAV_INFO["Overview"],
    "Peer Finder": NAV_INFO["Peer Finder"],
    "County Explorer": "Choose 2D Explorer for recommendation-feature projections or Clustering for geographic groups. These analyses use different features.",
    "Temporal Explorer": NAV_INFO["Temporal Explorer"],
    "Research & Evaluation": "Choose Robustness Analysis to test recommendation sensitivity or Evaluation Tables to generate internal research metrics and CSV files.",
}


# Feature glossary
FEATURE_INFO = {
    "gaz_aland": "Land area (sq meters).",
    "gaz_awater": "Water area (sq meters).",
    "gaz_aland_sqmi": "Land area (sq miles).",
    "gaz_awater_sqmi": "Water area (sq miles).",
    "gaz_intptlat": "Latitude.",
    "gaz_intptlong": "Longitude.",
}

# ─────────────────────────────────────────────────────────────────────────────
# UI styling (ℹ️ icon cleanup + mobile tip)
# ─────────────────────────────────────────────────────────────────────────────
# This call renders a multi-line string. CSS controls visual appearance; it does not calculate any
# epidemiological results.
st.markdown("""
<style>
@media (min-width:768px){ .mobile-tip{ display:none; } }
@media (max-width:767px){ .mobile-tip{ display:block; } }
.mobile-tip{
  background:#eaf4ff; border:1px solid #cde3ff;
  padding:12px 14px; border-radius:8px; margin:8px 0 6px 0; font-size:0.95rem;
}
/* ℹ️ popover button: transparent, no border, no chevron */
[data-testid="stPopoverButton"],
[data-testid="stPopover"] > div > button {
  background: transparent !important;
  box-shadow: none !important;
  border: none !important;
  padding: 0.15rem !important;
  margin: 0 !important;
}
[data-testid="stPopoverButton"]:hover,
[data-testid="stPopover"] > div > button:hover {
  background: transparent !important;
}
[data-testid="stPopoverButton"] svg:nth-of-type(2),
[data-testid="stPopover"] > div > button svg:nth-of-type(2) {
  display: none !important;
}
/* Expander fallback (no background/arrow) */
[data-testid="stExpander"] > details > summary {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0.1rem !important;
  margin: 0 !important;
}
[data-testid="stExpander"] summary svg { display: none !important; }
</style>
<div class="mobile-tip">📱 <b>Tip:</b> Tap the <b>&raquo;</b> icon (top-left) to open the sidebar.</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# UI helpers
# ─────────────────────────────────────────────────────────────────────────────
# Render the release title, page name and contextual instructions.
# BEGINNER: This is a page-rendering function, called by the router when its section is selected.
# It reads the current settings, creates widgets and sends results to the browser. Defining it
# does not immediately run its body.
def app_branding():
    # Shared branding is displayed on every page, following the STPH-Viz layout.
    st.title("🧭 RECOVIZ: Explainable Public Health Visual Analytics")
    st.markdown("*County recommendations, temporal similarity and robustness analysis*")
    st.markdown("👨‍💻 **Developed by [Mohammad Shaito, Ph.D.](https://sites.google.com/view/mohammad-shaito/home)**")
    st.caption("Version 2.1.4 | Historical U.S. county data")

def page_header(section_name: str):
    col_h, col_i = st.columns([0.9, 0.1])
    with col_h:
        st.header(section_name)
    with col_i:
        info_text = NAV_INFO.get(section_name, "")
        if info_text:
            with safe_popover("ℹ️"):
                st.markdown(info_text)

# Render the common heading before county selection.
# BEGINNER: def defines a reusable function. This function takes no explicit arguments. Indented
# statements form its body; return (when present) sends the result back to the caller.
def county_picker_heading():
    st.subheader("Choose a county")

# Pair a Streamlit control with a separate help popover. Forward widget options unchanged.
# BEGINNER: def defines a reusable function. Inputs: label, control_fn, info_text. Indented
# statements form its body; return (when present) sends the result back to the caller.
def option_with_info(label: str, control_fn, info_text: str, **kwargs):
    if "key" not in kwargs:
        kwargs["key"] = _unique_key("widget", label)
    col_ctrl, col_info = st.columns([0.92, 0.08])
    with col_ctrl:
        value = control_fn(label, **kwargs)
    with col_info:
        with safe_popover("ℹ️"):
            st.markdown(info_text)
    return value

# Explain geographic feature identifiers to users before projection or clustering.
# BEGINNER: def defines a reusable function. Inputs: features. Indented statements form its body;
# return (when present) sends the result back to the caller.
def feature_glossary_ui(features: list[str]) -> None:
    try:
        ncols = min(3, max(1, len(features)))
        cols = st.columns(ncols)
        for i, feat in enumerate(features):
            with cols[i % ncols]:
                lbl = f"ℹ️ {feat}"
                with safe_popover(lbl):
                    st.markdown(f"**{feat}**  \n{FEATURE_INFO.get(feat, 'No description available.')}")
    except Exception:
        with st.expander("ℹ️ Feature glossary", expanded=False):
            for feat in features:
                st.markdown(f"**{feat}** — {FEATURE_INFO.get(feat, 'No description available.')}")

# ─────────────────────────────────────────────────────────────────────────────
# Networking helper
# ─────────────────────────────────────────────────────────────────────────────
# Fetch the fallback NYT source into the local data directory; callers handle failure.
# BEGINNER: def defines a reusable function. Inputs: url, dest. Indented statements form its body;
# return (when present) sends the result back to the caller.
def _download_csv(url: str, dest: Path) -> Optional[Path]:
    if dest.exists(): return dest
    if requests is None: return None
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        dest.write_bytes(r.content)
        return dest
    except Exception:
        return None

# ─────────────────────────────────────────────────────────────────────────────
# Loaders
# ─────────────────────────────────────────────────────────────────────────────
# Treat FIPS as identifiers, not numbers. Preserve leading zeros and reject nonnumeric or
# oversized IDs.
# BEGINNER: def defines a reusable function. Inputs: values. Indented statements form its body;
# return (when present) sends the result back to the caller.
def normalize_fips(values):
    """Preserve leading zeros, accept integer-like CSV values, reject invalid IDs."""
    # Convert identifiers to strings before trimming whitespace and removing a spreadsheet-style
    # .0 suffix.
    x = values.astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    # where keeps values satisfying the regular expression and makes others missing. zfill(5)
    # turns 1001 into 01001.
    return x.where(x.str.fullmatch(r"[0-9]{1,5}", na=False)).str.zfill(5)


# Normalize schema, parse dates, align to Sundays, preserve missing mortality and reject
# duplicate county-week keys.
# BEGINNER: def defines a reusable function. Inputs: frame. Indented statements form its body;
# return (when present) sends the result back to the caller.
def clean_nyt_weekly(frame):
    """Validate observations and align recorded week labels to Sunday."""
    # Work on a copy so cleaning does not unexpectedly change the caller's DataFrame.
    frame = frame.copy()
    frame.columns = frame.columns.str.strip().str.lower()
    frame = frame.rename(columns={"fips": "FIPS"})
    # A set stores unique names. issubset checks whether every required column is present before
    # accessing it.
    required = {"FIPS", "week_end", "cases"}
    if not required.issubset(frame.columns):
        raise ValueError(f"NYT weekly data missing columns: {sorted(required - set(frame.columns))}")
    frame["FIPS"] = normalize_fips(frame["FIPS"])
    # Parse date strings, replacing invalid dates with NaT (missing timestamp). Convert UTC
    # timestamps to timezone-naive normalized dates.
    dates = pd.to_datetime(frame["week_end"], errors="coerce", format="mixed", utc=True).dt.tz_convert(None).dt.normalize()
    # weekday uses Monday=0 and Sunday=6. The modulo expression gives zero extra days for a Sunday
    # and otherwise moves to the upcoming Sunday.
    frame["week_end"] = dates + pd.to_timedelta((6 - dates.dt.weekday) % 7, unit="D")
    # Mortality is optional. Create an explicitly missing column rather than inventing zero
    # deaths.
    if "deaths" not in frame:
        frame["deaths"] = np.nan
    for col in ("cases", "deaths"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    # Discard rows missing identifiers, dates or case observations; a missing death value alone
    # does not discard the row here.
    frame = frame.dropna(subset=["FIPS", "week_end", "cases"])
    frame = frame.loc[frame["week_end"] >= START_SUNDAY, ["FIPS", "week_end", "cases", "deaths"]].copy()
    # A county-week pair should occur only once. Reject duplicates rather than silently double-
    # counting observations.
    if frame.duplicated(["FIPS", "week_end"]).any():
        raise ValueError("Duplicate county/week records after Sunday alignment; check weekly source dates.")
    return frame


# Read county metadata and geographic centers from the local Census file. Normalize county IDs
# for joins.
# BEGINNER: This function prepares a dataset for other parts of the program. The cache_data
# decorator above a loader lets Streamlit reuse its result instead of reading the same file on
# every interaction.
@st.cache_data(show_spinner=False)
def load_gazetteer() -> pd.DataFrame:
    # Choose the same-folder Gazetteer if present, otherwise use the data directory.
    p = (GAZ_LOCAL_SAMEFOLDER if GAZ_LOCAL_SAMEFOLDER.exists() else GAZ_LOCAL_DATADIR)
    if not p.exists():
        raise FileNotFoundError("Place `2023_Gaz_counties_national.txt` in the app folder or ./data/.")
    try:
        # Read a tab-separated text file. dtype=str initially preserves leading zeros and lets us
        # explicitly convert selected fields later.
        g = pd.read_csv(p, sep="\t", dtype=str, engine="python")
        if g.shape[1] < 6:
            raise ValueError
    except Exception:
        g = pd.read_csv(p, sep=None, dtype=str, engine="python")
    g.columns = [c.strip() for c in g.columns]
    need = ["USPS","GEOID","NAME","ALAND","AWATER","INTPTLAT","INTPTLONG"]
    if any(c not in g.columns for c in need):
        raise KeyError("Gazetteer must include USPS, GEOID, NAME, ALAND, AWATER, INTPTLAT, INTPTLONG.")
    # Create a new table with standardized column names. The Census GEOID links geographic
    # information to health records.
    out = pd.DataFrame({
        "USPS":  g["USPS"].astype(str).str.strip(),
        "GEOID": normalize_fips(g["GEOID"]),
        "NAME":  g["NAME"].astype(str).str.strip(),
        "ALAND": pd.to_numeric(g["ALAND"], errors="coerce"),
        "AWATER":pd.to_numeric(g["AWATER"], errors="coerce"),
        "lat":   pd.to_numeric(g["INTPTLAT"], errors="coerce"),
        "lon":   pd.to_numeric(g["INTPTLONG"], errors="coerce"),
    }).dropna(subset=["lat","lon"]).reset_index(drop=True)
    return out

# Load the optional county health and population snapshot. Missing fields remain unavailable
# rather than synthetic.
# BEGINNER: This function prepares a dataset for other parts of the program. The cache_data
# decorator above a loader lets Streamlit reuse its result instead of reading the same file on
# every interaction.
@st.cache_data(show_spinner=False)
def load_chr(gaz=None):
    """Local CHR file only; never generate replacement observations."""
    local = DATA_DIR / "chr_min.csv"
    cols = ["population", "smoking_rate", "obesity_rate", "diabetes_rate"]
    if not local.exists():
        return pd.DataFrame(columns=["FIPS"] + cols)
    # Read county health indicators with FIPS forced to text, so 01001 is not converted to 1001.
    df = pd.read_csv(local, dtype={"FIPS": str})
    df["FIPS"] = normalize_fips(df["FIPS"])
    if df["FIPS"].duplicated().any():
        raise ValueError("Duplicate CHR FIPS codes")
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    return df[["FIPS"] + cols]

# Prefer compressed local CSV to plain CSV so stale cases-only files do not override the
# prepared dataset.
# BEGINNER: def defines a reusable function. Inputs: stem. Indented statements form its body;
# return (when present) sends the result back to the caller.
def _read_local_csv_variants(stem: str, **kwargs) -> Optional[pd.DataFrame]:
    """Prefer local gzip CSV, then plain CSV, without unpacking files to disk."""
    # A loop tries the compressed file first and then the uncompressed alternative. Pandas can
    # read gzip directly.
    for filename in (f"{stem}.csv.gz", f"{stem}.csv"):
        path = DATA_DIR / filename
        if path.is_file():
            return pd.read_csv(path, **kwargs)
    return None


# Read optional county-level ILI. Reject datasets that have no within-week county variation;
# provenance still requires review.
# BEGINNER: This function prepares a dataset for other parts of the program. The cache_data
# decorator above a loader lets Streamlit reuse its result instead of reading the same file on
# every interaction.
@st.cache_data(show_spinner=False)
def load_ili():
    """Local observations only; reject identical values across counties."""
    df = _read_local_csv_variants("ili_weekly", parse_dates=["week_end"], dtype={"FIPS": str})
    if df is None:
        return pd.DataFrame({"FIPS": pd.Series(dtype=str), "week_end": pd.Series(dtype="datetime64[ns]"), "ili_rate": pd.Series(dtype=float)})
    df["FIPS"] = normalize_fips(df["FIPS"])
    df["ili_rate"] = pd.to_numeric(df["ili_rate"], errors="coerce")
    # groupby divides the rows by week. nunique counts distinct observed rates; no geographic
    # variation means this file cannot distinguish counties.
    if not df.empty and df.groupby("week_end")["ili_rate"].nunique().le(1).all():
        st.warning("ILI excluded: identical weekly values across counties; no county-level variation.")
        return df.iloc[:0].copy()
    return df

# Prefer the prepared incident weekly file; daily cumulative conversion/download is a fallback
# with different missing-data assumptions.
# BEGINNER: This function prepares a dataset for other parts of the program. The cache_data
# decorator above a loader lets Streamlit reuse its result instead of reading the same file on
# every interaction.
@st.cache_data(show_spinner=False)
def load_nyt_weekly() -> pd.DataFrame:
    # Fastest option: a previously prepared weekly dataset.
    # Try both weekly files, then the original daily data if neither is usable.
    # Accumulate human-readable errors from unusable files so the user can diagnose the fallback.
    failures = []
    for filename in ("nyt_weekly.csv.gz", "nyt_weekly.csv"):
        path = DATA_DIR / filename
        if not path.is_file():
            continue
        try:
            weekly = clean_nyt_weekly(pd.read_csv(path, dtype=str))
            if not weekly.empty:
                return weekly
            failures.append(f"{filename}: no valid observations after date and FIPS checks")
        except (ValueError, OSError) as exc:
            failures.append(f"{filename}: {exc}")
    if failures:
        st.warning("Weekly source unusable; trying original daily NYT data. " + "; ".join(failures))

    # GitHub browser-compatible upload: two gzip CSV files in ./data/.
    # A complete gzip CSV or plain CSV is also accepted.
    parts = sorted(set(DATA_DIR.glob("nyt_us_counties_part*.csv.gz")) | set(DATA_DIR.glob("nyt_us_counties_part*.csv(*).gz")))
    if not parts:
        parts = sorted(DATA_DIR.glob("nyt_us_counties_part*.csv"))
    if parts:
        # Prefer a complete single-file dataset when both forms are present.
        complete = next((p for p in (DATA_DIR / "nyt_us_counties.csv.gz",
                                    DATA_DIR / "nyt_us_counties.csv") if p.is_file()), None)
        files = [complete] if complete else parts
    else:
        complete = next((p for p in (DATA_DIR / "nyt_us_counties.csv.gz",
                                    DATA_DIR / "nyt_us_counties.csv") if p.is_file()), None)
        files = [complete] if complete else []

    if not files:
        url = "https://raw.githubusercontent.com/nytimes/covid-19-data/master/us-counties.csv"
        downloaded = _download_csv(url, DATA_DIR / "nyt_us_counties.csv")
        if downloaded is not None:
            files = [downloaded]

    if files:
        required = {"date", "fips", "cases", "deaths"}
        daily_parts = []
        for file in files:
            frame = pd.read_csv(file, dtype={"fips": str}, parse_dates=["date"], low_memory=False)
            if not required.issubset(frame.columns):
                raise ValueError(f"{file.name} missing NYT columns: {sorted(required - set(frame.columns))}")
            daily_parts.append(frame[["date", "fips", "cases", "deaths"]])
        # Concatenate file parts vertically into one daily table; ignore_index creates a fresh row
        # numbering.
        daily = pd.concat(daily_parts, ignore_index=True)
        daily = daily.dropna(subset=["date", "fips"]).copy()
        daily["FIPS"] = normalize_fips(daily["fips"])
        daily = daily.dropna(subset=["FIPS"]).sort_values(["FIPS", "date"])
        # Handle accidental duplicated rows at part boundaries.
        daily = daily.drop_duplicates(["FIPS", "date"], keep="last")
        for col in ("cases", "deaths"):
            # Legacy daily fallback fills missing cumulative values with zero; use packaged
            # weekly data for release experiments.
            daily[col] = pd.to_numeric(daily[col], errors="coerce").fillna(0)
        # Difference cumulative counts and clip negative corrections; this fallback is not
        # the archived reconstruction recipe.
        # Cumulative counts are totals to date. diff computes the change since each county's
        # preceding observation; this fallback clips negative changes to zero.
        daily["new_cases"] = daily.groupby("FIPS")["cases"].diff().fillna(daily["cases"]).clip(lower=0)
        # The same cumulative-to-incident conversion is applied to mortality. Use the archived
        # weekly dataset for consistent research experiments.
        daily["new_deaths"] = daily.groupby("FIPS")["deaths"].diff().fillna(daily["deaths"]).clip(lower=0)
        # A Sunday stays in its own week, instead of shifting to next Sunday.
        days_until_sunday = (6 - daily["date"].dt.weekday) % 7
        daily["week_end"] = daily["date"] + pd.to_timedelta(days_until_sunday, unit="D")
        # Group by county and Sunday-ending week, then sum daily incident values. This turns many
        # daily rows into one weekly row.
        weekly = (daily.groupby(["FIPS", "week_end"], as_index=False)
                       .agg(cases=("new_cases", "sum"), deaths=("new_deaths", "sum")))
        weekly = weekly.loc[weekly["week_end"] >= START_SUNDAY].copy()
        result = clean_nyt_weekly(weekly)
        if result.empty:
            raise ValueError("Daily NYT data produced no valid weekly observations.")
        return result

    raise FileNotFoundError("No NYT county data available. Upload nyt_us_counties_part1.csv.gz "
                            "and nyt_us_counties_part2.csv.gz into data/.")

# Coverage helpers
# Determine valid earliest/latest weekly observations; guard against an empty source.
# BEGINNER: def defines a reusable function. Inputs: nyt. Indented statements form its body;
# return (when present) sends the result back to the caller.
def nyt_coverage(nyt: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    # Parse date strings, replacing invalid dates with NaT (missing timestamp). Convert UTC
    # timestamps to timezone-naive normalized dates.
    dates = pd.to_datetime(nyt["week_end"], errors="coerce").dropna()
    if dates.empty:
        raise ValueError("No valid NYT observation dates. Check weekly CSV dates and county FIPS matching.")
    return dates.min(), dates.max()

# Clamp requested dates to the available historical interval before building an analysis window.
# BEGINNER: def defines a reusable function. Inputs: end_requested, nyt. Indented statements form
# its body; return (when present) sends the result back to the caller.
def clamp_to_nyt(end_requested: pd.Timestamp, nyt: pd.DataFrame) -> tuple[pd.Timestamp, bool, tuple[pd.Timestamp, pd.Timestamp]]:
    min_w, max_w = nyt_coverage(nyt)
    end_req = pd.to_datetime(end_requested)
    end_clamped = min(max(end_req, min_w), max_w)
    return end_clamped, (end_clamped != end_req), (min_w, max_w)

# Feature builder
# Return outcomes that contain at least one observed value; absent deaths are not assumed to be
# zero.
# BEGINNER: def defines a reusable function. Inputs: frame. Indented statements form its body;
# return (when present) sends the result back to the caller.
def available_outcomes(frame):
    """Cases are required; mortality is optional and must be observed."""
    return ["cases"] + (["deaths"] if "deaths" in frame and pd.to_numeric(frame["deaths"], errors="coerce").replace([np.inf, -np.inf], np.nan).notna().any() else [])


# Build one row per eligible county and one column per weekly outcome or optional indicator.
# Impute and standardize across counties.
# BEGINNER: def defines a reusable function. Inputs: nyt_w, ili_w, chr_df, weeks. Indented
# statements form its body; return (when present) sends the result back to the caller.
def make_raw_weekly_features(nyt_w, ili_w, chr_df, weeks):
    """Use eligible NYT counties only. Median-impute missing weekly features, then standardize."""
    # Use only counties surviving coverage screening; do not reintroduce counties from
    # optional data.
    # Collect unique county IDs with observed outcomes. Sorting makes the feature row order
    # reproducible.
    ids = sorted(nyt_w.dropna(subset=available_outcomes(nyt_w))["FIPS"].unique())
    if len(ids) < 2:
        raise ValueError("Fewer than two eligible counties. Check coverage and population data or disable normalization.")
    # Build separate feature tables in a list, then combine their columns once all eligible groups
    # have been prepared.
    blocks = []
    for col, prefix in [("cases", "nyt_cases_"), ("deaths", "nyt_deaths_")]:
        if col not in available_outcomes(nyt_w):
            continue
        # Reshape long county-week data to the fixed analysis window; missing weeks become
        # NaN.
        # Pivot converts long data (county, week, value) into a wide matrix with one county per
        # row and one week per column. reindex fixes the exact row and week order.
        wide = nyt_w.pivot(index="FIPS", columns="week_end", values=col).reindex(index=ids, columns=weeks)
        # A list comprehension creates a feature name for each week, e.g. nyt_cases_2022-01-09.
        wide.columns = [prefix + str(w.date()) for w in weeks]
        blocks.append(wide)
    # Optional data explicitly acknowledged by user, since existing caches may contain synthetic values.
    # Optional health and influenza features are only included when the user acknowledges their
    # provenance.
    if st.session_state.get("trust_optional", False):
        if not ili_w.empty:
            wide = ili_w.pivot_table(index="FIPS", columns="week_end", values="ili_rate").reindex(index=ids, columns=weeks)
            wide.columns = ["ili_" + str(w.date()) for w in weeks]
            blocks.append(wide)
        blocks.append(chr_df.set_index("FIPS").reindex(ids)[["smoking_rate", "obesity_rate", "diabetes_rate"]])
    # Remove columns without observations and impute remaining gaps using cohort medians.
    # axis=1 joins tables side by side by county index. Remove feature columns that contain no
    # observations.
    raw = pd.concat(blocks, axis=1).replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
    # Replace remaining missing cells with the median of their feature column across eligible
    # counties. These are imputed values, not observed counts.
    raw = raw.fillna(raw.median())
    # Remove constant columns because their standard deviation is zero, making a Z-score
    # undefined.
    raw = raw.loc[:, raw.std(ddof=0) > 0]
    if raw.empty:
        raise ValueError("No varying features remain")
    # Population-standard-deviation z-scores give features comparable scales.
    # Standardize each feature across counties: subtract its mean, divide by its population
    # standard deviation (ddof=0). This gives different units a comparable scale.
    X = (raw - raw.mean()) / raw.std(ddof=0)
    # Return two objects: the numerical feature table and a separate FIPS lookup table. Callers
    # unpack them into two variables.
    return X, pd.DataFrame({"FIPS": X.index})

# Legacy nearest-neighbor helper for exploratory focus views; weighted recommendations use
# rank_peers instead.
# BEGINNER: def defines a reusable function. Inputs: X, idx_to_row, q_index, k. Indented
# statements form its body; return (when present) sends the result back to the caller.
def nearest_neighbors(X: np.ndarray, idx_to_row: List[str], q_index: int, k: int = 10) -> List[Tuple[str, float]]:
    """Return up to k nearest neighbors as (FIPS, distance), EXCLUDING the query itself."""
    # Ensure the number of requested neighbours is an integer of at least one.
    k = max(1, int(k))
    n = len(X)
    # Use the optional FAISS nearest-neighbour library when available. This helper returns squared
    # Euclidean distances, not the weighted Peer Finder distance.
    if HAS_FAISS:
        X_f = X.astype(np.float32, copy=False)
        index = faiss.IndexFlatL2(X_f.shape[1])
        index.add(X_f)
        KQ = min(k + 1, n)  # request one extra to drop self
        D, I = index.search(X_f[q_index:q_index+1], KQ)
        dists, nbrs = D[0].tolist(), I[0].tolist()
        pairs = [(idx_to_row[i], float(d)) for i, d in zip(nbrs, dists) if i != q_index]
        return pairs[:k]
    else:
        q = X[q_index:q_index+1]
        # Subtract the query vector from every county vector, square elementwise and sum across
        # columns (axis=1).
        d = np.sum((X - q)**2, axis=1)
        order = np.argsort(d).tolist()
        order = [i for i in order if i != q_index][:k]
        return [(idx_to_row[i], float(d[i])) for i in order]

# Plotting helpers
# Create numeric geographic attributes and area conversions for the separate geographic
# clustering workspace.
# BEGINNER: def defines a reusable function. Inputs: gaz. Indented statements form its body;
# return (when present) sends the result back to the caller.
def prepare_gaz_feature_view(gaz: pd.DataFrame) -> pd.DataFrame:
    df = gaz.rename(columns={"GEOID":"fips","NAME":"county_name","USPS":"state_abbr"}).copy()
    df["gaz_aland"]       = pd.to_numeric(df["ALAND"], errors="coerce")
    df["gaz_awater"]      = pd.to_numeric(df["AWATER"], errors="coerce")
    df["gaz_aland_sqmi"]  = df["gaz_aland"]  / SQM_PER_SQMI
    df["gaz_awater_sqmi"] = df["gaz_awater"] / SQM_PER_SQMI
    df["gaz_intptlat"]    = df["lat"].astype(float)
    df["gaz_intptlong"]   = df["lon"].astype(float)
    return df[["fips","county_name","state_abbr",
               "gaz_aland","gaz_awater","gaz_aland_sqmi","gaz_awater_sqmi",
               "gaz_intptlat","gaz_intptlong"]]

# Legacy boundary-loading helper retained in the source; the current peer map uses embedded
# outlines.
# BEGINNER: def defines a reusable function. This function takes no explicit arguments. Indented
# statements form its body; return (when present) sends the result back to the caller.
@st.cache_data(show_spinner=False, ttl=86400)
def _county_geojson() -> Optional[dict]:
    """Public US county polygons, used for an actual filled choropleth."""
    if requests is None:
        return None
    try:
        response = requests.get(
            "https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json",
            timeout=20,
        )
        response.raise_for_status()
        return response.json()
    except Exception:
        return None


# Historical function name: now renders county-center markers on embedded geographic/state
# outlines, not filled polygons.
# BEGINNER: def defines a reusable function. Inputs: peers_list, gaz, title, focus_fips, map_view.
# Indented statements form its body; return (when present) sends the result back to the caller.
def plot_choropleth(peers_list: List[Tuple[str, float]], gaz: pd.DataFrame,
                    title: str, focus_fips: Optional[str] = None, map_view: str = "US National View") -> go.Figure:
    """Tile-free geographic coordinate map using SVG traces and embedded outlines."""
    outlines = [[(-122.84, 49.0), (-122.974, 49.003), (-124.91, 49.985), (-125.625, 50.417), (-127.436, 50.831), (-127.993, 51.716), (-127.85, 52.33), (-129.13, 52.755), (-129.305, 53.562), (-130.515, 54.288), (-130.536, 54.803), (-130.536, 54.803), (-129.98, 55.285), (-130.008, 55.916), (-131.708, 56.552), (-132.73, 57.693), (-133.356, 58.41), (-134.271, 58.861), (-134.945, 59.271), (-135.476, 59.788), (-136.48, 59.464), (-137.452, 58.905), (-138.341, 59.562), (-139.039, 60.0), (-140.013, 60.277), (-140.998, 60.306), (-140.993, 66.0), (-140.986, 69.712), (-140.986, 69.712), (-139.121, 69.471), (-137.546, 68.99), (-136.504, 68.898), (-135.626, 69.315), (-134.415, 69.627), (-132.929, 69.505), (-131.431, 69.945), (-129.795, 70.194), (-129.108, 69.779), (-128.362, 70.013), (-128.138, 70.484), (-127.447, 70.377), (-125.756, 69.481), (-124.425, 70.158), (-124.29, 69.4), (-123.061, 69.564), (-122.683, 69.856), (-121.472, 69.798), (-119.943, 69.378), (-117.603, 69.011), (-116.226, 68.842), (-115.247, 68.906), (-113.898, 68.399), (-115.305, 67.903), (-113.497, 67.688), (-110.798, 67.806), (-109.946, 67.981), (-108.88, 67.381), (-107.792, 67.887), (-108.813, 68.312), (-108.167, 68.654), (-106.95, 68.7), (-106.15, 68.8), (-105.343, 68.561), (-104.338, 68.018), (-103.221, 68.098), (-101.454, 67.647), (-99.902, 67.806), (-98.443, 67.782), (-98.559, 68.404), (-97.669, 68.579), (-96.12, 68.239), (-96.126, 67.293), (-95.489, 68.091), (-94.685, 68.064), (-94.233, 69.069), (-95.304, 69.686), (-96.471, 70.09), (-96.391, 71.195), (-95.209, 71.921), (-93.89, 71.76), (-92.878, 71.319), (-91.52, 70.191), (-92.407, 69.7), (-90.547, 69.498), (-90.552, 68.475), (-89.215, 69.259), (-88.02, 68.615), (-88.317, 67.873), (-87.35, 67.199), (-86.306, 67.921), (-85.577, 68.785), (-85.522, 69.882), (-84.101, 69.805), (-82.623, 69.658), (-81.28, 69.162), (-81.22, 68.666), (-81.964, 68.133), (-81.259, 67.597), (-81.387, 67.111), (-83.345, 66.412), (-84.735, 66.257), (-85.769, 66.558), (-86.068, 66.056), (-87.031, 65.213), (-87.323, 64.776), (-88.483, 64.099), (-89.914, 64.033), (-90.704, 63.61), (-90.77, 62.96), (-91.933, 62.835), (-93.157, 62.025), (-94.242, 60.899), (-94.629, 60.11), (-94.685, 58.949), (-93.215, 58.782), (-92.765, 57.846), (-92.297, 57.087), (-90.898, 57.285), (-89.04, 56.852), (-88.04, 56.472), (-87.324, 55.999), (-86.071, 55.724), (-85.012, 55.303), (-83.361, 55.245), (-82.273, 55.148), (-82.436, 54.282), (-82.125, 53.277), (-81.401, 52.158), (-79.913, 51.208), (-79.143, 51.534), (-78.602, 52.562), (-79.124, 54.141), (-79.83, 54.668), (-78.229, 55.136), (-77.096, 55.837), (-76.541, 56.534), (-76.623, 57.203), (-77.302, 58.052), (-78.517, 58.805), (-77.337, 59.853), (-77.773, 60.758), (-78.107, 62.32), (-77.411, 62.551), (-75.696, 62.278), (-74.668, 62.181), (-73.84, 62.444), (-72.909, 62.105), (-71.677, 61.525), (-71.374, 61.137), (-69.59, 61.061), (-69.62, 60.221), (-69.288, 58.957), (-68.375, 58.801), (-67.65, 58.212), (-66.202, 58.767), (-65.245, 59.871), (-64.584, 60.336), (-63.805, 59.443), (-62.502, 58.167), (-61.397, 56.967), (-61.799, 56.339), (-60.469, 55.775), (-59.57, 55.204), (-57.975, 54.945), (-57.333, 54.627), (-56.937, 53.78), (-56.158, 53.647), (-55.756, 53.27), (-55.683, 52.147), (-56.409, 51.771), (-57.127, 51.42), (-58.775, 51.064), (-60.033, 50.243), (-61.724, 50.08), (-63.863, 50.291), (-65.363, 50.298), (-66.399, 50.229), (-67.236, 49.512), (-68.511, 49.068), (-69.954, 47.745), (-71.105, 46.822), (-70.255, 46.986), (-68.65, 48.3), (-66.552, 49.133), (-65.056, 49.233), (-64.171, 48.742), (-65.115, 48.071), (-64.799, 46.993), (-64.472, 46.238), (-63.173, 45.739), (-61.521, 45.884), (-60.518, 47.008), (-60.449, 46.283), (-59.803, 45.92), (-61.04, 45.265), (-63.255, 44.67), (-64.247, 44.266), (-65.364, 43.545), (-66.123, 43.619), (-66.162, 44.465), (-64.425, 45.292), (-66.026, 45.259), (-67.137, 45.138), (-67.791, 45.703), (-67.79, 47.066), (-68.234, 47.355), (-68.905, 47.185), (-69.237, 47.448), (-70.0, 46.693), (-70.305, 45.915), (-70.66, 45.46), (-71.085, 45.305), (-71.405, 45.255), (-71.505, 45.008), (-73.348, 45.007), (-74.867, 45.0), (-75.318, 44.816), (-76.375, 44.096), (-76.5, 44.018), (-76.82, 43.629), (-77.738, 43.629), (-78.72, 43.625), (-79.172, 43.466), (-79.01, 43.27), (-78.92, 42.965), (-78.939, 42.864), (-80.247, 42.366), (-81.278, 42.209), (-82.439, 41.675), (-82.69, 41.675), (-83.03, 41.833), (-83.142, 41.976), (-83.12, 42.08), (-82.9, 42.43), (-82.43, 42.98), (-82.138, 43.571), (-82.338, 44.44), (-82.551, 45.348), (-83.593, 45.817), (-83.47, 45.995), (-83.616, 46.117), (-83.891, 46.117), (-84.092, 46.275), (-84.142, 46.512), (-84.337, 46.409), (-84.605, 46.44), (-84.544, 46.539), (-84.779, 46.637), (-84.876, 46.9), (-85.652, 47.22), (-86.462, 47.553), (-87.44, 47.94), (-88.378, 48.303), (-89.273, 48.02), (-89.6, 48.01), (-90.83, 48.27), (-91.64, 48.14), (-92.61, 48.45), (-93.631, 48.609), (-94.329, 48.671), (-94.64, 48.84), (-94.818, 49.389), (-95.156, 49.384), (-95.159, 49.0), (-97.229, 49.001), (-100.65, 49.0), (-104.048, 49.0), (-107.05, 49.0), (-110.05, 49.0), (-113.0, 49.0), (-116.048, 49.0), (-117.031, 49.0), (-120.0, 49.0), (-122.84, 49.0)], [(-83.994, 62.453), (-83.25, 62.914), (-81.877, 62.905), (-81.898, 62.711), (-83.069, 62.159), (-83.775, 62.182), (-83.994, 62.453)], [(-79.776, 72.803), (-80.876, 73.333), (-80.834, 73.693), (-80.353, 73.76), (-78.064, 73.652), (-76.34, 73.103), (-76.251, 72.826), (-77.314, 72.856), (-78.392, 72.877), (-79.486, 72.742), (-79.776, 72.803)], [(-80.315, 62.086), (-79.929, 62.386), (-79.52, 62.364), (-79.266, 62.159), (-79.658, 61.633), (-80.1, 61.718), (-80.362, 62.016), (-80.315, 62.086)], [(-93.613, 74.98), (-94.157, 74.592), (-95.609, 74.667), (-96.821, 74.928), (-96.289, 75.378), (-94.851, 75.647), (-93.978, 75.296), (-93.613, 74.98)], [(-93.84, 77.52), (-94.296, 77.491), (-96.17, 77.555), (-96.436, 77.835), (-94.423, 77.82), (-93.721, 77.634), (-93.84, 77.52)], [(-96.754, 78.766), (-95.559, 78.418), (-95.83, 78.057), (-97.31, 77.851), (-98.124, 78.083), (-98.553, 78.458), (-98.632, 78.872), (-97.337, 78.832), (-96.754, 78.766)], [(-88.15, 74.392), (-89.765, 74.516), (-92.422, 74.838), (-92.768, 75.387), (-92.89, 75.883), (-93.894, 76.319), (-95.962, 76.441), (-97.121, 76.751), (-96.745, 77.161), (-94.684, 77.098), (-93.574, 76.776), (-91.605, 76.779), (-90.742, 76.45), (-90.97, 76.074), (-89.822, 75.848), (-89.187, 75.61), (-87.838, 75.566), (-86.379, 75.482), (-84.79, 75.699), (-82.753, 75.784), (-81.129, 75.714), (-80.058, 75.337), (-79.834, 74.923), (-80.458, 74.657), (-81.949, 74.442), (-83.229, 74.564), (-86.097, 74.41), (-88.15, 74.392)], [(-111.264, 78.153), (-109.854, 77.996), (-110.187, 77.697), (-112.051, 77.409), (-113.534, 77.732), (-112.725, 78.051), (-111.264, 78.153)], [(-110.964, 78.804), (-109.663, 78.602), (-110.881, 78.407), (-112.542, 78.408), (-112.526, 78.551), (-111.5, 78.85), (-110.964, 78.804)], [(-55.6, 51.317), (-56.134, 50.687), (-56.796, 49.812), (-56.143, 50.15), (-55.471, 49.936), (-55.822, 49.587), (-54.935, 49.313), (-54.474, 49.557), (-53.477, 49.249), (-53.786, 48.517), (-53.086, 48.688), (-52.959, 48.157), (-52.648, 47.536), (-53.069, 46.655), (-53.521, 46.618), (-54.179, 46.807), (-53.962, 47.625), (-54.24, 47.752), (-55.401, 46.885), (-55.997, 46.92), (-55.291, 47.39), (-56.251, 47.633), (-57.325, 47.573), (-59.266, 47.603), (-59.419, 47.899), (-58.797, 48.252), (-59.232, 48.523), (-58.392, 49.126), (-57.359, 50.718), (-56.739, 51.287), (-55.871, 51.632), (-55.407, 51.588), (-55.6, 51.317)], [(-83.883, 65.11), (-82.788, 64.767), (-81.642, 64.455), (-81.553, 63.98), (-80.817, 64.057), (-80.103, 63.726), (-80.991, 63.411), (-82.547, 63.652), (-83.109, 64.102), (-84.1, 63.57), (-85.523, 63.052), (-85.867, 63.637), (-87.222, 63.541), (-86.353, 64.036), (-86.225, 64.823), (-85.884, 65.739), (-85.161, 65.657), (-84.976, 65.218), (-84.464, 65.372), (-83.883, 65.11)], [(-78.771, 72.352), (-77.825, 72.75), (-75.606, 72.244), (-74.229, 71.767), (-74.099, 71.331), (-72.242, 71.557), (-71.2, 70.92), (-68.786, 70.525), (-67.915, 70.122), (-66.969, 69.186), (-68.805, 68.72), (-66.45, 68.067), (-64.862, 67.848), (-63.425, 66.928), (-61.852, 66.862), (-62.163, 66.16), (-63.918, 64.999), (-65.149, 65.426), (-66.721, 66.388), (-68.015, 66.263), (-68.141, 65.69), (-67.09, 65.108), (-65.732, 64.648), (-65.32, 64.383), (-64.669, 63.393), (-65.014, 62.674), (-66.275, 62.945), (-68.783, 63.746), (-67.37, 62.884), (-66.328, 62.28), (-66.166, 61.931), (-68.877, 62.33), (-71.023, 62.911), (-72.235, 63.398), (-71.886, 63.68), (-73.378, 64.194), (-74.834, 64.679), (-74.819, 64.389), (-77.71, 64.23), (-78.556, 64.573), (-77.897, 65.309), (-76.018, 65.327), (-73.96, 65.455), (-74.294, 65.812), (-73.945, 66.311), (-72.651, 67.285), (-72.926, 67.727), (-73.312, 68.069), (-74.843, 68.555), (-76.869, 68.895), (-76.229, 69.148), (-77.287, 69.77), (-78.169, 69.826), (-78.957, 70.167), (-79.492, 69.872), (-81.305, 69.743), (-84.945, 69.967), (-87.06, 70.26), (-88.682, 70.411), (-89.513, 70.762), (-88.468, 71.218), (-89.888, 71.223), (-90.205, 72.235), (-89.437, 73.129), (-88.408, 73.538), (-85.826, 73.804), (-86.562, 73.157), (-85.774, 72.534), (-84.85, 73.34), (-82.316, 73.751), (-80.6, 72.717), (-80.749, 72.062), (-78.771, 72.352)], [(-94.504, 74.135), (-92.42, 74.1), (-90.51, 73.857), (-92.004, 72.966), (-93.196, 72.772), (-94.269, 72.025), (-95.41, 72.062), (-96.034, 72.94), (-96.018, 73.437), (-95.496, 73.862), (-94.504, 74.135)], [(-122.855, 76.117), (-122.855, 76.117), (-121.158, 76.865), (-119.104, 77.512), (-117.57, 77.498), (-116.199, 77.645), (-116.336, 76.877), (-117.106, 76.53), (-118.04, 76.481), (-119.899, 76.053), (-121.5, 75.9), (-122.855, 76.117)], [(-132.71, 54.04), (-131.75, 54.12), (-132.049, 52.985), (-131.179, 52.18), (-131.578, 52.182), (-132.18, 52.64), (-132.55, 53.1), (-133.055, 53.411), (-133.24, 53.851), (-133.18, 54.17), (-132.71, 54.04)], [(-105.492, 79.302), (-103.529, 79.165), (-100.825, 78.8), (-100.06, 78.325), (-99.671, 77.908), (-101.304, 78.019), (-102.95, 78.343), (-105.176, 78.38), (-104.21, 78.677), (-105.42, 78.918), (-105.492, 79.302)], [(-123.51, 48.51), (-124.013, 48.371), (-125.655, 48.825), (-125.955, 49.18), (-126.85, 49.53), (-127.03, 49.815), (-128.059, 49.995), (-128.445, 50.539), (-128.358, 50.771), (-127.309, 50.553), (-126.695, 50.401), (-125.755, 50.295), (-125.415, 49.95), (-124.921, 49.475), (-123.923, 49.062), (-123.51, 48.51)], [(-121.538, 74.449), (-120.11, 74.241), (-117.556, 74.186), (-116.584, 73.896), (-115.511, 73.475), (-116.768, 73.223), (-119.22, 72.52), (-120.46, 71.82), (-120.46, 71.384), (-123.092, 70.902), (-123.62, 71.34), (-125.929, 71.869), (-125.5, 72.292), (-124.807, 73.023), (-123.94, 73.68), (-124.918, 74.293), (-121.538, 74.449)], [(-107.819, 75.846), (-106.929, 76.013), (-105.881, 75.969), (-105.705, 75.48), (-106.313, 75.005), (-109.7, 74.85), (-112.223, 74.417), (-113.744, 74.394), (-113.871, 74.72), (-111.794, 75.163), (-116.312, 75.043), (-117.71, 75.222), (-116.346, 76.199), (-115.405, 76.479), (-112.591, 76.141), (-110.814, 75.549), (-109.067, 75.473), (-110.497, 76.43), (-109.581, 76.794), (-108.549, 76.678), (-108.211, 76.202), (-107.819, 75.846)], [(-106.523, 73.076), (-105.402, 72.673), (-104.775, 71.698), (-104.465, 70.993), (-102.785, 70.498), (-100.981, 70.024), (-101.089, 69.584), (-102.731, 69.504), (-102.093, 69.12), (-102.43, 68.753), (-104.24, 68.91), (-105.96, 69.18), (-107.123, 69.119), (-109.0, 68.78), (-111.534, 68.63), (-113.313, 68.536), (-113.855, 69.007), (-115.22, 69.28), (-116.108, 69.168), (-117.34, 69.96), (-116.675, 70.067), (-115.131, 70.237), (-113.721, 70.192), (-112.416, 70.366), (-114.35, 70.6), (-116.487, 70.52), (-117.905, 70.541), (-118.432, 70.909), (-116.113, 71.309), (-117.656, 71.295), (-119.402, 71.559), (-118.563, 72.308), (-117.866, 72.706), (-115.189, 73.315), (-114.167, 73.121), (-114.666, 72.653), (-112.441, 72.955), (-111.05, 72.45), (-109.92, 72.961), (-109.007, 72.633), (-108.188, 71.651), (-107.686, 72.065), (-108.396, 73.09), (-107.516, 73.236), (-106.523, 73.076)], [(-100.438, 72.706), (-101.54, 73.36), (-100.356, 73.844), (-99.164, 73.633), (-97.38, 73.76), (-97.12, 73.47), (-98.054, 72.991), (-96.54, 72.56), (-96.72, 71.66), (-98.36, 71.273), (-99.323, 71.356), (-100.015, 71.738), (-102.5, 72.51), (-102.48, 72.83), (-100.438, 72.706)], [(-106.6, 73.6), (-105.26, 73.64), (-104.5, 73.42), (-105.38, 72.76), (-106.94, 73.46), (-106.6, 73.6)], [(-98.5, 76.72), (-97.736, 76.257), (-97.704, 75.743), (-98.16, 75.0), (-99.809, 74.897), (-100.884, 75.057), (-100.863, 75.641), (-102.502, 75.564), (-102.566, 76.337), (-101.49, 76.305), (-99.983, 76.646), (-98.577, 76.589), (-98.5, 76.72)], [(-96.016, 80.602), (-95.323, 80.907), (-94.298, 80.977), (-94.735, 81.206), (-92.41, 81.257), (-91.133, 80.723), (-89.45, 80.509), (-87.81, 80.32), (-87.02, 79.66), (-85.814, 79.337), (-87.188, 79.039), (-89.035, 78.287), (-90.804, 78.215), (-92.877, 78.343), (-93.951, 78.751), (-93.936, 79.114), (-93.145, 79.38), (-94.974, 79.372), (-96.076, 79.705), (-96.71, 80.158), (-96.016, 80.602)], [(-91.587, 81.894), (-90.1, 82.085), (-88.932, 82.118), (-86.97, 82.28), (-85.5, 82.652), (-84.26, 82.6), (-83.18, 82.32), (-82.42, 82.86), (-81.1, 83.02), (-79.307, 83.131), (-76.25, 83.172), (-75.719, 83.064), (-72.832, 83.233), (-70.666, 83.17), (-68.5, 83.106), (-65.827, 83.028), (-63.68, 82.9), (-61.85, 82.629), (-61.894, 82.362), (-64.334, 81.928), (-66.753, 81.725), (-67.658, 81.501), (-65.48, 81.507), (-67.84, 80.9), (-69.47, 80.617), (-71.18, 79.8), (-73.243, 79.634), (-73.88, 79.43), (-76.908, 79.323), (-75.529, 79.198), (-76.22, 79.019), (-75.393, 78.526), (-76.344, 78.183), (-77.889, 77.9), (-78.363, 77.509), (-79.76, 77.21), (-79.62, 76.983), (-77.911, 77.022), (-77.889, 76.778), (-80.561, 76.178), (-83.174, 76.454), (-86.112, 76.299), (-87.6, 76.42), (-89.491, 76.472), (-89.616, 76.952), (-87.767, 77.178), (-88.26, 77.9), (-87.65, 77.97), (-84.976, 77.539), (-86.34, 78.18), (-87.962, 78.372), (-87.152, 78.759), (-85.379, 78.997), (-85.095, 79.345), (-86.507, 79.736), (-86.932, 80.251), (-84.198, 80.208), (-83.409, 80.1), (-81.848, 80.464), (-84.1, 80.58), (-87.599, 80.516), (-89.367, 80.856), (-90.2, 81.26), (-91.368, 81.553), (-91.587, 81.894)], [(-75.216, 67.444), (-75.866, 67.149), (-76.987, 67.099), (-77.236, 67.588), (-76.812, 68.149), (-75.895, 68.287), (-75.114, 68.01), (-75.103, 67.582), (-75.216, 67.444)], [(-96.257, 69.49), (-95.648, 69.108), (-96.27, 68.757), (-97.617, 69.06), (-98.432, 68.951), (-99.797, 69.4), (-98.917, 69.71), (-98.218, 70.144), (-97.157, 69.86), (-96.557, 69.68), (-96.257, 69.49)], [(-64.519, 49.873), (-64.173, 49.957), (-62.858, 49.706), (-61.836, 49.289), (-61.806, 49.105), (-62.293, 49.087), (-63.589, 49.401), (-64.519, 49.873)], [(-64.015, 47.036), (-63.664, 46.55), (-62.939, 46.416), (-62.012, 46.443), (-62.504, 46.033), (-62.874, 45.968), (-64.143, 46.393), (-64.393, 46.727), (-64.015, 47.036)], [(-122.84, 49.0), (-120.0, 49.0), (-117.031, 49.0), (-116.048, 49.0), (-113.0, 49.0), (-110.05, 49.0), (-107.05, 49.0), (-104.048, 49.0), (-100.65, 49.0), (-97.229, 49.001), (-95.159, 49.0), (-95.156, 49.384), (-94.818, 49.389), (-94.64, 48.84), (-94.329, 48.671), (-93.631, 48.609), (-92.61, 48.45), (-91.64, 48.14), (-90.83, 48.27), (-89.6, 48.01), (-89.273, 48.02), (-88.378, 48.303), (-87.44, 47.94), (-86.462, 47.553), (-85.652, 47.22), (-84.876, 46.9), (-84.779, 46.637), (-84.544, 46.539), (-84.605, 46.44), (-84.337, 46.409), (-84.142, 46.512), (-84.092, 46.275), (-83.891, 46.117), (-83.616, 46.117), (-83.47, 45.995), (-83.593, 45.817), (-82.551, 45.348), (-82.338, 44.44), (-82.138, 43.571), (-82.43, 42.98), (-82.9, 42.43), (-83.12, 42.08), (-83.142, 41.976), (-83.03, 41.833), (-82.69, 41.675), (-82.439, 41.675), (-81.278, 42.209), (-80.247, 42.366), (-78.939, 42.864), (-78.92, 42.965), (-79.01, 43.27), (-79.172, 43.466), (-78.72, 43.625), (-77.738, 43.629), (-76.82, 43.629), (-76.5, 44.018), (-76.375, 44.096), (-75.318, 44.816), (-74.867, 45.0), (-73.348, 45.007), (-71.505, 45.008), (-71.405, 45.255), (-71.085, 45.305), (-70.66, 45.46), (-70.305, 45.915), (-70.0, 46.693), (-69.237, 47.448), (-68.905, 47.185), (-68.234, 47.355), (-67.79, 47.066), (-67.791, 45.703), (-67.137, 45.138), (-66.965, 44.81), (-68.033, 44.325), (-69.06, 43.98), (-70.116, 43.684), (-70.645, 43.09), (-70.815, 42.865), (-70.825, 42.335), (-70.495, 41.805), (-70.08, 41.78), (-70.185, 42.145), (-69.885, 41.923), (-69.965, 41.637), (-70.64, 41.475), (-71.12, 41.494), (-71.86, 41.32), (-72.295, 41.27), (-72.876, 41.221), (-73.71, 40.931), (-72.241, 41.119), (-71.945, 40.93), (-73.345, 40.63), (-73.982, 40.628), (-73.952, 40.751), (-74.257, 40.474), (-73.962, 40.428), (-74.178, 39.709), (-74.906, 38.94), (-74.98, 39.196), (-75.2, 39.248), (-75.528, 39.499), (-75.32, 38.96), (-75.072, 38.782), (-75.057, 38.404), (-75.377, 38.016), (-75.94, 37.217), (-76.031, 37.257), (-75.722, 37.937), (-76.233, 38.319), (-76.35, 39.15), (-76.543, 38.718), (-76.329, 38.083), (-76.99, 38.24), (-76.302, 37.918), (-76.259, 36.966), (-75.972, 36.897), (-75.868, 36.551), (-75.727, 35.551), (-76.363, 34.809), (-77.398, 34.512), (-78.055, 33.925), (-78.554, 33.861), (-79.061, 33.494), (-79.204, 33.158), (-80.301, 32.509), (-80.865, 32.033), (-81.336, 31.44), (-81.49, 30.73), (-81.314, 30.036), (-80.98, 29.18), (-80.536, 28.472), (-80.53, 28.04), (-80.057, 26.88), (-80.088, 26.206), (-80.132, 25.817), (-80.381, 25.206), (-80.68, 25.08), (-81.172, 25.201), (-81.33, 25.64), (-81.71, 25.87), (-82.24, 26.73), (-82.705, 27.495), (-82.855, 27.886), (-82.65, 28.55), (-82.93, 29.1), (-83.71, 29.937), (-84.1, 30.09), (-85.109, 29.636), (-85.288, 29.686), (-85.773, 30.153), (-86.4, 30.4), (-87.53, 30.274), (-88.418, 30.385), (-89.18, 30.316), (-89.594, 30.16), (-89.414, 29.894), (-89.43, 29.489), (-89.218, 29.291), (-89.408, 29.16), (-89.779, 29.307), (-90.155, 29.117), (-90.88, 29.149), (-91.627, 29.677), (-92.499, 29.552), (-93.226, 29.784), (-93.848, 29.714), (-94.69, 29.48), (-95.6, 28.739), (-96.594, 28.307), (-97.14, 27.83), (-97.37, 27.38), (-97.38, 26.69), (-97.33, 26.21), (-97.14, 25.87), (-97.53, 25.84), (-98.24, 26.06), (-99.02, 26.37), (-99.3, 26.84), (-99.52, 27.54), (-100.11, 28.11), (-100.456, 28.696), (-100.958, 29.381), (-101.662, 29.779), (-102.48, 29.76), (-103.11, 28.97), (-103.94, 29.27), (-104.457, 29.572), (-104.706, 30.122), (-105.037, 30.644), (-105.632, 31.084), (-106.143, 31.4), (-106.508, 31.755), (-108.24, 31.755), (-108.242, 31.342), (-109.035, 31.342), (-111.024, 31.335), (-113.305, 32.039), (-114.815, 32.525), (-114.721, 32.721), (-115.991, 32.612), (-117.128, 32.535), (-117.296, 33.046), (-117.944, 33.621), (-118.411, 33.741), (-118.52, 34.028), (-119.081, 34.078), (-119.439, 34.348), (-120.368, 34.447), (-120.623, 34.609), (-120.744, 35.157), (-121.715, 36.162), (-122.547, 37.552), (-122.512, 37.783), (-122.953, 38.114), (-123.727, 38.952), (-123.865, 39.767), (-124.398, 40.313), (-124.179, 41.142), (-124.214, 42.0), (-124.533, 42.766), (-124.142, 43.708), (-124.021, 44.616), (-123.899, 45.523), (-124.08, 46.865), (-124.396, 47.72), (-124.687, 48.184), (-124.566, 48.38), (-123.12, 48.04), (-122.587, 47.096), (-122.34, 47.36), (-122.5, 48.18), (-122.84, 49.0)], [(-155.402, 20.08), (-155.225, 19.993), (-155.062, 19.859), (-154.807, 19.509), (-154.831, 19.453), (-155.222, 19.24), (-155.542, 19.083), (-155.688, 18.916), (-155.937, 19.059), (-155.908, 19.339), (-156.073, 19.703), (-156.024, 19.814), (-155.85, 19.977), (-155.919, 20.174), (-155.861, 20.267), (-155.785, 20.249), (-155.402, 20.08)], [(-155.996, 20.764), (-156.079, 20.644), (-156.414, 20.572), (-156.587, 20.783), (-156.702, 20.864), (-156.711, 20.927), (-156.613, 21.012), (-156.257, 20.917), (-155.996, 20.764)], [(-156.758, 21.177), (-156.789, 21.069), (-157.325, 21.098), (-157.25, 21.22), (-156.758, 21.177)], [(-158.025, 21.717), (-157.942, 21.653), (-157.653, 21.322), (-157.707, 21.264), (-157.779, 21.277), (-158.127, 21.312), (-158.254, 21.539), (-158.293, 21.579), (-158.025, 21.717)], [(-159.366, 22.215), (-159.345, 21.982), (-159.464, 21.883), (-159.801, 22.065), (-159.749, 22.138), (-159.596, 22.236), (-159.366, 22.215)], [(-166.468, 60.384), (-165.674, 60.294), (-165.579, 59.91), (-166.193, 59.754), (-166.848, 59.941), (-167.455, 60.213), (-166.468, 60.384)], [(-153.229, 57.969), (-152.565, 57.901), (-152.141, 57.591), (-153.006, 57.116), (-154.005, 56.735), (-154.516, 56.993), (-154.671, 57.461), (-153.763, 57.817), (-153.229, 57.969)], [(-140.986, 69.712), (-140.986, 69.712), (-140.993, 66.0), (-140.998, 60.306), (-140.013, 60.277), (-139.039, 60.0), (-138.341, 59.562), (-137.452, 58.905), (-136.48, 59.464), (-135.476, 59.788), (-134.945, 59.271), (-134.271, 58.861), (-133.356, 58.41), (-132.73, 57.693), (-131.708, 56.552), (-130.008, 55.916), (-129.98, 55.285), (-130.536, 54.803), (-130.536, 54.803), (-130.536, 54.803), (-131.086, 55.179), (-131.967, 55.498), (-132.25, 56.37), (-133.539, 57.179), (-134.078, 58.123), (-135.038, 58.188), (-136.628, 58.212), (-137.8, 58.5), (-139.868, 59.538), (-140.825, 59.728), (-142.574, 60.084), (-143.959, 59.999), (-145.926, 60.459), (-147.114, 60.885), (-148.224, 60.673), (-148.018, 59.978), (-148.571, 59.914), (-149.728, 59.706), (-150.608, 59.368), (-151.716, 59.156), (-151.859, 59.745), (-151.41, 60.726), (-150.347, 61.034), (-150.621, 61.284), (-151.896, 60.727), (-152.578, 60.062), (-154.019, 59.35), (-153.288, 58.865), (-154.232, 58.146), (-155.307, 57.728), (-156.308, 57.423), (-156.556, 56.98), (-158.117, 56.464), (-158.433, 55.994), (-159.603, 55.567), (-160.29, 55.644), (-161.223, 55.365), (-162.238, 55.024), (-163.069, 54.69), (-164.786, 54.404), (-164.942, 54.572), (-163.848, 55.039), (-162.87, 55.348), (-161.804, 55.895), (-160.564, 56.008), (-160.071, 56.418), (-158.684, 57.017), (-158.461, 57.217), (-157.723, 57.57), (-157.55, 58.328), (-157.042, 58.919), (-158.195, 58.616), (-158.517, 58.788), (-159.059, 58.424), (-159.712, 58.931), (-159.981, 58.573), (-160.355, 59.071), (-161.355, 58.671), (-161.969, 58.672), (-162.055, 59.267), (-161.874, 59.634), (-162.518, 59.99), (-163.818, 59.798), (-164.662, 60.267), (-165.346, 60.507), (-165.351, 61.074), (-166.121, 61.5), (-165.734, 62.075), (-164.919, 62.633), (-164.563, 63.146), (-163.753, 63.219), (-163.067, 63.059), (-162.261, 63.542), (-161.534, 63.456), (-160.773, 63.766), (-160.958, 64.223), (-161.518, 64.403), (-160.778, 64.789), (-161.392, 64.777), (-162.453, 64.559), (-162.758, 64.339), (-163.546, 64.559), (-164.961, 64.447), (-166.425, 64.687), (-166.845, 65.089), (-168.111, 65.67), (-166.705, 66.088), (-164.475, 66.577), (-163.653, 66.577), (-163.789, 66.077), (-161.678, 66.116), (-162.49, 66.736), (-163.72, 67.116), (-164.431, 67.616), (-165.39, 68.043), (-166.764, 68.359), (-166.205, 68.883), (-164.431, 68.916), (-163.169, 69.371), (-162.931, 69.858), (-161.909, 70.333), (-160.935, 70.448), (-159.039, 70.892), (-158.12, 70.825), (-156.581, 71.358), (-155.068, 71.148), (-154.344, 70.696), (-153.9, 70.89), (-152.21, 70.83), (-152.27, 70.6), (-150.74, 70.43), (-149.72, 70.53), (-147.613, 70.214), (-145.69, 70.12), (-144.92, 69.99), (-143.589, 70.153), (-142.073, 69.852), (-140.986, 69.712), (-140.986, 69.712)], [(-171.732, 63.783), (-171.114, 63.592), (-170.491, 63.695), (-169.683, 63.431), (-168.689, 63.298), (-168.772, 63.189), (-169.529, 62.977), (-170.291, 63.194), (-170.671, 63.376), (-171.553, 63.318), (-171.791, 63.406), (-171.732, 63.783)], [(-71.712, 19.714), (-71.625, 19.17), (-71.701, 18.785), (-71.945, 18.617), (-71.688, 18.317), (-71.708, 18.045), (-72.372, 18.215), (-72.844, 18.146), (-73.455, 18.218), (-73.922, 18.031), (-74.458, 18.343), (-74.37, 18.665), (-73.45, 18.526), (-72.695, 18.446), (-72.335, 18.668), (-72.792, 19.102), (-72.784, 19.484), (-73.415, 19.64), (-73.19, 19.916), (-72.58, 19.872), (-71.712, 19.714)], [(-71.708, 18.045), (-71.688, 18.317), (-71.945, 18.617), (-71.701, 18.785), (-71.625, 19.17), (-71.712, 19.714), (-71.587, 19.885), (-70.807, 19.88), (-70.214, 19.623), (-69.951, 19.648), (-69.769, 19.293), (-69.222, 19.313), (-69.254, 19.015), (-68.809, 18.979), (-68.318, 18.612), (-68.689, 18.205), (-69.165, 18.423), (-69.624, 18.381), (-69.953, 18.428), (-70.133, 18.246), (-70.517, 18.184), (-70.669, 18.427), (-71.0, 18.283), (-71.4, 17.599), (-71.658, 17.758), (-71.708, 18.045)], [(-78.98, 26.79), (-78.51, 26.87), (-77.85, 26.84), (-77.82, 26.58), (-78.91, 26.42), (-78.98, 26.79)], [(-77.79, 27.04), (-77.0, 26.59), (-77.173, 25.879), (-77.356, 26.007), (-77.34, 26.53), (-77.788, 26.925), (-77.79, 27.04)], [(-78.191, 25.21), (-77.89, 25.17), (-77.54, 24.34), (-77.535, 23.76), (-77.78, 23.71), (-78.034, 24.286), (-78.408, 24.576), (-78.191, 25.21)], [(-117.128, 32.535), (-115.991, 32.612), (-114.721, 32.721), (-114.815, 32.525), (-113.305, 32.039), (-111.024, 31.335), (-109.035, 31.342), (-108.242, 31.342), (-108.24, 31.755), (-106.508, 31.755), (-106.143, 31.4), (-105.632, 31.084), (-105.037, 30.644), (-104.706, 30.122), (-104.457, 29.572), (-103.94, 29.27), (-103.11, 28.97), (-102.48, 29.76), (-101.662, 29.779), (-100.958, 29.381), (-100.456, 28.696), (-100.11, 28.11), (-99.52, 27.54), (-99.3, 26.84), (-99.02, 26.37), (-98.24, 26.06), (-97.53, 25.84), (-97.14, 25.87), (-97.528, 24.992), (-97.703, 24.272), (-97.776, 22.933), (-97.872, 22.444), (-97.699, 21.899), (-97.389, 21.411), (-97.189, 20.635), (-96.526, 19.891), (-96.292, 19.32), (-95.901, 18.828), (-94.839, 18.563), (-94.426, 18.144), (-93.549, 18.424), (-92.786, 18.525), (-92.037, 18.705), (-91.408, 18.876), (-90.772, 19.284), (-90.534, 19.867), (-90.451, 20.708), (-90.279, 21.0), (-89.601, 21.262), (-88.544, 21.494), (-87.658, 21.459), (-87.052, 21.544), (-86.812, 21.332), (-86.846, 20.85), (-87.383, 20.255), (-87.621, 19.647), (-87.437, 19.472), (-87.587, 19.04), (-87.837, 18.26), (-88.091, 18.517), (-88.3, 18.5), (-88.49, 18.487), (-88.848, 17.883), (-89.03, 18.002), (-89.151, 17.955), (-89.143, 17.808), (-90.068, 17.819), (-91.002, 17.818), (-91.002, 17.255), (-91.454, 17.252), (-91.082, 16.918), (-90.712, 16.687), (-90.601, 16.471), (-90.439, 16.41), (-90.464, 16.07), (-91.748, 16.067), (-92.229, 15.251), (-92.087, 15.065), (-92.203, 14.83), (-92.228, 14.539), (-93.359, 15.615), (-93.875, 15.94), (-94.692, 16.201), (-95.25, 16.128), (-96.053, 15.752), (-96.557, 15.654), (-97.264, 15.917), (-98.013, 16.107), (-98.948, 16.566), (-99.697, 16.706), (-100.829, 17.171), (-101.666, 17.649), (-101.919, 17.916), (-102.478, 17.976), (-103.501, 18.292), (-103.918, 18.749), (-104.992, 19.316), (-105.493, 19.947), (-105.731, 20.434), (-105.398, 20.532), (-105.501, 20.817), (-105.271, 21.076), (-105.266, 21.422), (-105.603, 21.871), (-105.693, 22.269), (-106.029, 22.774), (-106.91, 23.768), (-107.915, 24.549), (-108.402, 25.172), (-109.26, 25.581), (-109.444, 25.825), (-109.292, 26.443), (-109.801, 26.676), (-110.392, 27.162), (-110.641, 27.86), (-111.179, 27.941), (-111.76, 28.468), (-112.228, 28.954), (-112.272, 29.267), (-112.81, 30.021), (-113.164, 30.787), (-113.149, 31.171), (-113.872, 31.568), (-114.206, 31.524), (-114.776, 31.8), (-114.937, 31.393), (-114.771, 30.914), (-114.674, 30.163), (-114.331, 29.75), (-113.589, 29.062), (-113.424, 28.826), (-113.272, 28.755), (-113.14, 28.411), (-112.962, 28.425), (-112.762, 27.78), (-112.458, 27.526), (-112.245, 27.172), (-111.616, 26.663), (-111.285, 25.733), (-110.988, 25.295), (-110.71, 24.826), (-110.655, 24.299), (-110.173, 24.266), (-109.772, 23.811), (-109.409, 23.365), (-109.433, 23.186), (-109.854, 22.818), (-110.031, 22.823), (-110.295, 23.431), (-110.95, 24.001), (-111.671, 24.484), (-112.182, 24.738), (-112.149, 25.47), (-112.301, 26.012), (-112.777, 26.322), (-113.465, 26.768), (-113.597, 26.639), (-113.849, 26.9), (-114.466, 27.142), (-115.055, 27.723), (-114.982, 27.798), (-114.57, 27.741), (-114.199, 28.115), (-114.162, 28.566), (-114.932, 29.279), (-115.519, 29.556), (-115.887, 30.181), (-116.258, 30.836), (-116.722, 31.636), (-117.128, 32.535)], [(-92.228, 14.539), (-92.203, 14.83), (-92.087, 15.065), (-92.229, 15.251), (-91.748, 16.067), (-90.464, 16.07), (-90.439, 16.41), (-90.601, 16.471), (-90.712, 16.687), (-91.082, 16.918), (-91.454, 17.252), (-91.002, 17.255), (-91.002, 17.818), (-90.068, 17.819), (-89.143, 17.808), (-89.151, 17.016), (-89.229, 15.887), (-88.931, 15.887), (-88.605, 15.706), (-88.518, 15.855), (-88.225, 15.728), (-88.681, 15.346), (-89.155, 15.066), (-89.225, 14.874), (-89.146, 14.678), (-89.353, 14.424), (-89.587, 14.363), (-89.534, 14.245), (-89.722, 14.134), (-90.065, 13.882), (-90.096, 13.735), (-90.609, 13.91), (-91.232, 13.928), (-91.69, 14.126), (-92.228, 14.539)], [(-89.143, 17.808), (-89.151, 17.955), (-89.03, 18.002), (-88.848, 17.883), (-88.49, 18.487), (-88.3, 18.5), (-88.296, 18.353), (-88.107, 18.349), (-88.123, 18.077), (-88.285, 17.644), (-88.198, 17.489), (-88.303, 17.132), (-88.24, 17.036), (-88.355, 16.531), (-88.552, 16.265), (-88.732, 16.234), (-88.931, 15.887), (-89.229, 15.887), (-89.151, 17.016), (-89.143, 17.808)], [(-82.268, 23.189), (-81.404, 23.117), (-80.619, 23.106), (-79.68, 22.765), (-79.281, 22.399), (-78.347, 22.512), (-77.993, 22.277), (-77.146, 21.658), (-76.524, 21.207), (-76.195, 21.221), (-75.598, 21.017), (-75.671, 20.735), (-74.934, 20.694), (-74.178, 20.285), (-74.297, 20.05), (-74.962, 19.923), (-75.635, 19.874), (-76.324, 19.953), (-77.755, 19.855), (-77.085, 20.413), (-77.493, 20.673), (-78.137, 20.74), (-78.483, 21.029), (-78.72, 21.598), (-79.285, 21.559), (-80.217, 21.827), (-80.518, 22.037), (-81.821, 22.192), (-82.17, 22.387), (-81.795, 22.637), (-82.776, 22.688), (-83.494, 22.169), (-83.909, 22.155), (-84.052, 21.911), (-84.547, 21.801), (-84.975, 21.896), (-84.447, 22.205), (-84.23, 22.566), (-83.778, 22.788), (-83.268, 22.983), (-82.51, 23.079), (-82.268, 23.189)]]
    # State outlines derived by dissolving historical Basemap US county polygons.
    # Basemap data MIT license reproduced below.
    # Copyright (c) 2011 Jeffrey Whitaker
    # 
    # Permission is hereby granted, free of charge, to any person obtaining
    # a copy of this software and associated documentation files (the
    # "Software"), to deal in the Software without restriction, including
    # without limitation the rights to use, copy, modify, merge, publish,
    # distribute, sublicense, and/or sell copies of the Software, and to
    # permit persons to whom the Software is furnished to do so, subject to
    # the following conditions:
    # 
    # The above copyright notice and this permission notice shall be
    # included in all copies or substantial portions of the Software.
    # 
    # THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
    # EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
    # MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
    # NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
    # LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
    # OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
    # WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
    outlines += [[(-88.075, 30.249), (-88.167, 30.249), (-88.281, 30.23), (-88.313, 30.23), (-88.125, 30.284), (-88.075, 30.249)], [(-88.053, 30.507), (-88.026, 30.517), (-88.024, 30.49), (-88.053, 30.507)], [(-88.395, 30.369), (-88.473, 31.894), (-88.098, 34.892), (-88.203, 35.008), (-85.605, 34.985), (-85.184, 32.861), (-84.963, 32.424), (-85.007, 32.328), (-84.891, 32.262), (-85.061, 32.134), (-85.141, 31.857), (-85.041, 31.541), (-85.108, 31.186), (-85.002, 31.001), (-87.599, 30.997), (-87.635, 30.866), (-87.407, 30.675), (-87.448, 30.51), (-87.368, 30.433), (-87.505, 30.324), (-87.452, 30.3), (-87.801, 30.229), (-88.028, 30.221), (-87.756, 30.291), (-87.906, 30.409), (-87.919, 30.636), (-88.008, 30.685), (-88.136, 30.321), (-88.395, 30.369)], [(-179.147, 51.277), (-179.072, 51.251), (-179.127, 51.22), (-179.147, 51.277)], [(-178.992, 51.381), (-178.909, 51.341), (-178.991, 51.312), (-178.992, 51.381)], [(-178.288, 51.473), (-178.283, 51.484), (-178.272, 51.48), (-178.288, 51.473)], [(-178.761, 51.562), (-178.826, 51.547), (-178.857, 51.577), (-178.761, 51.562)], [(-179.057, 51.572), (-179.056, 51.591), (-179.034, 51.577), (-179.057, 51.572)], [(-178.577, 51.583), (-178.606, 51.598), (-178.567, 51.598), (-178.577, 51.583)], [(-178.618, 51.61), (-178.674, 51.589), (-178.681, 51.609), (-178.618, 51.61)], [(-177.798, 51.793), (-177.909, 51.597), (-178.109, 51.67), (-177.95, 51.766), (-178.225, 51.881), (-177.615, 51.855), (-177.798, 51.793)], [(-178.858, 51.821), (-178.75, 51.758), (-178.873, 51.783), (-178.858, 51.821)], [(-176.282, 51.864), (-176.29, 51.742), (-176.51, 51.763), (-176.987, 51.607), (-176.871, 51.729), (-176.911, 51.808), (-176.79, 51.817), (-176.774, 51.966), (-176.561, 51.997), (-176.576, 51.842), (-176.282, 51.864)], [(-177.146, 51.707), (-177.708, 51.703), (-177.238, 51.799), (-177.181, 51.943), (-177.045, 51.899), (-177.146, 51.707)], [(-176.124, 51.803), (-176.218, 51.875), (-175.958, 51.893), (-175.963, 51.846), (-176.124, 51.803)], [(-177.453, 51.89), (-177.442, 51.921), (-177.42, 51.902), (-177.453, 51.89)], [(-175.795, 51.958), (-175.76, 51.917), (-175.869, 51.948), (-175.795, 51.958)], [(-176.028, 51.934), (-176.051, 51.948), (-176.034, 51.956), (-176.028, 51.934)], [(-176.0, 51.942), (-176.017, 51.964), (-175.992, 51.961), (-176.0, 51.942)], [(-175.717, 51.934), (-175.726, 51.976), (-175.652, 51.965), (-175.717, 51.934)], [(-176.131, 51.959), (-176.093, 51.95), (-176.134, 51.955), (-176.131, 51.959)], [(-175.808, 51.99), (-175.878, 51.964), (-175.954, 51.983), (-175.874, 51.997), (-175.808, 51.99)], [(-175.472, 51.976), (-175.498, 51.977), (-175.432, 51.977), (-175.472, 51.976)], [(-175.989, 52.036), (-176.18, 52.0), (-176.205, 52.076), (-176.058, 52.106), (-175.989, 52.036)], [(-174.052, 52.13), (-172.959, 52.094), (-173.548, 52.029), (-174.052, 52.13)], [(-175.494, 52.169), (-175.53, 52.174), (-175.499, 52.18), (-175.494, 52.169)], [(-174.089, 52.107), (-174.737, 52.007), (-175.342, 52.022), (-174.415, 52.169), (-174.463, 52.213), (-174.256, 52.274), (-174.454, 52.319), (-174.185, 52.418), (-173.985, 52.318), (-174.199, 52.219), (-174.089, 52.107)], [(-175.128, 52.215), (-175.141, 52.228), (-175.124, 52.22), (-175.128, 52.215)], [(-172.302, 52.342), (-172.414, 52.277), (-172.633, 52.266), (-172.448, 52.391), (-172.302, 52.342)], [(-171.252, 52.53), (-171.237, 52.451), (-171.313, 52.473), (-171.252, 52.53)], [(-171.135, 52.587), (-171.118, 52.558), (-171.164, 52.566), (-171.135, 52.587)], [(-170.563, 52.675), (-170.604, 52.602), (-170.842, 52.558), (-170.728, 52.68), (-170.563, 52.675)], [(-170.053, 52.769), (-170.186, 52.723), (-170.171, 52.785), (-170.053, 52.769)], [(-169.164, 52.806), (-169.198, 52.773), (-169.249, 52.772), (-169.164, 52.806)], [(-169.667, 52.864), (-169.718, 52.775), (-170.012, 52.831), (-169.774, 52.894), (-169.667, 52.864)], [(-170.095, 52.871), (-170.02, 52.917), (-169.999, 52.884), (-170.095, 52.871)], [(-168.466, 52.975), (-168.467, 52.99), (-168.446, 52.976), (-168.466, 52.975)], [(-169.746, 53.021), (-169.666, 52.997), (-169.741, 52.952), (-169.746, 53.021)], [(-169.739, 53.065), (-169.788, 53.06), (-169.763, 53.082), (-169.739, 53.065)], [(-168.763, 53.183), (-168.344, 53.262), (-168.433, 53.334), (-168.404, 53.417), (-168.238, 53.522), (-167.786, 53.514), (-167.852, 53.378), (-168.271, 53.243), (-168.457, 53.056), (-169.102, 52.824), (-168.802, 53.028), (-168.763, 53.183)], [(-166.597, 53.884), (-166.374, 54.01), (-166.209, 53.929), (-166.541, 53.716), (-166.12, 53.855), (-166.111, 53.777), (-166.533, 53.631), (-166.656, 53.487), (-166.761, 53.514), (-166.752, 53.443), (-167.048, 53.449), (-167.622, 53.25), (-167.852, 53.309), (-167.2, 53.463), (-167.102, 53.515), (-167.163, 53.614), (-167.01, 53.635), (-167.072, 53.666), (-167.022, 53.715), (-166.806, 53.666), (-166.787, 53.735), (-167.142, 53.827), (-167.031, 53.945), (-166.677, 54.017), (-166.597, 53.884)], [(-168.041, 53.927), (-168.031, 53.937), (-168.024, 53.924), (-168.041, 53.927)], [(-166.075, 53.97), (-166.19, 53.96), (-166.197, 53.985), (-166.172, 53.998), (-166.075, 53.97)], [(-165.656, 54.119), (-166.046, 54.044), (-166.112, 54.123), (-165.983, 54.221), (-165.656, 54.119)], [(-169.569, 56.541), (-169.79, 56.618), (-169.472, 56.599), (-169.569, 56.541)], [(-170.286, 57.128), (-170.39, 57.206), (-170.151, 57.223), (-170.286, 57.128)], [(-166.135, 60.4), (-166.085, 60.325), (-165.697, 60.297), (-165.685, 60.055), (-165.55, 59.92), (-166.016, 59.865), (-166.18, 59.75), (-167.133, 59.995), (-167.343, 60.072), (-167.423, 60.195), (-166.847, 60.214), (-166.494, 60.392), (-166.135, 60.4)], [(-173.053, 60.515), (-172.919, 60.601), (-172.784, 60.458), (-172.231, 60.309), (-172.596, 60.318), (-173.053, 60.515)], [(-173.041, 60.63), (-173.116, 60.659), (-173.091, 60.699), (-173.063, 60.695), (-173.041, 60.63)], [(-170.488, 63.697), (-170.096, 63.613), (-170.008, 63.475), (-168.685, 63.296), (-168.859, 63.147), (-169.376, 63.151), (-169.638, 62.938), (-170.559, 63.355), (-171.101, 63.423), (-171.464, 63.307), (-171.739, 63.366), (-171.85, 63.485), (-171.738, 63.785), (-171.609, 63.68), (-170.951, 63.57), (-170.488, 63.697)], [(-166.192, 64.492), (-166.212, 64.471), (-166.227, 64.493), (-166.192, 64.492)], [(-168.05, 64.961), (-168.075, 64.98), (-168.049, 64.982), (-168.05, 64.961)], [(-168.931, 65.739), (-168.902, 65.77), (-168.893, 65.745), (-168.931, 65.739)], [(-165.524, 54.068), (-165.508, 54.031), (-165.573, 54.041), (-165.524, 54.068)], [(-165.234, 54.065), (-165.337, 54.07), (-165.483, 54.075), (-165.271, 54.096), (-165.234, 54.065)], [(-165.203, 54.088), (-165.141, 54.131), (-164.92, 54.116), (-165.044, 54.067), (-165.203, 54.088)], [(-164.833, 54.188), (-164.814, 54.187), (-164.849, 54.183), (-164.833, 54.188)], [(-165.478, 54.295), (-165.513, 54.213), (-165.384, 54.197), (-165.613, 54.121), (-165.58, 54.23), (-165.684, 54.25), (-165.478, 54.295)], [(-164.764, 54.225), (-164.869, 54.19), (-164.879, 54.198), (-164.764, 54.225)], [(-162.612, 54.368), (-162.781, 54.375), (-162.86, 54.425), (-162.828, 54.491), (-162.589, 54.45), (-162.612, 54.368)], [(-159.51, 54.789), (-159.598, 54.756), (-159.602, 54.814), (-159.568, 54.825), (-159.51, 54.789)], [(-159.742, 54.843), (-159.775, 54.794), (-159.82, 54.815), (-159.742, 54.843)], [(-159.203, 54.925), (-159.272, 54.864), (-159.328, 54.885), (-159.279, 54.949), (-159.203, 54.925)], [(-162.321, 54.828), (-162.438, 54.928), (-162.25, 54.976), (-162.237, 54.882), (-162.321, 54.828)], [(-159.455, 55.061), (-159.332, 54.975), (-159.458, 54.946), (-159.455, 55.061)], [(-161.878, 54.984), (-161.904, 55.027), (-161.863, 54.993), (-161.878, 54.984)], [(-159.81, 55.027), (-159.86, 55.044), (-159.844, 55.055), (-159.81, 55.027)], [(-159.295, 55.048), (-159.323, 55.065), (-159.291, 55.057), (-159.295, 55.048)], [(-161.942, 55.037), (-161.964, 55.078), (-161.928, 55.042), (-161.942, 55.037)], [(-159.783, 55.092), (-159.8, 55.06), (-159.825, 55.069), (-159.783, 55.092)], [(-160.187, 55.118), (-159.849, 55.268), (-159.905, 55.165), (-159.831, 55.126), (-160.227, 54.864), (-160.251, 54.93), (-160.078, 55.038), (-160.187, 55.118)], [(-161.577, 55.104), (-161.591, 55.061), (-161.609, 55.117), (-161.577, 55.104)], [(-161.863, 55.102), (-161.919, 55.105), (-161.92, 55.113), (-161.863, 55.102)], [(-159.713, 55.094), (-159.75, 55.104), (-159.715, 55.129), (-159.713, 55.094)], [(-161.655, 55.103), (-161.738, 55.054), (-161.772, 55.146), (-161.901, 55.142), (-161.828, 55.178), (-161.655, 55.103)], [(-159.519, 55.254), (-159.485, 55.054), (-159.649, 55.05), (-159.519, 55.254)], [(-159.664, 55.191), (-159.645, 55.17), (-159.667, 55.183), (-159.664, 55.191)], [(-161.399, 55.224), (-161.344, 55.159), (-161.439, 55.198), (-161.399, 55.224)], [(-161.53, 55.256), (-161.56, 55.207), (-161.692, 55.198), (-161.656, 55.244), (-161.53, 55.256)], [(-160.564, 55.333), (-160.469, 55.193), (-160.525, 55.13), (-160.757, 55.195), (-160.824, 55.12), (-160.797, 55.382), (-160.666, 55.399), (-160.659, 55.316), (-160.521, 55.38), (-160.564, 55.333)], [(-160.52, 55.311), (-160.344, 55.363), (-160.307, 55.303), (-160.339, 55.246), (-160.52, 55.311)], [(-160.062, 55.343), (-160.104, 55.314), (-160.113, 55.334), (-160.062, 55.343)], [(-163.122, 55.431), (-163.16, 55.405), (-163.172, 55.427), (-163.122, 55.431)], [(-160.148, 55.378), (-160.321, 55.394), (-160.35, 55.42), (-160.137, 55.451), (-160.148, 55.378)], [(-160.865, 55.527), (-161.232, 55.357), (-161.486, 55.359), (-161.358, 55.613), (-161.587, 55.62), (-161.878, 55.224), (-162.046, 55.233), (-161.961, 55.107), (-162.177, 55.154), (-162.248, 55.02), (-162.471, 55.052), (-162.521, 55.115), (-162.406, 55.12), (-162.649, 55.299), (-162.718, 55.22), (-162.58, 55.137), (-162.559, 54.955), (-162.882, 54.935), (-163.002, 55.08), (-163.188, 55.091), (-163.219, 55.03), (-163.036, 54.943), (-163.373, 54.791), (-163.144, 54.761), (-163.059, 54.661), (-163.365, 54.749), (-163.586, 54.612), (-164.232, 54.585), (-164.417, 54.432), (-164.64, 54.391), (-164.845, 54.418), (-164.945, 54.533), (-164.487, 54.922), (-163.533, 55.049), (-163.415, 54.856), (-163.334, 54.873), (-163.338, 54.956), (-163.257, 54.95), (-163.302, 55.118), (-162.882, 55.183), (-162.882, 55.274), (-162.543, 55.357), (-162.565, 55.467), (-162.257, 55.693), (-161.808, 55.892), (-160.873, 56.001), (-160.861, 55.932), (-161.019, 55.906), (-160.806, 55.738), (-160.656, 55.73), (-160.788, 55.886), (-160.277, 55.766), (-160.254, 55.85), (-160.583, 55.986), (-160.34, 56.291), (-158.856, 56.892), (-158.954, 56.843), (-158.66, 56.789), (-158.66, 57.035), (-158.376, 57.266), (-157.772, 57.547), (-157.587, 57.487), (-157.6, 57.608), (-157.711, 57.64), (-157.597, 58.089), (-157.352, 58.219), (-157.542, 58.272), (-157.536, 58.392), (-157.078, 58.708), (-156.962, 58.974), (-157.117, 58.868), (-158.19, 58.614), (-158.565, 58.803), (-158.478, 59.007), (-158.17, 59.021), (-158.418, 59.062), (-158.878, 58.717), (-158.704, 58.483), (-158.881, 58.391), (-159.063, 58.423), (-159.391, 58.762), (-159.644, 58.845), (-159.616, 58.932), (-159.91, 58.774), (-159.985, 58.87), (-160.244, 58.889), (-160.36, 59.061), (-161.683, 58.565), (-162.172, 58.648), (-161.877, 58.666), (-161.77, 58.775), (-161.839, 59.05), (-162.049, 59.254), (-161.703, 59.491), (-162.463, 60.294), (-162.178, 60.635), (-162.571, 60.252), (-162.447, 60.187), (-162.504, 59.999), (-163.349, 59.82), (-164.08, 59.828), (-164.208, 59.934), (-164.132, 59.991), (-165.133, 60.439), (-164.965, 60.537), (-165.42, 60.551), (-164.971, 60.711), (-165.043, 60.784), (-164.922, 60.82), (-165.03, 60.838), (-164.904, 60.942), (-165.067, 60.905), (-165.195, 60.98), (-164.868, 61.096), (-165.03, 61.054), (-165.308, 61.182), (-165.343, 61.071), (-165.55, 61.088), (-165.623, 61.278), (-165.915, 61.388), (-165.754, 61.499), (-165.964, 61.556), (-166.108, 61.492), (-166.183, 61.588), (-166.144, 61.724), (-166.139, 61.632), (-165.81, 61.673), (-166.094, 61.814), (-165.6, 61.86), (-165.744, 62.062), (-165.269, 62.427), (-164.77, 62.592), (-164.876, 62.806), (-164.584, 63.058), (-164.634, 63.098), (-164.423, 63.212), (-164.037, 63.261), (-163.131, 63.049), (-162.663, 63.23), (-162.271, 63.488), (-162.297, 63.54), (-162.026, 63.448), (-161.137, 63.505), (-160.766, 63.835), (-160.976, 64.236), (-161.529, 64.413), (-161.389, 64.533), (-161.015, 64.502), (-161.086, 64.537), (-160.802, 64.61), (-160.783, 64.717), (-161.176, 64.927), (-161.413, 64.763), (-162.169, 64.68), (-162.79, 64.325), (-162.858, 64.5), (-163.174, 64.64), (-163.317, 64.581), (-163.033, 64.519), (-163.151, 64.397), (-163.652, 64.567), (-164.307, 64.561), (-165.002, 64.434), (-166.19, 64.576), (-166.475, 64.719), (-166.416, 64.872), (-166.912, 65.126), (-166.638, 65.114), (-166.361, 65.289), (-167.474, 65.413), (-168.135, 65.641), (-165.805, 66.333), (-164.401, 66.581), (-163.875, 66.592), (-163.607, 66.558), (-163.939, 66.577), (-163.73, 66.491), (-163.873, 66.389), (-163.843, 66.26), (-164.093, 66.185), (-163.917, 66.19), (-163.768, 66.061), (-161.838, 66.023), (-161.485, 66.262), (-160.994, 66.234), (-161.13, 66.336), (-161.526, 66.397), (-161.913, 66.344), (-161.835, 66.27), (-161.9, 66.264), (-161.936, 66.332), (-161.875, 66.511), (-162.627, 66.86), (-162.31, 66.937), (-162.014, 66.779), (-162.074, 66.651), (-161.916, 66.551), (-161.574, 66.439), (-161.326, 66.478), (-161.882, 66.717), (-161.781, 66.892), (-161.489, 66.937), (-161.531, 66.985), (-161.85, 67.052), (-162.831, 66.994), (-163.699, 67.114), (-163.854, 67.388), (-164.144, 67.617), (-166.22, 68.269), (-166.851, 68.333), (-166.306, 68.462), (-166.2, 68.679), (-166.214, 68.88), (-164.253, 68.931), (-163.656, 69.091), (-163.11, 69.375), (-163.016, 69.538), (-163.117, 69.593), (-162.922, 69.7), (-163.013, 69.757), (-161.923, 70.292), (-161.397, 70.241), (-160.84, 70.345), (-159.648, 70.794), (-159.209, 70.87), (-159.132, 70.828), (-159.343, 70.783), (-157.841, 70.861), (-156.569, 71.353), (-156.019, 71.172), (-155.588, 71.173), (-155.514, 71.097), (-155.978, 70.962), (-155.972, 70.807), (-155.504, 70.86), (-155.344, 71.004), (-155.183, 70.978), (-155.276, 71.07), (-155.075, 71.072), (-155.032, 71.146), (-154.581, 71.007), (-154.654, 70.903), (-154.577, 70.835), (-154.182, 70.768), (-153.89, 70.886), (-153.238, 70.922), (-152.26, 70.843), (-152.189, 70.798), (-152.472, 70.689), (-152.434, 70.617), (-151.695, 70.55), (-151.946, 70.453), (-151.876, 70.431), (-151.23, 70.38), (-150.762, 70.497), (-150.113, 70.431), (-149.462, 70.518), (-148.611, 70.423), (-148.411, 70.303), (-148.107, 70.343), (-147.682, 70.2), (-145.858, 70.166), (-144.954, 69.959), (-143.575, 70.155), (-142.747, 70.043), (-141.606, 69.762), (-141.378, 69.635), (-141.003, 69.646), (-141.002, 60.306), (-140.535, 60.224), (-140.472, 60.311), (-139.989, 60.185), (-139.698, 60.34), (-139.087, 60.358), (-139.2, 60.091), (-138.702, 59.91), (-138.621, 59.771), (-137.604, 59.243), (-137.526, 58.907), (-136.827, 59.158), (-136.582, 59.165), (-136.467, 59.284), (-136.474, 59.464), (-136.302, 59.464), (-136.257, 59.624), (-135.477, 59.8), (-135.231, 59.697), (-135.027, 59.564), (-135.067, 59.422), (-134.962, 59.28), (-134.702, 59.248), (-134.251, 58.858), (-133.84, 58.728), (-133.38, 58.428), (-133.461, 58.386), (-132.252, 57.216), (-132.371, 57.095), (-132.051, 57.051), (-132.126, 56.875), (-131.872, 56.805), (-131.835, 56.602), (-131.581, 56.613), (-130.467, 56.24), (-130.426, 56.141), (-130.103, 56.117), (-130.013, 55.916), (-130.15, 55.727), (-129.98, 55.287), (-130.276, 54.973), (-130.686, 54.717), (-130.774, 54.821), (-130.916, 54.79), (-131.012, 54.996), (-130.984, 55.069), (-130.767, 55.08), (-130.72, 55.097), (-130.71, 55.129), (-131.077, 55.13), (-130.952, 55.292), (-130.723, 55.299), (-130.681, 55.313), (-130.872, 55.314), (-130.872, 55.544), (-130.786, 55.53), (-130.723, 55.596), (-130.874, 55.558), (-130.932, 55.815), (-131.216, 55.984), (-131.106, 56.057), (-131.341, 55.967), (-131.07, 55.829), (-130.928, 55.577), (-130.972, 55.385), (-131.029, 55.408), (-131.16, 55.197), (-131.327, 55.245), (-131.23, 55.298), (-131.197, 55.391), (-131.412, 55.262), (-131.835, 55.45), (-131.661, 55.558), (-131.719, 55.749), (-131.505, 55.787), (-131.705, 55.79), (-131.517, 55.843), (-131.613, 55.937), (-131.908, 55.867), (-131.771, 55.81), (-131.829, 55.667), (-131.963, 55.615), (-131.972, 55.498), (-132.183, 55.588), (-132.284, 55.762), (-132.073, 55.816), (-132.067, 55.942), (-131.962, 56.0), (-131.973, 56.167), (-131.868, 56.222), (-132.018, 56.183), (-132.07, 56.116), (-132.139, 56.156), (-132.104, 56.108), (-132.207, 56.07), (-132.135, 55.942), (-132.323, 55.852), (-132.47, 56.063), (-132.64, 56.033), (-132.718, 56.218), (-132.543, 56.332), (-132.422, 56.349), (-132.399, 56.225), (-132.302, 56.199), (-132.389, 56.491), (-132.179, 56.391), (-132.361, 56.534), (-132.281, 56.666), (-132.554, 56.715), (-132.374, 56.82), (-132.557, 56.757), (-132.77, 56.837), (-132.944, 56.985), (-132.794, 56.976), (-132.824, 57.091), (-132.999, 57.012), (-133.57, 57.185), (-133.505, 57.207), (-133.49, 57.305), (-133.238, 57.31), (-133.468, 57.364), (-133.481, 57.571), (-133.664, 57.612), (-133.655, 57.714), (-133.162, 57.6), (-133.587, 57.769), (-133.586, 57.909), (-133.709, 57.793), (-133.856, 57.95), (-133.702, 57.957), (-133.766, 58.048), (-133.888, 57.974), (-134.05, 58.062), (-134.083, 58.281), (-134.01, 58.337), (-134.131, 58.297), (-134.147, 58.199), (-134.631, 58.247), (-134.684, 58.294), (-134.61, 58.335), (-134.778, 58.393), (-134.792, 58.492), (-134.991, 58.676), (-134.939, 58.777), (-134.995, 58.811), (-135.026, 58.733), (-135.151, 58.846), (-135.209, 59.077), (-135.373, 59.268), (-135.35, 59.461), (-135.397, 59.292), (-135.541, 59.314), (-135.295, 59.088), (-135.543, 59.235), (-135.378, 59.099), (-135.393, 58.971), (-135.142, 58.616), (-135.056, 58.19), (-135.307, 58.243), (-135.447, 58.408), (-135.918, 58.381), (-135.897, 58.45), (-136.0, 58.48), (-135.873, 58.596), (-136.09, 58.816), (-136.05, 58.913), (-136.12, 58.968), (-136.151, 58.757), (-136.247, 58.753), (-136.494, 58.839), (-136.545, 58.967), (-136.592, 58.907), (-136.698, 58.994), (-136.67, 58.893), (-137.045, 59.049), (-136.916, 58.938), (-137.038, 58.916), (-137.09, 58.852), (-136.583, 58.839), (-136.357, 58.693), (-136.489, 58.598), (-136.317, 58.671), (-136.053, 58.417), (-136.112, 58.343), (-136.57, 58.311), (-136.659, 58.207), (-136.947, 58.393), (-137.672, 58.616), (-138.192, 59.02), (-139.856, 59.537), (-139.634, 59.583), (-139.486, 59.698), (-139.634, 59.875), (-139.505, 60.039), (-139.801, 59.833), (-140.314, 59.698), (-140.884, 59.738), (-141.468, 59.898), (-141.3, 59.937), (-141.292, 60.093), (-141.595, 59.962), (-142.698, 60.093), (-144.235, 60.023), (-144.049, 60.059), (-144.254, 60.183), (-144.942, 60.29), (-144.849, 60.455), (-145.126, 60.429), (-145.336, 60.338), (-145.594, 60.452), (-145.961, 60.465), (-145.802, 60.52), (-145.648, 60.661), (-146.006, 60.617), (-145.901, 60.715), (-146.253, 60.622), (-146.051, 60.77), (-146.5, 60.68), (-146.704, 60.742), (-146.304, 60.798), (-146.173, 60.866), (-146.819, 60.816), (-146.698, 60.873), (-146.746, 60.958), (-146.642, 61.075), (-146.288, 61.123), (-146.614, 61.119), (-146.973, 60.935), (-147.095, 61.01), (-147.172, 60.933), (-147.253, 60.98), (-147.378, 60.878), (-147.473, 60.958), (-147.55, 60.908), (-147.55, 61.142), (-147.602, 60.85), (-147.739, 60.935), (-147.729, 60.818), (-147.925, 60.864), (-148.144, 60.797), (-147.726, 61.267), (-148.066, 61.004), (-148.161, 61.107), (-148.374, 61.054), (-148.436, 60.975), (-148.164, 61.043), (-148.316, 60.832), (-148.393, 60.85), (-148.339, 60.807), (-148.548, 60.818), (-148.451, 60.789), (-148.633, 60.74), (-148.396, 60.78), (-148.374, 60.673), (-148.23, 60.764), (-148.257, 60.701), (-148.19, 60.608), (-148.333, 60.53), (-148.529, 60.56), (-148.692, 60.449), (-148.461, 60.546), (-148.294, 60.483), (-148.103, 60.598), (-147.964, 60.503), (-147.954, 60.423), (-148.217, 60.332), (-148.358, 60.222), (-148.208, 60.259), (-148.003, 60.176), (-148.143, 60.04), (-148.318, 60.029), (-148.347, 60.162), (-148.423, 59.954), (-148.539, 60.014), (-148.637, 59.915), (-149.117, 59.963), (-149.059, 60.061), (-149.287, 59.869), (-149.342, 60.077), (-149.421, 60.121), (-149.388, 59.983), (-149.62, 59.822), (-149.526, 59.703), (-149.639, 59.742), (-149.727, 59.949), (-149.741, 59.826), (-149.808, 59.843), (-149.738, 59.643), (-150.028, 59.789), (-149.934, 59.669), (-150.074, 59.661), (-150.297, 59.417), (-150.432, 59.397), (-150.289, 59.647), (-150.479, 59.458), (-150.565, 59.524), (-150.516, 59.592), (-150.64, 59.547), (-150.581, 59.445), (-150.74, 59.425), (-150.971, 59.199), (-151.058, 59.302), (-151.162, 59.282), (-151.126, 59.21), (-151.407, 59.279), (-151.591, 59.162), (-151.979, 59.254), (-151.887, 59.421), (-151.193, 59.562), (-151.203, 59.646), (-150.927, 59.793), (-151.504, 59.634), (-151.859, 59.75), (-151.703, 60.032), (-151.3, 60.385), (-151.264, 60.543), (-151.409, 60.721), (-150.377, 61.039), (-150.188, 60.925), (-149.77, 60.968), (-149.022, 60.841), (-150.075, 61.156), (-149.425, 61.457), (-149.543, 61.49), (-149.877, 61.384), (-149.986, 61.238), (-150.656, 61.298), (-151.025, 61.178), (-151.167, 61.046), (-151.714, 60.917), (-151.8, 60.854), (-151.71, 60.713), (-151.86, 60.753), (-152.309, 60.506), (-152.234, 60.394), (-152.557, 60.224), (-152.743, 60.224), (-152.569, 60.072), (-152.706, 59.915), (-153.286, 59.821), (-153.009, 59.831), (-153.052, 59.692), (-153.409, 59.636), (-153.375, 59.732), (-153.455, 59.792), (-153.465, 59.652), (-153.619, 59.655), (-153.578, 59.556), (-153.761, 59.543), (-153.728, 59.435), (-154.118, 59.366), (-153.946, 59.362), (-154.263, 59.138), (-154.174, 59.12), (-154.16, 59.011), (-153.704, 59.076), (-153.252, 58.856), (-153.601, 58.635), (-153.897, 58.606), (-153.93, 58.497), (-154.065, 58.486), (-153.985, 58.391), (-154.168, 58.358), (-154.103, 58.28), (-154.263, 58.176), (-154.21, 58.136), (-154.32, 58.144), (-154.318, 58.082), (-154.46, 58.146), (-154.582, 58.019), (-154.99, 58.013), (-155.109, 57.944), (-155.082, 57.872), (-155.338, 57.825), (-155.306, 57.724), (-155.597, 57.784), (-155.581, 57.672), (-155.724, 57.633), (-155.733, 57.55), (-156.034, 57.57), (-156.022, 57.44), (-156.196, 57.48), (-156.534, 57.329), (-156.322, 57.293), (-156.401, 57.233), (-156.334, 57.182), (-156.551, 56.985), (-156.749, 57.033), (-156.804, 56.906), (-156.919, 56.964), (-157.184, 56.769), (-157.437, 56.859), (-157.413, 56.769), (-157.564, 56.703), (-157.466, 56.623), (-157.764, 56.679), (-158.13, 56.538), (-157.838, 56.561), (-157.861, 56.476), (-158.403, 56.455), (-158.49, 56.342), (-158.203, 56.284), (-158.34, 56.218), (-158.113, 56.24), (-158.401, 56.156), (-158.395, 56.065), (-158.475, 56.093), (-158.431, 55.994), (-158.596, 56.045), (-158.572, 56.152), (-158.673, 55.951), (-158.839, 56.008), (-159.008, 55.89), (-159.375, 55.872), (-159.412, 55.789), (-159.528, 55.888), (-159.53, 55.665), (-159.697, 55.573), (-159.602, 55.805), (-159.811, 55.857), (-160.026, 55.792), (-160.128, 55.662), (-160.422, 55.663), (-160.357, 55.606), (-160.501, 55.479), (-160.596, 55.576), (-160.773, 55.539), (-160.667, 55.46), (-160.865, 55.527)], [(-159.395, 55.715), (-159.364, 55.774), (-159.329, 55.764), (-159.395, 55.715)], [(-159.309, 55.75), (-159.321, 55.816), (-159.279, 55.763), (-159.309, 55.75)], [(-159.145, 55.877), (-159.11, 55.828), (-159.185, 55.842), (-159.145, 55.877)], [(-160.818, 55.952), (-160.806, 55.899), (-160.932, 55.896), (-160.818, 55.952)], [(-159.964, 58.609), (-159.994, 58.609), (-159.993, 58.615), (-159.964, 58.609)], [(-160.316, 58.684), (-160.245, 58.664), (-160.274, 58.637), (-160.316, 58.684)], [(-161.057, 58.702), (-160.684, 58.815), (-160.881, 58.581), (-161.076, 58.55), (-161.057, 58.702)], [(-160.406, 58.748), (-160.427, 58.679), (-160.439, 58.689), (-160.406, 58.748)], [(-160.212, 58.852), (-160.204, 58.825), (-160.232, 58.853), (-160.212, 58.852)], [(-164.027, 59.71), (-163.931, 59.692), (-163.964, 59.679), (-164.027, 59.71)], [(-164.948, 62.596), (-165.071, 62.576), (-165.076, 62.582), (-165.013, 62.64), (-164.948, 62.596)], [(-164.94, 62.629), (-164.844, 62.656), (-164.82, 62.603), (-164.94, 62.629)], [(-162.558, 63.634), (-162.345, 63.552), (-162.708, 63.578), (-162.558, 63.634)], [(-155.75, 55.822), (-155.621, 55.908), (-155.561, 55.897), (-155.589, 55.762), (-155.75, 55.822)], [(-158.869, 55.881), (-158.702, 55.832), (-158.889, 55.81), (-158.869, 55.881)], [(-156.75, 56.035), (-156.682, 56.061), (-156.678, 56.013), (-156.75, 56.035)], [(-158.113, 56.134), (-158.092, 56.158), (-158.089, 56.149), (-158.113, 56.134)], [(-156.804, 56.177), (-156.759, 56.169), (-156.772, 56.15), (-156.804, 56.177)], [(-157.832, 56.37), (-157.827, 56.311), (-157.902, 56.342), (-157.832, 56.37)], [(-154.391, 56.558), (-154.805, 56.427), (-154.525, 56.604), (-154.391, 56.558)], [(-156.973, 56.537), (-157.169, 56.53), (-157.329, 56.528), (-157.25, 56.582), (-157.077, 56.579), (-156.973, 56.537)], [(-153.868, 56.551), (-154.362, 56.543), (-154.103, 56.618), (-153.868, 56.551)], [(-157.391, 56.638), (-157.425, 56.639), (-157.428, 56.644), (-157.391, 56.638)], [(-154.05, 56.73), (-154.022, 56.685), (-154.155, 56.686), (-154.05, 56.73)], [(-153.571, 56.893), (-153.6, 56.909), (-153.547, 56.907), (-153.571, 56.893)], [(-154.63, 57.51), (-153.983, 57.65), (-153.909, 57.442), (-153.795, 57.349), (-153.874, 57.646), (-153.649, 57.654), (-153.93, 57.697), (-153.935, 57.813), (-153.649, 57.88), (-153.515, 57.717), (-153.479, 57.842), (-153.323, 57.836), (-153.529, 57.922), (-153.485, 57.977), (-153.089, 57.865), (-153.277, 57.998), (-152.805, 57.914), (-152.903, 57.83), (-152.874, 57.738), (-152.823, 57.843), (-152.421, 57.976), (-152.324, 57.917), (-152.469, 57.889), (-152.434, 57.824), (-152.311, 57.783), (-152.497, 57.739), (-152.394, 57.685), (-152.468, 57.598), (-152.152, 57.619), (-152.347, 57.423), (-152.955, 57.52), (-152.607, 57.364), (-152.708, 57.276), (-152.985, 57.34), (-153.114, 57.308), (-152.943, 57.257), (-153.214, 57.205), (-152.87, 57.151), (-153.313, 56.991), (-153.403, 57.07), (-153.294, 57.175), (-153.35, 57.192), (-153.501, 57.14), (-153.499, 57.065), (-153.676, 57.07), (-153.543, 56.995), (-153.756, 56.875), (-153.697, 56.862), (-154.129, 56.742), (-153.85, 56.957), (-153.98, 56.962), (-153.779, 57.159), (-154.306, 56.847), (-154.313, 56.919), (-154.525, 56.992), (-154.574, 57.24), (-154.794, 57.289), (-154.63, 57.51)], [(-152.286, 57.367), (-152.286, 57.393), (-152.257, 57.386), (-152.286, 57.367)], [(-152.308, 57.753), (-152.25, 57.79), (-152.231, 57.786), (-152.231, 57.775), (-152.308, 57.753)], [(-152.724, 57.974), (-152.773, 57.923), (-152.858, 57.952), (-152.811, 57.977), (-152.724, 57.974)], [(-154.479, 58.05), (-154.514, 58.067), (-154.46, 58.062), (-154.479, 58.05)], [(-151.791, 58.247), (-151.891, 58.193), (-151.862, 58.257), (-151.791, 58.247)], [(-152.796, 57.992), (-153.42, 58.06), (-153.282, 58.148), (-153.156, 58.09), (-153.203, 58.208), (-153.001, 58.212), (-153.102, 58.258), (-153.044, 58.306), (-152.879, 58.289), (-152.936, 58.335), (-152.774, 58.367), (-152.889, 58.409), (-152.611, 58.476), (-152.666, 58.564), (-152.568, 58.621), (-152.33, 58.632), (-152.494, 58.355), (-152.328, 58.434), (-152.225, 58.357), (-152.125, 58.396), (-152.147, 58.249), (-151.964, 58.329), (-152.081, 58.154), (-152.281, 58.242), (-152.274, 58.126), (-152.554, 58.085), (-152.584, 58.187), (-152.796, 57.992)], [(-151.989, 58.912), (-152.019, 58.922), (-151.956, 58.914), (-151.989, 58.912)], [(-152.004, 58.941), (-152.075, 58.913), (-152.063, 58.947), (-152.004, 58.941)], [(-152.356, 58.915), (-152.242, 58.938), (-152.154, 58.943), (-152.356, 58.915)], [(-151.686, 59.129), (-151.709, 59.101), (-151.723, 59.12), (-151.686, 59.129)], [(-151.505, 59.146), (-151.469, 59.113), (-151.526, 59.146), (-151.505, 59.146)], [(-151.88, 59.158), (-151.796, 59.137), (-151.879, 59.148), (-151.88, 59.158)], [(-150.773, 59.308), (-150.697, 59.414), (-150.609, 59.386), (-150.773, 59.308)], [(-153.539, 59.392), (-153.391, 59.412), (-153.343, 59.356), (-153.515, 59.321), (-153.539, 59.392)], [(-149.802, 59.654), (-149.842, 59.666), (-149.839, 59.676), (-149.802, 59.654)], [(-152.579, 60.17), (-152.561, 60.095), (-152.64, 60.165), (-152.579, 60.17)], [(-152.08, 60.341), (-151.952, 60.511), (-151.839, 60.486), (-151.956, 60.368), (-152.08, 60.341)], [(-150.158, 61.161), (-150.229, 61.124), (-150.272, 61.124), (-150.22, 61.17), (-150.158, 61.161)], [(-135.643, 57.302), (-135.575, 57.094), (-135.854, 56.995), (-135.735, 57.155), (-135.872, 57.221), (-135.861, 57.331), (-135.643, 57.302)], [(-135.551, 57.161), (-135.456, 57.173), (-135.515, 57.139), (-135.551, 57.161)], [(-135.739, 57.932), (-135.292, 57.737), (-134.93, 57.759), (-134.825, 57.5), (-135.091, 57.466), (-135.638, 57.701), (-135.597, 57.651), (-135.708, 57.664), (-135.511, 57.596), (-135.587, 57.569), (-135.554, 57.455), (-135.844, 57.391), (-136.572, 57.918), (-136.56, 58.063), (-136.306, 58.127), (-136.355, 58.223), (-136.2, 58.154), (-135.801, 58.288), (-135.498, 58.169), (-135.622, 57.985), (-135.412, 58.145), (-134.913, 57.979), (-135.005, 57.884), (-135.174, 57.919), (-134.949, 57.805), (-135.023, 57.781), (-135.739, 57.932)], [(-136.314, 58.23), (-136.4, 58.272), (-136.281, 58.268), (-136.314, 58.23)], [(-136.119, 58.304), (-136.035, 58.273), (-136.157, 58.279), (-136.119, 58.304)], [(-135.538, 58.338), (-135.65, 58.325), (-135.728, 58.365), (-135.632, 58.381), (-135.538, 58.338)], [(-136.018, 58.505), (-136.0, 58.524), (-135.986, 58.517), (-136.018, 58.505)], [(-136.1, 58.596), (-136.15, 58.591), (-136.146, 58.607), (-136.1, 58.596)], [(-136.234, 58.646), (-136.218, 58.672), (-136.205, 58.63), (-136.234, 58.646)], [(-136.558, 58.896), (-136.572, 58.885), (-136.579, 58.892), (-136.558, 58.896)], [(-136.834, 58.948), (-136.785, 58.907), (-136.862, 58.942), (-136.834, 58.948)], [(-139.726, 59.639), (-139.775, 59.559), (-139.798, 59.585), (-139.726, 59.639)], [(-139.671, 59.628), (-139.64, 59.626), (-139.672, 59.624), (-139.671, 59.628)], [(-139.516, 59.714), (-139.589, 59.709), (-139.595, 59.718), (-139.516, 59.714)], [(-149.401, 59.868), (-149.377, 59.837), (-149.408, 59.852), (-149.401, 59.868)], [(-144.601, 59.797), (-144.323, 59.993), (-144.197, 60.001), (-144.601, 59.797)], [(-149.331, 59.945), (-149.34, 59.9), (-149.361, 59.906), (-149.331, 59.945)], [(-148.239, 59.938), (-148.22, 59.972), (-148.111, 59.971), (-147.993, 60.03), (-148.084, 59.96), (-148.239, 59.938)], [(-147.813, 60.056), (-147.902, 59.974), (-148.053, 59.951), (-147.888, 60.066), (-147.813, 60.056)], [(-144.394, 60.049), (-144.367, 60.0), (-144.367, 59.989), (-144.394, 60.049)], [(-147.919, 59.776), (-147.213, 60.249), (-147.183, 60.361), (-146.999, 60.341), (-147.105, 60.262), (-146.919, 60.306), (-147.358, 60.041), (-147.353, 59.961), (-147.491, 59.941), (-147.454, 59.867), (-147.919, 59.776)], [(-148.123, 59.987), (-147.971, 60.16), (-147.891, 60.116), (-148.123, 59.987)], [(-144.341, 60.144), (-144.349, 60.091), (-144.431, 60.153), (-144.341, 60.144)], [(-144.263, 60.168), (-144.312, 60.162), (-144.263, 60.174), (-144.263, 60.168)], [(-147.34, 60.275), (-147.496, 60.266), (-147.341, 60.306), (-147.34, 60.275)], [(-148.149, 60.294), (-147.99, 60.369), (-148.024, 60.282), (-148.149, 60.294)], [(-145.174, 60.36), (-145.21, 60.304), (-145.299, 60.33), (-145.174, 60.36)], [(-145.042, 60.357), (-145.077, 60.352), (-145.04, 60.367), (-145.042, 60.357)], [(-145.086, 60.399), (-145.108, 60.308), (-145.137, 60.296), (-145.161, 60.342), (-145.086, 60.399)], [(-146.694, 60.28), (-146.524, 60.351), (-146.725, 60.36), (-146.591, 60.491), (-146.09, 60.408), (-146.607, 60.241), (-146.694, 60.28)], [(-147.691, 60.405), (-147.619, 60.369), (-147.761, 60.156), (-147.956, 60.229), (-147.793, 60.476), (-147.715, 60.448), (-147.563, 60.58), (-147.691, 60.405)], [(-146.29, 60.516), (-145.761, 60.607), (-146.33, 60.458), (-146.29, 60.516)], [(-147.484, 60.619), (-147.451, 60.7), (-147.308, 60.661), (-147.484, 60.619)], [(-148.216, 60.755), (-148.108, 60.743), (-148.091, 60.662), (-148.157, 60.618), (-148.216, 60.755)], [(-147.357, 60.7), (-147.415, 60.704), (-147.362, 60.715), (-147.357, 60.7)], [(-148.02, 60.725), (-147.965, 60.752), (-147.846, 60.695), (-147.933, 60.656), (-148.02, 60.725)], [(-147.404, 60.72), (-147.488, 60.728), (-147.381, 60.735), (-147.404, 60.72)], [(-147.431, 60.877), (-147.453, 60.87), (-147.46, 60.878), (-147.431, 60.877)], [(-147.142, 60.854), (-147.326, 60.877), (-147.072, 60.894), (-147.142, 60.854)], [(-147.222, 70.232), (-147.184, 70.22), (-147.257, 70.216), (-147.222, 70.232)], [(-133.528, 54.834), (-133.528, 54.763), (-133.547, 54.831), (-133.528, 54.834)], [(-132.871, 54.701), (-133.164, 54.946), (-133.217, 55.244), (-133.102, 55.241), (-132.671, 54.676), (-132.871, 54.701)], [(-133.467, 55.245), (-133.359, 55.346), (-133.232, 55.268), (-133.341, 55.206), (-133.467, 55.245)], [(-133.674, 55.371), (-133.578, 55.43), (-133.458, 55.398), (-133.609, 55.237), (-133.674, 55.371)], [(-133.409, 55.408), (-133.444, 55.385), (-133.435, 55.423), (-133.409, 55.408)], [(-133.293, 55.445), (-133.254, 55.407), (-133.325, 55.414), (-133.293, 55.445)], [(-133.644, 55.421), (-133.639, 55.439), (-133.616, 55.432), (-133.644, 55.421)], [(-133.621, 55.451), (-133.517, 55.528), (-133.426, 55.464), (-133.621, 55.451)], [(-133.82, 55.436), (-133.604, 55.55), (-133.587, 55.504), (-133.82, 55.436)], [(-133.447, 55.553), (-133.339, 55.569), (-133.288, 55.503), (-133.366, 55.454), (-133.447, 55.553)], [(-133.706, 55.606), (-133.714, 55.583), (-133.727, 55.601), (-133.706, 55.606)], [(-133.623, 55.643), (-133.608, 55.684), (-133.545, 55.648), (-133.623, 55.643)], [(-133.701, 55.779), (-133.556, 55.835), (-133.314, 55.793), (-133.508, 55.767), (-133.533, 55.694), (-133.701, 55.779)], [(-133.262, 55.775), (-133.292, 55.914), (-133.219, 55.827), (-133.262, 55.775)], [(-133.691, 55.891), (-133.688, 55.852), (-133.703, 55.891), (-133.691, 55.891)], [(-134.131, 55.898), (-134.282, 55.829), (-134.344, 55.843), (-134.336, 55.927), (-134.131, 55.898)], [(-133.384, 55.877), (-133.392, 55.889), (-133.375, 55.888), (-133.384, 55.877)], [(-133.49, 55.878), (-133.505, 55.892), (-133.484, 55.886), (-133.49, 55.878)], [(-133.421, 55.88), (-133.414, 55.893), (-133.404, 55.889), (-133.421, 55.88)], [(-133.861, 55.849), (-133.94, 55.918), (-133.854, 55.932), (-133.861, 55.849)], [(-133.494, 55.905), (-133.482, 55.914), (-133.477, 55.903), (-133.494, 55.905)], [(-133.339, 55.955), (-133.307, 55.931), (-133.338, 55.91), (-133.339, 55.955)], [(-132.998, 56.154), (-132.987, 56.179), (-132.978, 56.154), (-132.998, 56.154)], [(-133.001, 56.241), (-132.95, 56.203), (-133.006, 56.223), (-133.001, 56.241)], [(-134.806, 56.236), (-135.058, 56.529), (-134.979, 56.628), (-135.119, 56.598), (-135.399, 56.779), (-135.313, 57.045), (-135.423, 57.168), (-135.359, 57.244), (-135.478, 57.257), (-135.553, 57.233), (-135.696, 57.357), (-135.555, 57.427), (-135.549, 57.509), (-135.356, 57.554), (-134.806, 57.342), (-134.955, 57.309), (-134.842, 57.249), (-134.616, 56.637), (-134.66, 56.182), (-134.806, 56.236)], [(-132.991, 56.277), (-132.996, 56.249), (-133.004, 56.257), (-132.991, 56.277)], [(-133.935, 56.301), (-133.962, 56.29), (-133.959, 56.298), (-133.935, 56.301)], [(-133.807, 56.421), (-133.806, 56.396), (-133.821, 56.412), (-133.807, 56.421)], [(-133.859, 56.43), (-133.934, 56.375), (-133.864, 56.277), (-133.976, 56.335), (-133.982, 56.28), (-133.881, 56.223), (-133.957, 56.203), (-133.956, 56.095), (-134.087, 56.225), (-134.19, 56.153), (-134.093, 56.095), (-134.171, 56.022), (-134.292, 56.353), (-134.194, 56.41), (-134.223, 56.475), (-134.041, 56.422), (-134.32, 56.558), (-134.277, 56.62), (-134.419, 56.847), (-134.317, 56.909), (-134.147, 56.859), (-134.273, 56.934), (-134.141, 56.951), (-133.942, 56.733), (-133.869, 56.734), (-133.891, 56.808), (-133.748, 56.774), (-133.76, 56.676), (-133.695, 56.596), (-133.872, 56.603), (-133.929, 56.5), (-133.859, 56.43)], [(-133.813, 56.493), (-133.786, 56.456), (-133.839, 56.491), (-133.813, 56.493)], [(-133.105, 57.006), (-132.541, 56.585), (-133.042, 56.518), (-133.025, 56.605), (-133.277, 56.816), (-133.32, 56.738), (-133.106, 56.618), (-133.089, 56.524), (-133.204, 56.448), (-133.638, 56.439), (-133.69, 56.839), (-133.869, 56.846), (-134.049, 57.029), (-133.888, 57.098), (-133.105, 57.006)], [(-135.481, 57.248), (-135.443, 57.184), (-135.51, 57.224), (-135.481, 57.248)], [(-133.516, 57.227), (-133.545, 57.24), (-133.538, 57.252), (-133.516, 57.227)], [(-133.843, 57.299), (-133.867, 57.293), (-133.857, 57.312), (-133.843, 57.299)], [(-133.807, 57.31), (-133.825, 57.29), (-133.833, 57.313), (-133.807, 57.31)], [(-134.17, 58.067), (-133.905, 57.807), (-133.807, 57.579), (-134.229, 58.017), (-134.334, 57.993), (-134.295, 57.864), (-133.936, 57.614), (-133.857, 57.464), (-134.057, 57.475), (-133.867, 57.362), (-134.08, 57.346), (-134.155, 57.208), (-134.614, 57.014), (-134.647, 57.226), (-134.517, 57.315), (-134.579, 57.4), (-134.464, 57.392), (-134.732, 57.722), (-134.785, 58.097), (-134.961, 58.404), (-134.73, 58.274), (-134.7, 58.161), (-134.177, 58.16), (-134.17, 58.067)], [(-134.214, 57.895), (-134.109, 57.801), (-134.101, 57.776), (-134.19, 57.834), (-134.214, 57.895)], [(-134.195, 57.937), (-134.234, 57.903), (-134.279, 57.956), (-134.195, 57.937)], [(-134.105, 58.097), (-134.145, 58.09), (-134.148, 58.105), (-134.105, 58.097)], [(-134.923, 58.487), (-134.851, 58.431), (-134.806, 58.374), (-134.841, 58.37), (-134.923, 58.487)], [(-135.021, 58.519), (-134.94, 58.471), (-135.032, 58.514), (-135.021, 58.519)], [(-134.908, 58.554), (-134.921, 58.573), (-134.895, 58.558), (-134.908, 58.554)], [(-135.296, 58.959), (-135.334, 58.944), (-135.349, 59.02), (-135.296, 58.959)], [(178.904, 51.615), (179.468, 51.372), (179.262, 51.358), (178.626, 51.637), (178.904, 51.615)], [(178.246, 51.817), (178.31, 51.82), (178.381, 51.764), (178.309, 51.776), (178.246, 51.817)], [(178.022, 51.871), (178.024, 51.881), (178.033, 51.875), (178.022, 51.871)], [(178.592, 51.953), (178.485, 51.91), (178.447, 51.978), (178.592, 51.953)], [(179.476, 51.937), (179.622, 52.025), (179.778, 51.962), (179.639, 51.872), (179.476, 51.937)], [(177.608, 51.955), (177.374, 51.92), (177.312, 51.826), (177.2, 51.895), (177.484, 51.985), (177.603, 52.137), (177.676, 52.092), (177.533, 51.97), (177.608, 51.955)], [(178.133, 51.987), (178.119, 52.052), (178.191, 52.004), (178.133, 51.987)], [(177.362, 52.117), (177.363, 52.126), (177.371, 52.122), (177.362, 52.117)], [(175.967, 52.36), (175.903, 52.337), (175.874, 52.371), (175.967, 52.36)], [(173.773, 52.51), (173.726, 52.357), (173.356, 52.406), (173.773, 52.51)], [(174.109, 52.709), (174.097, 52.743), (174.159, 52.707), (174.109, 52.709)], [(174.004, 52.744), (173.973, 52.729), (173.954, 52.751), (174.004, 52.744)], [(173.862, 52.774), (173.932, 52.759), (173.94, 52.752), (173.862, 52.774)], [(172.64, 52.925), (172.462, 52.927), (172.643, 53.005), (173.107, 52.993), (173.428, 52.831), (172.904, 52.762), (172.64, 52.925)], [(-132.613, 54.774), (-132.801, 54.934), (-132.665, 54.912), (-132.613, 54.774)], [(-131.218, 54.927), (-131.353, 54.859), (-131.492, 54.93), (-131.266, 54.999), (-131.218, 54.927)], [(-131.498, 54.993), (-131.52, 54.959), (-131.539, 54.997), (-131.498, 54.993)], [(-131.252, 55.012), (-131.275, 55.026), (-131.241, 55.037), (-131.252, 55.012)], [(-132.902, 55.064), (-132.935, 55.068), (-132.907, 55.078), (-132.902, 55.064)], [(-131.191, 55.108), (-131.213, 55.045), (-131.241, 55.093), (-131.191, 55.108)], [(-132.884, 55.028), (-132.839, 55.196), (-132.685, 55.034), (-132.884, 55.028)], [(-131.642, 55.012), (-131.57, 55.284), (-131.327, 55.169), (-131.389, 55.012), (-131.642, 55.012)], [(-132.95, 55.186), (-132.875, 55.22), (-132.888, 55.171), (-132.95, 55.186)], [(-131.456, 55.268), (-131.428, 55.239), (-131.46, 55.266), (-131.456, 55.268)], [(-131.615, 55.289), (-131.775, 55.136), (-131.854, 55.421), (-131.615, 55.289)], [(-131.027, 55.299), (-131.044, 55.297), (-131.039, 55.306), (-131.027, 55.299)], [(-131.638, 55.332), (-131.606, 55.303), (-131.661, 55.336), (-131.638, 55.332)], [(-130.968, 55.316), (-130.948, 55.381), (-130.931, 55.337), (-130.968, 55.316)], [(-131.848, 55.518), (-131.755, 55.517), (-131.831, 55.479), (-131.848, 55.518)], [(-133.025, 55.36), (-133.177, 55.587), (-133.439, 55.645), (-133.173, 55.815), (-133.3, 56.09), (-133.383, 55.896), (-133.503, 55.952), (-133.394, 56.017), (-133.719, 55.893), (-133.812, 55.936), (-133.562, 56.088), (-133.643, 56.128), (-133.543, 56.161), (-133.68, 56.211), (-133.626, 56.358), (-133.163, 56.317), (-133.056, 56.125), (-132.505, 55.815), (-132.463, 55.674), (-132.143, 55.458), (-132.515, 55.577), (-132.609, 55.482), (-132.289, 55.451), (-132.48, 55.421), (-132.167, 55.363), (-132.099, 55.281), (-132.207, 55.218), (-131.996, 55.259), (-132.001, 55.104), (-132.198, 55.005), (-131.985, 55.028), (-131.958, 54.791), (-132.03, 54.701), (-132.308, 54.719), (-132.37, 54.9), (-132.61, 54.966), (-132.542, 55.098), (-132.633, 55.055), (-132.581, 55.166), (-132.656, 55.237), (-132.685, 55.144), (-132.845, 55.269), (-133.016, 55.203), (-133.058, 55.267), (-133.244, 55.292), (-133.227, 55.382), (-133.025, 55.36)], [(-131.724, 55.563), (-131.719, 55.536), (-131.73, 55.543), (-131.724, 55.563)], [(-131.815, 55.852), (-131.839, 55.849), (-131.838, 55.856), (-131.815, 55.852)], [(-131.69, 55.89), (-131.589, 55.853), (-131.717, 55.857), (-131.69, 55.89)], [(-132.029, 56.093), (-131.986, 56.028), (-132.033, 55.976), (-132.07, 56.031), (-132.029, 56.093)], [(-132.921, 56.148), (-132.898, 56.1), (-132.94, 56.125), (-132.921, 56.148)], [(-132.942, 56.19), (-132.948, 56.164), (-132.986, 56.196), (-132.942, 56.19)], [(-133.002, 56.431), (-132.629, 56.416), (-132.662, 56.275), (-132.878, 56.24), (-133.068, 56.334), (-133.002, 56.431)], [(-132.537, 56.42), (-132.407, 56.387), (-132.559, 56.365), (-132.537, 56.42)], [(-132.63, 56.488), (-132.6, 56.449), (-132.653, 56.483), (-132.63, 56.488)], [(-132.581, 56.511), (-132.595, 56.489), (-132.615, 56.509), (-132.581, 56.511)], [(-132.446, 56.541), (-132.471, 56.513), (-132.474, 56.543), (-132.446, 56.541)], [(-132.531, 56.563), (-132.539, 56.513), (-132.565, 56.528), (-132.531, 56.563)], [(-132.447, 56.597), (-132.451, 56.564), (-132.46, 56.566), (-132.447, 56.597)], [(-132.57, 56.634), (-132.336, 56.662), (-132.329, 56.652), (-132.5, 56.605), (-132.57, 56.634)], [(-132.82, 56.978), (-132.837, 57.02), (-132.814, 56.983), (-132.82, 56.978)], [(-111.075, 31.332), (-114.814, 32.494), (-114.702, 32.746), (-114.539, 32.75), (-114.469, 32.845), (-114.511, 33.023), (-114.706, 33.088), (-114.731, 33.302), (-114.725, 33.405), (-114.525, 33.552), (-114.535, 33.935), (-114.416, 34.108), (-114.134, 34.266), (-114.387, 34.458), (-114.47, 34.711), (-114.635, 34.875), (-114.647, 35.102), (-114.569, 35.183), (-114.754, 36.091), (-114.405, 36.147), (-114.148, 36.028), (-114.047, 36.194), (-114.051, 37.0), (-109.045, 36.999), (-109.05, 31.333), (-111.075, 31.332)], [(-91.129, 33.034), (-94.043, 33.019), (-94.043, 33.552), (-94.382, 33.544), (-94.486, 33.638), (-94.431, 35.394), (-94.618, 36.499), (-90.152, 36.498), (-90.064, 36.303), (-90.378, 35.996), (-89.733, 36.001), (-89.647, 35.895), (-89.956, 35.733), (-89.851, 35.657), (-89.957, 35.591), (-89.909, 35.521), (-90.033, 35.553), (-90.042, 35.397), (-90.099, 35.479), (-90.179, 35.385), (-90.075, 35.384), (-90.169, 35.279), (-90.065, 35.138), (-90.296, 35.04), (-90.245, 34.921), (-90.307, 34.846), (-90.48, 34.883), (-90.452, 34.74), (-90.523, 34.802), (-90.568, 34.725), (-90.466, 34.674), (-90.588, 34.671), (-90.571, 34.42), (-90.669, 34.313), (-90.766, 34.362), (-90.848, 34.207), (-90.929, 34.245), (-90.811, 34.156), (-90.954, 34.138), (-90.871, 34.081), (-90.968, 33.963), (-91.088, 33.975), (-90.988, 33.785), (-91.147, 33.732), (-91.031, 33.678), (-91.229, 33.678), (-91.13, 33.606), (-91.231, 33.561), (-91.235, 33.439), (-91.118, 33.454), (-91.208, 33.402), (-91.058, 33.445), (-91.142, 33.349), (-91.106, 33.242), (-91.044, 33.275), (-91.09, 33.14), (-91.202, 33.125), (-91.129, 33.034)], [(-122.333, 37.591), (-122.111, 37.508), (-122.163, 37.668), (-122.331, 37.784), (-122.316, 37.897), (-122.43, 37.963), (-122.273, 38.074), (-122.49, 38.112), (-122.438, 37.881), (-122.529, 37.815), (-122.857, 38.017), (-123.024, 37.995), (-122.977, 38.268), (-123.725, 38.917), (-123.852, 39.832), (-124.363, 40.261), (-124.409, 40.443), (-124.137, 40.926), (-124.165, 41.13), (-124.063, 41.44), (-124.147, 41.718), (-124.256, 41.783), (-124.212, 41.998), (-119.999, 41.995), (-120.001, 39.0), (-117.5, 37.22), (-114.633, 35.002), (-114.387, 34.458), (-114.134, 34.266), (-114.434, 34.087), (-114.535, 33.935), (-114.525, 33.552), (-114.726, 33.404), (-114.706, 33.088), (-114.511, 33.023), (-114.469, 32.845), (-114.616, 32.728), (-117.125, 32.534), (-117.169, 32.672), (-117.246, 32.669), (-117.315, 33.094), (-117.47, 33.296), (-118.133, 33.753), (-118.411, 33.742), (-118.52, 34.028), (-118.805, 34.001), (-119.13, 34.1), (-119.559, 34.413), (-120.471, 34.448), (-120.646, 34.581), (-120.644, 35.14), (-120.856, 35.206), (-120.885, 35.43), (-121.285, 35.663), (-121.503, 36.0), (-121.903, 36.306), (-121.979, 36.58), (-121.842, 36.63), (-121.792, 36.815), (-121.895, 36.962), (-122.106, 36.956), (-122.405, 37.196), (-122.401, 37.359), (-122.52, 37.537), (-122.478, 37.811), (-122.385, 37.791), (-122.333, 37.591)], [(-123.0, 37.703), (-123.011, 37.692), (-123.012, 37.707), (-123.0, 37.703)], [(-122.372, 37.811), (-122.37, 37.832), (-122.363, 37.808), (-122.372, 37.811)], [(-122.418, 37.853), (-122.439, 37.868), (-122.421, 37.87), (-122.418, 37.853)], [(-120.196, 34.004), (-120.043, 34.036), (-119.97, 33.944), (-120.122, 33.896), (-120.196, 34.004)], [(-120.465, 34.038), (-120.368, 34.076), (-120.302, 34.024), (-120.465, 34.038)], [(-118.488, 32.845), (-118.569, 33.029), (-118.357, 32.817), (-118.488, 32.845)], [(-119.466, 33.259), (-119.546, 33.233), (-119.579, 33.279), (-119.466, 33.259)], [(-118.308, 33.33), (-118.465, 33.326), (-118.603, 33.478), (-118.37, 33.409), (-118.308, 33.33)], [(-119.033, 33.465), (-119.048, 33.484), (-119.029, 33.489), (-119.033, 33.465)], [(-119.392, 34.003), (-119.396, 34.006), (-119.357, 34.016), (-119.392, 34.003)], [(-119.923, 34.069), (-119.638, 34.013), (-119.521, 34.034), (-119.758, 33.959), (-119.923, 34.069)], [(-102.042, 36.993), (-109.045, 36.999), (-109.05, 41.001), (-102.052, 41.002), (-102.042, 36.993)], [(-73.422, 41.048), (-73.368, 41.088), (-73.352, 41.088), (-73.422, 41.048)], [(-73.549, 41.307), (-73.487, 42.05), (-71.801, 42.024), (-71.798, 41.417), (-71.861, 41.32), (-72.917, 41.282), (-73.657, 40.985), (-73.728, 41.101), (-73.483, 41.213), (-73.549, 41.307)], [(-75.694, 38.46), (-75.788, 39.722), (-75.518, 39.836), (-75.405, 39.796), (-75.613, 39.621), (-75.59, 39.462), (-75.403, 39.255), (-75.304, 38.913), (-75.089, 38.797), (-75.049, 38.451), (-75.694, 38.46)], [(-75.565, 39.583), (-75.579, 39.592), (-75.58, 39.599), (-75.565, 39.583)], [(-75.556, 39.606), (-75.572, 39.624), (-75.559, 39.63), (-75.556, 39.606)], [(-77.041, 38.995), (-76.909, 38.893), (-77.039, 38.792), (-77.12, 38.934), (-77.041, 38.995)], [(-83.413, 29.668), (-84.024, 30.103), (-84.359, 30.058), (-84.342, 29.967), (-84.423, 29.983), (-84.436, 29.964), (-84.349, 29.897), (-84.512, 29.917), (-84.888, 29.722), (-84.904, 29.786), (-85.345, 29.655), (-85.398, 29.74), (-85.414, 29.853), (-85.354, 29.685), (-85.303, 29.808), (-85.405, 29.938), (-86.223, 30.344), (-86.751, 30.392), (-87.518, 30.28), (-87.367, 30.44), (-87.448, 30.51), (-87.407, 30.675), (-87.635, 30.866), (-87.599, 30.997), (-85.002, 31.001), (-84.865, 30.712), (-82.215, 30.569), (-82.162, 30.358), (-82.037, 30.378), (-82.044, 30.73), (-81.95, 30.827), (-81.433, 30.703), (-81.241, 29.739), (-80.966, 29.148), (-80.575, 28.585), (-80.566, 28.096), (-80.031, 26.796), (-80.128, 25.772), (-80.155, 25.665), (-80.198, 25.744), (-80.297, 25.622), (-80.31, 25.373), (-80.419, 25.236), (-81.08, 25.119), (-81.353, 25.822), (-81.727, 25.907), (-81.869, 26.379), (-82.025, 26.513), (-82.106, 26.484), (-82.182, 26.682), (-82.093, 26.666), (-82.063, 26.95), (-82.175, 26.917), (-82.147, 26.79), (-82.26, 26.717), (-82.746, 27.539), (-82.651, 27.523), (-82.393, 27.838), (-82.414, 27.901), (-82.461, 27.938), (-82.472, 27.823), (-82.554, 27.848), (-82.554, 27.967), (-82.679, 27.994), (-82.72, 27.936), (-82.587, 27.817), (-82.733, 27.613), (-82.849, 27.863), (-82.841, 27.937), (-82.832, 27.909), (-82.783, 28.056), (-82.805, 28.172), (-82.665, 28.484), (-82.689, 28.906), (-82.805, 29.147), (-83.053, 29.131), (-83.218, 29.42), (-83.4, 29.517), (-83.413, 29.668)], [(-85.114, 29.689), (-85.125, 29.628), (-85.223, 29.678), (-85.114, 29.689)], [(-84.714, 29.741), (-84.777, 29.692), (-84.958, 29.613), (-85.051, 29.587), (-85.097, 29.625), (-84.714, 29.741)], [(-84.58, 29.807), (-84.675, 29.786), (-84.574, 29.831), (-84.58, 29.807)], [(-82.756, 27.576), (-82.765, 27.589), (-82.762, 27.603), (-82.756, 27.576)], [(-82.431, 27.839), (-82.442, 27.824), (-82.439, 27.84), (-82.431, 27.839)], [(-82.435, 27.884), (-82.424, 27.868), (-82.438, 27.865), (-82.435, 27.884)], [(-82.822, 27.964), (-82.823, 28.045), (-82.835, 28.095), (-82.813, 28.037), (-82.822, 27.964)], [(-82.843, 28.111), (-82.838, 28.114), (-82.832, 28.107), (-82.843, 28.111)], [(-82.841, 28.163), (-82.852, 28.21), (-82.838, 28.235), (-82.841, 28.163)], [(-82.115, 24.55), (-82.135, 24.599), (-82.1, 24.575), (-82.115, 24.55)], [(-81.451, 24.747), (-81.298, 24.654), (-81.813, 24.546), (-81.451, 24.747)], [(-81.26, 24.675), (-81.243, 24.674), (-81.282, 24.654), (-81.26, 24.675)], [(-81.303, 24.714), (-81.325, 24.767), (-81.297, 24.717), (-81.303, 24.714)], [(-82.149, 26.478), (-82.014, 26.452), (-82.177, 26.472), (-82.255, 26.708), (-82.149, 26.478)], [(-81.124, 24.705), (-81.022, 24.733), (-80.987, 24.761), (-80.91, 24.782), (-80.906, 24.77), (-81.078, 24.692), (-81.124, 24.705)], [(-80.885, 24.792), (-80.893, 24.786), (-80.907, 24.784), (-80.885, 24.792)], [(-80.796, 24.812), (-80.793, 24.844), (-80.781, 24.841), (-80.796, 24.812)], [(-80.697, 24.909), (-80.705, 24.899), (-80.7, 24.909), (-80.697, 24.909)], [(-80.546, 24.997), (-80.35, 25.211), (-80.175, 25.518), (-80.377, 25.13), (-80.572, 24.954), (-80.658, 24.891), (-80.767, 24.836), (-80.546, 24.997)], [(-84.885, 30.735), (-85.108, 31.186), (-85.041, 31.541), (-85.142, 31.782), (-85.062, 32.132), (-84.891, 32.262), (-85.007, 32.328), (-84.963, 32.424), (-85.184, 32.861), (-85.605, 34.985), (-83.109, 35.001), (-83.339, 34.682), (-83.035, 34.483), (-82.877, 34.475), (-82.557, 33.945), (-81.926, 33.463), (-81.94, 33.345), (-81.744, 33.141), (-81.492, 33.009), (-81.419, 32.629), (-81.187, 32.464), (-81.117, 32.118), (-80.842, 32.003), (-81.204, 31.719), (-81.133, 31.623), (-81.26, 31.548), (-81.177, 31.517), (-81.288, 31.211), (-81.494, 30.978), (-81.403, 30.958), (-81.444, 30.71), (-82.017, 30.792), (-82.05, 30.362), (-82.193, 30.379), (-82.215, 30.569), (-84.885, 30.735)], [(-166.209, 23.784), (-166.214, 23.784), (-166.215, 23.787), (-166.209, 23.784)], [(-166.221, 23.854), (-166.218, 23.861), (-166.217, 23.854), (-166.221, 23.854)], [(-166.28, 23.866), (-166.284, 23.873), (-166.279, 23.87), (-166.28, 23.866)], [(-166.245, 23.872), (-166.248, 23.868), (-166.253, 23.873), (-166.245, 23.872)], [(-168.001, 25.005), (-167.996, 24.998), (-167.999, 24.997), (-168.001, 25.005)], [(-171.72, 25.763), (-171.751, 25.781), (-171.722, 25.79), (-171.72, 25.763)], [(-173.957, 26.062), (-173.983, 26.086), (-173.969, 26.089), (-173.957, 26.062)], [(-175.934, 27.76), (-175.942, 27.753), (-175.944, 27.758), (-175.934, 27.76)], [(-175.905, 27.763), (-175.895, 27.765), (-175.896, 27.762), (-175.905, 27.763)], [(-175.817, 27.782), (-175.812, 27.778), (-175.818, 27.78), (-175.817, 27.782)], [(-175.862, 27.782), (-175.859, 27.787), (-175.858, 27.783), (-175.862, 27.782)], [(-175.744, 27.908), (-175.738, 27.914), (-175.741, 27.907), (-175.744, 27.908)], [(-175.741, 27.92), (-175.737, 27.928), (-175.734, 27.927), (-175.741, 27.92)], [(-178.295, 28.389), (-178.308, 28.395), (-178.291, 28.407), (-178.295, 28.389)], [(-155.086, 19.728), (-155.006, 19.739), (-154.81, 19.522), (-154.839, 19.464), (-155.515, 19.133), (-155.672, 18.917), (-155.884, 19.039), (-155.923, 19.479), (-156.064, 19.731), (-155.832, 19.983), (-155.883, 20.263), (-155.27, 20.015), (-155.086, 19.855), (-155.086, 19.728)], [(-156.691, 20.514), (-156.611, 20.594), (-156.543, 20.58), (-156.544, 20.523), (-156.691, 20.514)], [(-156.053, 20.654), (-156.438, 20.601), (-156.464, 20.782), (-156.679, 20.871), (-156.643, 21.028), (-156.475, 20.895), (-156.243, 20.938), (-155.988, 20.777), (-156.053, 20.654)], [(-157.061, 20.891), (-156.837, 20.864), (-156.838, 20.765), (-156.968, 20.735), (-157.061, 20.891)], [(-156.894, 21.054), (-157.08, 21.106), (-157.313, 21.106), (-157.257, 21.227), (-156.713, 21.162), (-156.894, 21.054)], [(-157.793, 21.436), (-157.789, 21.436), (-157.793, 21.434), (-157.793, 21.436)], [(-158.114, 21.33), (-158.28, 21.576), (-157.969, 21.713), (-157.841, 21.459), (-157.787, 21.416), (-157.732, 21.456), (-157.652, 21.314), (-157.81, 21.258), (-158.114, 21.33)], [(-160.543, 21.667), (-160.549, 21.645), (-160.556, 21.668), (-160.543, 21.667)], [(-160.248, 21.83), (-160.113, 21.995), (-160.059, 21.996), (-160.206, 21.78), (-160.248, 21.83)], [(-159.615, 21.902), (-159.788, 22.018), (-159.726, 22.152), (-159.56, 22.229), (-159.316, 22.187), (-159.357, 21.94), (-159.615, 21.902)], [(-161.936, 23.054), (-161.911, 23.066), (-161.91, 23.055), (-161.936, 23.054)], [(-164.706, 23.569), (-164.711, 23.584), (-164.689, 23.575), (-164.706, 23.569)], [(-166.17, 23.731), (-166.17, 23.726), (-166.174, 23.736), (-166.17, 23.731)], [(-117.009, 41.998), (-117.027, 43.832), (-116.894, 44.16), (-117.198, 44.274), (-117.243, 44.397), (-117.062, 44.727), (-116.852, 44.888), (-116.848, 45.023), (-116.464, 45.616), (-116.547, 45.751), (-116.86, 45.907), (-117.063, 46.353), (-117.032, 48.999), (-116.049, 49.001), (-116.049, 47.977), (-115.724, 47.697), (-115.747, 47.543), (-115.653, 47.476), (-115.729, 47.429), (-115.327, 47.256), (-114.767, 46.697), (-114.321, 46.647), (-114.446, 46.174), (-114.527, 46.146), (-114.388, 45.882), (-114.566, 45.774), (-114.495, 45.703), (-114.559, 45.566), (-114.333, 45.459), (-113.987, 45.705), (-113.807, 45.602), (-113.739, 45.33), (-113.452, 45.059), (-113.455, 44.865), (-113.131, 44.773), (-113.004, 44.451), (-112.855, 44.36), (-112.781, 44.485), (-112.387, 44.448), (-112.286, 44.568), (-111.472, 44.541), (-111.489, 44.705), (-111.385, 44.755), (-111.049, 44.474), (-111.047, 42.002), (-117.009, 41.998)], [(-90.354, 38.214), (-90.113, 38.849), (-90.44, 38.967), (-90.628, 38.892), (-90.73, 39.256), (-91.368, 39.729), (-91.51, 40.128), (-91.373, 40.399), (-91.405, 40.555), (-91.124, 40.669), (-90.952, 40.954), (-90.947, 41.097), (-91.114, 41.241), (-91.046, 41.414), (-90.461, 41.524), (-90.181, 41.809), (-90.163, 42.117), (-90.656, 42.492), (-87.8, 42.492), (-87.829, 42.27), (-87.524, 41.724), (-87.532, 39.348), (-87.646, 39.145), (-87.512, 38.954), (-87.496, 38.743), (-87.838, 38.294), (-87.983, 38.222), (-87.922, 38.148), (-88.03, 38.025), (-88.028, 37.799), (-88.16, 37.658), (-88.064, 37.485), (-88.47, 37.396), (-88.459, 37.074), (-88.983, 37.229), (-89.176, 37.062), (-89.133, 36.982), (-89.255, 37.072), (-89.292, 36.992), (-89.518, 37.285), (-89.421, 37.388), (-89.517, 37.693), (-89.843, 37.905), (-89.951, 37.882), (-89.925, 37.96), (-90.354, 38.214)], [(-87.091, 37.788), (-87.59, 37.976), (-87.625, 37.829), (-87.898, 37.928), (-87.953, 37.772), (-88.058, 37.865), (-87.922, 38.148), (-87.952, 38.274), (-87.838, 38.294), (-87.496, 38.743), (-87.512, 38.954), (-87.646, 39.145), (-87.532, 39.348), (-87.524, 41.708), (-87.278, 41.62), (-86.825, 41.76), (-84.806, 41.76), (-84.82, 39.105), (-84.897, 39.057), (-84.813, 38.786), (-85.173, 38.688), (-85.434, 38.729), (-85.423, 38.532), (-85.608, 38.439), (-85.684, 38.295), (-85.829, 38.277), (-85.925, 38.023), (-86.038, 37.959), (-86.261, 38.053), (-86.272, 38.138), (-86.36, 38.199), (-86.323, 38.139), (-86.463, 38.119), (-86.507, 37.931), (-86.626, 37.847), (-86.82, 37.999), (-87.033, 37.907), (-87.091, 37.788)], [(-91.729, 40.614), (-95.766, 40.585), (-95.885, 40.721), (-95.809, 40.891), (-95.841, 41.175), (-95.927, 41.202), (-95.875, 41.307), (-95.957, 41.345), (-95.92, 41.452), (-96.094, 41.539), (-96.13, 41.972), (-96.271, 42.045), (-96.418, 42.351), (-96.386, 42.474), (-96.64, 42.737), (-96.437, 43.121), (-96.585, 43.269), (-96.522, 43.386), (-96.599, 43.5), (-91.218, 43.501), (-91.207, 43.353), (-91.058, 43.255), (-91.179, 43.067), (-91.065, 42.751), (-90.706, 42.634), (-90.391, 42.225), (-90.162, 42.114), (-90.181, 41.809), (-90.311, 41.742), (-90.343, 41.588), (-91.046, 41.414), (-91.114, 41.241), (-90.947, 41.097), (-90.952, 40.954), (-91.124, 40.669), (-91.405, 40.555), (-91.388, 40.385), (-91.729, 40.614)], [(-102.042, 36.993), (-102.052, 40.003), (-95.308, 40.0), (-95.128, 39.874), (-94.93, 39.889), (-94.863, 39.743), (-94.965, 39.739), (-95.109, 39.542), (-94.885, 39.39), (-94.824, 39.21), (-94.592, 39.155), (-94.618, 36.998), (-102.042, 36.993)], [(-89.485, 36.498), (-89.542, 36.581), (-89.465, 36.536), (-89.485, 36.498)], [(-88.053, 36.497), (-89.417, 36.499), (-89.366, 36.625), (-89.237, 36.567), (-89.159, 36.666), (-89.099, 36.958), (-89.168, 37.074), (-88.967, 37.23), (-88.459, 37.074), (-88.477, 37.387), (-88.064, 37.485), (-88.159, 37.662), (-87.907, 37.808), (-87.905, 37.925), (-87.676, 37.902), (-87.636, 37.827), (-87.586, 37.975), (-87.111, 37.783), (-86.82, 37.999), (-86.638, 37.843), (-86.507, 37.931), (-86.463, 38.119), (-86.323, 38.139), (-86.36, 38.199), (-86.261, 38.053), (-86.038, 37.959), (-85.925, 38.023), (-85.829, 38.277), (-85.684, 38.295), (-85.608, 38.439), (-85.423, 38.532), (-85.434, 38.729), (-85.173, 38.688), (-84.813, 38.786), (-84.897, 39.057), (-84.751, 39.147), (-84.62, 39.073), (-84.45, 39.118), (-84.213, 38.806), (-83.873, 38.762), (-83.679, 38.63), (-83.521, 38.703), (-83.294, 38.597), (-82.879, 38.751), (-82.844, 38.591), (-82.604, 38.46), (-82.575, 38.264), (-82.645, 38.165), (-82.464, 37.983), (-82.502, 37.933), (-82.304, 37.676), (-81.965, 37.543), (-82.722, 37.12), (-82.879, 36.89), (-83.073, 36.855), (-83.136, 36.743), (-83.691, 36.583), (-88.071, 36.678), (-88.053, 36.497)], [(-91.836, 29.823), (-92.203, 29.741), (-92.0, 29.613), (-92.28, 29.533), (-93.177, 29.77), (-93.838, 29.691), (-93.927, 29.79), (-93.699, 30.059), (-93.74, 30.54), (-93.516, 31.03), (-93.533, 31.184), (-93.6, 31.176), (-93.727, 31.512), (-93.835, 31.586), (-93.823, 31.774), (-94.042, 31.992), (-94.043, 33.019), (-91.166, 33.004), (-91.17, 32.899), (-91.097, 32.986), (-91.064, 32.901), (-91.165, 32.751), (-91.055, 32.719), (-91.151, 32.616), (-91.014, 32.64), (-91.08, 32.556), (-90.988, 32.494), (-91.094, 32.549), (-91.116, 32.483), (-90.97, 32.439), (-90.994, 32.354), (-90.876, 32.372), (-90.989, 32.216), (-91.164, 32.197), (-91.163, 32.133), (-91.004, 32.146), (-91.16, 32.07), (-91.076, 32.017), (-91.256, 31.813), (-91.346, 31.843), (-91.366, 31.762), (-91.263, 31.754), (-91.372, 31.743), (-91.401, 31.62), (-91.515, 31.63), (-91.405, 31.576), (-91.523, 31.522), (-91.479, 31.365), (-91.576, 31.41), (-91.516, 31.278), (-91.654, 31.256), (-91.56, 31.054), (-91.637, 30.999), (-89.73, 31.004), (-89.852, 30.661), (-89.525, 30.181), (-89.716, 30.026), (-89.819, 30.043), (-89.844, 29.956), (-89.613, 29.872), (-89.482, 30.079), (-89.372, 30.055), (-89.433, 29.991), (-89.368, 29.911), (-89.218, 29.973), (-89.322, 29.887), (-89.236, 29.877), (-89.384, 29.839), (-89.271, 29.756), (-89.386, 29.789), (-89.424, 29.698), (-89.651, 29.749), (-89.485, 29.624), (-89.65, 29.673), (-89.701, 29.516), (-89.509, 29.386), (-89.189, 29.345), (-89.001, 29.18), (-89.143, 28.977), (-89.255, 29.083), (-89.411, 28.925), (-89.32, 29.127), (-89.85, 29.312), (-89.85, 29.478), (-90.013, 29.463), (-90.01, 29.295), (-90.096, 29.241), (-89.951, 29.261), (-90.174, 29.105), (-90.349, 29.058), (-90.234, 29.11), (-90.271, 29.205), (-90.333, 29.277), (-90.472, 29.193), (-90.511, 29.291), (-90.804, 29.064), (-90.637, 29.067), (-90.839, 29.039), (-90.961, 29.181), (-91.303, 29.266), (-91.249, 29.37), (-91.133, 29.252), (-91.13, 29.332), (-91.281, 29.482), (-91.531, 29.532), (-91.554, 29.633), (-91.649, 29.634), (-91.622, 29.735), (-91.859, 29.703), (-91.836, 29.823)], [(-91.822, 29.474), (-92.035, 29.579), (-91.899, 29.637), (-91.709, 29.561), (-91.822, 29.474)], [(-90.939, 29.056), (-90.933, 29.051), (-90.956, 29.065), (-90.939, 29.056)], [(-90.47, 29.067), (-90.473, 29.059), (-90.55, 29.092), (-90.47, 29.067)], [(-89.904, 29.293), (-89.944, 29.272), (-89.95, 29.275), (-89.904, 29.293)], [(-88.92, 29.694), (-88.831, 29.879), (-88.881, 30.053), (-88.818, 29.889), (-88.92, 29.694)], [(-89.173, 30.043), (-89.342, 30.059), (-89.19, 30.162), (-89.173, 30.043)], [(-89.429, 30.129), (-89.442, 30.144), (-89.418, 30.144), (-89.429, 30.129)], [(-70.617, 42.992), (-70.601, 42.981), (-70.608, 42.978), (-70.617, 42.992)], [(-70.937, 43.337), (-71.084, 45.305), (-70.951, 45.335), (-70.857, 45.229), (-70.798, 45.427), (-70.635, 45.384), (-70.723, 45.513), (-70.259, 45.891), (-70.293, 46.192), (-70.056, 46.416), (-69.997, 46.695), (-69.224, 47.46), (-69.043, 47.427), (-69.051, 47.257), (-68.902, 47.179), (-68.284, 47.36), (-67.791, 47.068), (-67.75, 45.918), (-67.818, 45.694), (-67.43, 45.584), (-67.489, 45.281), (-67.346, 45.126), (-67.158, 45.161), (-66.951, 44.815), (-67.293, 44.599), (-67.309, 44.707), (-67.405, 44.594), (-67.551, 44.622), (-67.568, 44.531), (-67.84, 44.559), (-67.855, 44.419), (-68.049, 44.331), (-68.118, 44.475), (-68.262, 44.484), (-68.299, 44.438), (-68.174, 44.328), (-68.289, 44.284), (-68.318, 44.225), (-68.431, 44.299), (-68.379, 44.43), (-68.565, 44.399), (-68.525, 44.228), (-68.733, 44.328), (-68.827, 44.312), (-68.784, 44.474), (-68.927, 44.448), (-69.101, 44.105), (-69.032, 44.079), (-69.214, 43.936), (-69.274, 43.914), (-69.28, 43.957), (-69.416, 43.977), (-69.442, 43.964), (-69.503, 43.838), (-69.706, 43.823), (-69.839, 43.705), (-69.884, 43.778), (-70.041, 43.738), (-70.01, 43.859), (-70.19, 43.772), (-70.254, 43.677), (-70.197, 43.565), (-70.361, 43.529), (-70.338, 43.442), (-70.554, 43.322), (-70.673, 43.07), (-70.827, 43.127), (-70.81, 43.225), (-70.937, 43.337)], [(-70.228, 43.538), (-70.245, 43.54), (-70.225, 43.547), (-70.228, 43.538)], [(-70.171, 43.663), (-70.2, 43.663), (-70.185, 43.675), (-70.171, 43.663)], [(-70.188, 43.679), (-70.202, 43.685), (-70.191, 43.689), (-70.188, 43.679)], [(-70.088, 43.681), (-70.101, 43.675), (-70.087, 43.691), (-70.088, 43.681)], [(-70.17, 43.675), (-70.146, 43.702), (-70.136, 43.701), (-70.17, 43.675)], [(-70.094, 43.692), (-70.101, 43.706), (-70.092, 43.709), (-70.094, 43.692)], [(-70.072, 43.719), (-70.089, 43.715), (-70.084, 43.719), (-70.072, 43.719)], [(-70.139, 43.728), (-70.095, 43.753), (-70.129, 43.708), (-70.139, 43.728)], [(-70.057, 43.772), (-70.046, 43.757), (-70.061, 43.742), (-70.057, 43.772)], [(-70.12, 43.761), (-70.136, 43.753), (-70.116, 43.765), (-70.12, 43.761)], [(-70.136, 43.766), (-70.159, 43.751), (-70.128, 43.774), (-70.136, 43.766)], [(-70.106, 43.784), (-70.102, 43.777), (-70.113, 43.781), (-70.106, 43.784)], [(-70.046, 43.796), (-70.04, 43.784), (-70.047, 43.782), (-70.046, 43.796)], [(-69.321, 43.766), (-69.301, 43.769), (-69.323, 43.756), (-69.321, 43.766)], [(-68.876, 43.837), (-68.908, 43.85), (-68.889, 43.876), (-68.876, 43.837)], [(-69.319, 43.88), (-69.311, 43.859), (-69.32, 43.855), (-69.319, 43.88)], [(-69.12, 43.873), (-69.135, 43.86), (-69.118, 43.898), (-69.12, 43.873)], [(-69.422, 43.918), (-69.434, 43.949), (-69.43, 43.948), (-69.422, 43.918)], [(-69.325, 43.951), (-69.372, 43.931), (-69.334, 43.965), (-69.325, 43.951)], [(-69.072, 44.013), (-69.078, 43.974), (-69.097, 43.981), (-69.072, 44.013)], [(-68.794, 44.098), (-68.874, 44.025), (-68.945, 44.113), (-68.825, 44.186), (-68.794, 44.098)], [(-68.78, 44.203), (-68.839, 44.237), (-68.77, 44.223), (-68.78, 44.203)], [(-68.739, 44.311), (-68.707, 44.272), (-68.746, 44.303), (-68.739, 44.311)], [(-68.952, 44.219), (-68.904, 44.379), (-68.868, 44.381), (-68.917, 44.243), (-68.952, 44.219)], [(-68.611, 44.013), (-68.662, 44.076), (-68.61, 44.095), (-68.611, 44.013)], [(-68.517, 44.103), (-68.507, 44.127), (-68.492, 44.11), (-68.517, 44.103)], [(-68.366, 44.124), (-68.338, 44.101), (-68.377, 44.112), (-68.366, 44.124)], [(-68.385, 44.155), (-68.501, 44.16), (-68.424, 44.191), (-68.385, 44.155)], [(-68.316, 44.2), (-68.379, 44.184), (-68.333, 44.207), (-68.316, 44.2)], [(-68.675, 44.137), (-68.723, 44.22), (-68.675, 44.28), (-68.563, 44.193), (-68.675, 44.137)], [(-68.485, 44.203), (-68.47, 44.228), (-68.454, 44.2), (-68.485, 44.203)], [(-68.275, 44.259), (-68.249, 44.235), (-68.277, 44.241), (-68.275, 44.259)], [(-68.486, 44.269), (-68.49, 44.282), (-68.454, 44.258), (-68.486, 44.269)], [(-68.416, 44.358), (-68.456, 44.344), (-68.421, 44.375), (-68.416, 44.358)], [(-68.524, 44.322), (-68.501, 44.382), (-68.479, 44.32), (-68.524, 44.322)], [(-68.141, 44.377), (-68.143, 44.426), (-68.134, 44.451), (-68.12, 44.411), (-68.141, 44.377)], [(-67.62, 44.52), (-67.563, 44.472), (-67.588, 44.45), (-67.62, 44.52)], [(-67.516, 44.507), (-67.551, 44.481), (-67.561, 44.514), (-67.516, 44.507)], [(-67.792, 44.494), (-67.83, 44.516), (-67.83, 44.54), (-67.792, 44.494)], [(-67.493, 44.589), (-67.518, 44.554), (-67.542, 44.589), (-67.493, 44.589)], [(-76.322, 38.037), (-76.921, 38.292), (-77.016, 38.446), (-77.25, 38.383), (-77.238, 38.552), (-76.909, 38.893), (-77.041, 38.995), (-77.12, 38.934), (-77.461, 39.075), (-77.527, 39.146), (-77.46, 39.228), (-77.76, 39.337), (-77.766, 39.496), (-77.889, 39.556), (-77.838, 39.606), (-78.177, 39.696), (-78.566, 39.519), (-78.766, 39.648), (-78.957, 39.44), (-79.097, 39.473), (-79.476, 39.204), (-79.477, 39.721), (-75.788, 39.722), (-75.694, 38.46), (-75.049, 38.451), (-75.194, 38.096), (-75.885, 37.912), (-75.828, 38.133), (-75.96, 38.137), (-75.846, 38.21), (-75.919, 38.264), (-75.866, 38.351), (-75.911, 38.339), (-75.941, 38.247), (-75.972, 38.233), (-76.002, 38.374), (-76.032, 38.217), (-76.258, 38.318), (-76.336, 38.492), (-76.247, 38.524), (-76.285, 38.626), (-76.147, 38.637), (-76.239, 38.735), (-76.34, 38.671), (-76.301, 38.826), (-76.191, 38.83), (-76.232, 38.943), (-76.375, 38.839), (-76.362, 38.939), (-76.302, 39.04), (-76.277, 38.982), (-76.164, 39.0), (-76.145, 39.093), (-76.232, 39.019), (-76.275, 39.165), (-76.17, 39.332), (-76.002, 39.368), (-75.993, 39.563), (-76.282, 39.302), (-76.341, 39.354), (-76.425, 39.206), (-76.536, 39.211), (-76.394, 39.011), (-76.558, 38.745), (-76.322, 38.037)], [(-76.363, 38.748), (-76.391, 38.766), (-76.374, 38.783), (-76.363, 38.748)], [(-75.994, 37.953), (-76.042, 38.032), (-75.97, 38.016), (-75.994, 37.953)], [(-76.049, 38.204), (-76.023, 38.071), (-76.089, 38.193), (-76.049, 38.204)], [(-76.373, 39.237), (-76.356, 39.261), (-76.344, 39.257), (-76.373, 39.237)], [(-76.268, 39.285), (-76.258, 39.288), (-76.272, 39.275), (-76.268, 39.285)], [(-71.328, 41.781), (-71.381, 42.019), (-72.817, 41.998), (-73.508, 42.086), (-73.265, 42.746), (-71.294, 42.697), (-70.903, 42.887), (-70.817, 42.872), (-70.779, 42.694), (-70.591, 42.64), (-70.871, 42.546), (-70.836, 42.49), (-70.983, 42.424), (-70.996, 42.271), (-70.925, 42.263), (-70.883, 42.309), (-70.722, 42.208), (-70.598, 42.005), (-70.71, 42.0), (-70.412, 41.744), (-70.008, 41.801), (-70.096, 42.033), (-70.245, 42.064), (-70.083, 42.055), (-69.928, 41.692), (-69.998, 41.544), (-70.007, 41.672), (-70.352, 41.635), (-70.486, 41.554), (-70.948, 41.409), (-70.659, 41.543), (-70.627, 41.713), (-70.726, 41.733), (-70.953, 41.515), (-71.121, 41.497), (-71.133, 41.66), (-71.328, 41.781)], [(-70.928, 42.297), (-70.951, 42.29), (-70.928, 42.303), (-70.928, 42.297)], [(-70.957, 42.332), (-70.955, 42.31), (-70.977, 42.312), (-70.957, 42.332)], [(-70.812, 41.264), (-70.826, 41.252), (-70.832, 41.259), (-70.812, 41.264)], [(-70.041, 41.389), (-69.96, 41.279), (-69.975, 41.247), (-70.119, 41.242), (-70.273, 41.302), (-70.082, 41.299), (-70.041, 41.389)], [(-70.29, 41.332), (-70.308, 41.339), (-70.289, 41.337), (-70.29, 41.332)], [(-70.604, 41.482), (-70.451, 41.348), (-70.839, 41.347), (-70.604, 41.482)], [(-70.821, 41.588), (-70.838, 41.596), (-70.832, 41.607), (-70.821, 41.588)], [(-70.942, 42.327), (-70.924, 42.326), (-70.925, 42.317), (-70.942, 42.327)], [(-70.891, 42.327), (-70.894, 42.34), (-70.874, 42.343), (-70.891, 42.327)], [(-83.434, 41.737), (-86.825, 41.76), (-86.619, 41.894), (-86.356, 42.254), (-86.226, 42.595), (-86.233, 43.016), (-86.541, 43.633), (-86.431, 43.816), (-86.515, 44.058), (-86.269, 44.345), (-86.255, 44.692), (-86.089, 44.741), (-86.067, 44.906), (-85.807, 44.95), (-85.551, 45.211), (-85.651, 44.832), (-85.594, 44.769), (-85.475, 44.991), (-85.577, 44.76), (-85.505, 44.768), (-85.396, 44.931), (-85.372, 45.271), (-84.916, 45.393), (-85.109, 45.522), (-84.941, 45.722), (-85.077, 45.766), (-84.726, 45.787), (-84.215, 45.635), (-84.096, 45.497), (-83.489, 45.356), (-83.266, 45.027), (-83.454, 45.032), (-83.273, 44.714), (-83.333, 44.34), (-83.538, 44.248), (-83.584, 44.057), (-83.878, 43.959), (-83.954, 43.751), (-83.897, 43.664), (-83.666, 43.591), (-83.47, 43.723), (-83.448, 43.862), (-83.332, 43.881), (-83.401, 43.916), (-82.967, 44.066), (-82.746, 43.996), (-82.416, 43.006), (-82.519, 42.614), (-82.686, 42.519), (-82.631, 42.673), (-82.814, 42.641), (-82.77, 42.593), (-82.894, 42.389), (-83.097, 42.29), (-83.171, 42.015), (-83.44, 41.813), (-83.434, 41.737)], [(-86.138, 45.043), (-86.094, 45.008), (-86.155, 45.002), (-86.138, 45.043)], [(-86.059, 45.101), (-85.977, 45.138), (-85.96, 45.058), (-86.059, 45.101)], [(-86.782, 45.487), (-86.756, 45.502), (-86.758, 45.476), (-86.782, 45.487)], [(-86.716, 45.509), (-86.715, 45.498), (-86.728, 45.523), (-86.716, 45.509)], [(-86.667, 45.52), (-86.66, 45.533), (-86.657, 45.526), (-86.667, 45.52)], [(-87.582, 45.097), (-87.742, 45.197), (-87.657, 45.369), (-87.888, 45.355), (-87.782, 45.683), (-88.129, 45.809), (-88.103, 45.922), (-90.12, 46.337), (-90.217, 46.502), (-90.418, 46.566), (-89.791, 46.818), (-89.415, 46.844), (-88.973, 47.002), (-88.218, 47.449), (-87.801, 47.473), (-87.712, 47.401), (-87.957, 47.387), (-88.35, 47.076), (-88.462, 46.787), (-88.144, 46.967), (-88.175, 46.905), (-87.681, 46.842), (-87.351, 46.501), (-87.009, 46.533), (-86.85, 46.434), (-86.698, 46.439), (-86.678, 46.561), (-86.586, 46.463), (-86.162, 46.669), (-84.954, 46.771), (-85.028, 46.697), (-85.015, 46.48), (-84.631, 46.485), (-84.551, 46.419), (-84.129, 46.53), (-84.098, 46.257), (-84.251, 46.176), (-84.027, 46.132), (-84.072, 46.092), (-83.896, 45.989), (-84.376, 45.932), (-84.657, 46.053), (-84.747, 45.836), (-85.014, 46.011), (-85.5, 46.097), (-85.697, 45.96), (-86.278, 45.942), (-86.352, 45.798), (-86.581, 45.712), (-86.614, 45.6), (-86.718, 45.677), (-86.541, 45.89), (-86.782, 45.86), (-86.839, 45.722), (-86.964, 45.673), (-87.031, 45.837), (-87.582, 45.097)], [(-86.649, 45.543), (-86.644, 45.585), (-86.622, 45.556), (-86.649, 45.543)], [(-86.666, 45.606), (-86.702, 45.603), (-86.712, 45.611), (-86.666, 45.606)], [(-87.6, 47.408), (-87.651, 47.417), (-87.586, 47.419), (-87.6, 47.408)], [(-89.234, 47.893), (-88.614, 48.155), (-88.418, 48.18), (-88.963, 47.924), (-88.912, 47.891), (-89.158, 47.824), (-89.234, 47.893)], [(-85.57, 44.863), (-85.581, 44.87), (-85.569, 44.873), (-85.57, 44.863)], [(-85.835, 45.428), (-85.834, 45.378), (-85.883, 45.443), (-85.835, 45.428)], [(-85.783, 45.492), (-85.771, 45.461), (-85.793, 45.482), (-85.783, 45.492)], [(-85.566, 45.76), (-85.491, 45.61), (-85.623, 45.586), (-85.566, 45.76)], [(-85.835, 45.711), (-85.844, 45.69), (-85.844, 45.71), (-85.835, 45.711)], [(-85.652, 45.743), (-85.697, 45.697), (-85.702, 45.736), (-85.652, 45.743)], [(-85.692, 45.777), (-85.683, 45.769), (-85.696, 45.774), (-85.692, 45.777)], [(-85.377, 45.813), (-85.359, 45.777), (-85.396, 45.775), (-85.377, 45.813)], [(-85.524, 45.83), (-85.463, 45.766), (-85.532, 45.798), (-85.524, 45.83)], [(-85.612, 45.806), (-85.618, 45.814), (-85.602, 45.811), (-85.612, 45.806)], [(-85.594, 45.84), (-85.581, 45.841), (-85.591, 45.833), (-85.594, 45.84)], [(-84.354, 45.771), (-84.5, 45.736), (-84.589, 45.816), (-84.354, 45.771)], [(-84.595, 45.821), (-84.613, 45.836), (-84.589, 45.828), (-84.595, 45.821)], [(-84.881, 45.861), (-84.862, 45.86), (-84.862, 45.851), (-84.881, 45.861)], [(-84.651, 45.86), (-84.602, 45.852), (-84.607, 45.848), (-84.651, 45.86)], [(-84.568, 45.951), (-84.575, 45.97), (-84.559, 45.958), (-84.568, 45.951)], [(-84.639, 45.956), (-84.614, 45.974), (-84.609, 45.964), (-84.639, 45.956)], [(-83.831, 43.67), (-83.816, 43.667), (-83.829, 43.663), (-83.831, 43.67)], [(-83.433, 43.885), (-83.427, 43.877), (-83.437, 43.883), (-83.433, 43.885)], [(-83.437, 44.022), (-83.438, 44.037), (-83.426, 44.029), (-83.437, 44.022)], [(-83.23, 45.04), (-83.214, 45.057), (-83.191, 45.033), (-83.23, 45.04)], [(-83.334, 45.199), (-83.322, 45.186), (-83.338, 45.189), (-83.334, 45.199)], [(-83.765, 46.019), (-83.635, 46.104), (-83.473, 45.984), (-83.562, 45.913), (-83.885, 45.977), (-83.765, 46.019)], [(-83.732, 46.048), (-83.774, 46.051), (-83.75, 46.066), (-83.732, 46.048)], [(-83.839, 46.064), (-83.871, 46.076), (-83.853, 46.085), (-83.839, 46.064)], [(-83.988, 46.104), (-84.013, 46.087), (-84.006, 46.098), (-83.988, 46.104)], [(-83.829, 46.097), (-83.787, 46.108), (-83.758, 46.09), (-83.829, 46.097)], [(-91.218, 43.501), (-96.453, 43.5), (-96.453, 45.298), (-96.858, 45.606), (-96.583, 45.82), (-96.555, 46.084), (-96.799, 46.658), (-96.853, 47.598), (-97.142, 48.145), (-97.097, 48.685), (-97.229, 49.001), (-95.154, 48.999), (-95.153, 49.384), (-94.957, 49.37), (-94.816, 49.321), (-94.645, 48.744), (-93.841, 48.629), (-93.794, 48.516), (-92.955, 48.631), (-92.635, 48.543), (-92.713, 48.463), (-92.456, 48.414), (-92.369, 48.22), (-92.27, 48.248), (-92.262, 48.355), (-92.055, 48.359), (-91.958, 48.233), (-91.559, 48.108), (-91.567, 48.044), (-90.885, 48.246), (-90.752, 48.091), (-90.144, 48.113), (-89.897, 47.988), (-89.489, 48.015), (-90.736, 47.624), (-92.094, 46.788), (-92.015, 46.706), (-92.117, 46.749), (-92.291, 46.668), (-92.294, 46.074), (-92.708, 45.895), (-92.869, 45.718), (-92.884, 45.575), (-92.647, 45.442), (-92.762, 45.287), (-92.807, 44.75), (-92.548, 44.568), (-92.336, 44.554), (-91.97, 44.366), (-91.875, 44.201), (-91.433, 43.997), (-91.244, 43.775), (-91.218, 43.501)], [(-89.73, 31.004), (-91.637, 30.999), (-91.56, 31.054), (-91.654, 31.256), (-91.516, 31.278), (-91.576, 31.41), (-91.479, 31.365), (-91.523, 31.522), (-91.405, 31.576), (-91.515, 31.63), (-91.401, 31.62), (-91.372, 31.743), (-91.263, 31.754), (-91.366, 31.762), (-91.346, 31.843), (-91.256, 31.813), (-91.076, 32.017), (-91.16, 32.07), (-91.004, 32.146), (-91.163, 32.133), (-91.164, 32.197), (-90.989, 32.216), (-90.876, 32.372), (-90.994, 32.354), (-90.97, 32.439), (-91.116, 32.483), (-91.094, 32.549), (-90.988, 32.494), (-91.08, 32.556), (-91.014, 32.64), (-91.154, 32.626), (-91.055, 32.719), (-91.165, 32.751), (-91.087, 32.976), (-91.214, 32.927), (-91.12, 33.056), (-91.202, 33.125), (-91.09, 33.14), (-91.045, 33.265), (-91.144, 33.328), (-91.058, 33.445), (-91.154, 33.379), (-91.209, 33.409), (-91.125, 33.473), (-91.236, 33.441), (-91.231, 33.561), (-91.13, 33.606), (-91.225, 33.688), (-91.037, 33.671), (-91.145, 33.767), (-90.989, 33.781), (-91.088, 33.975), (-90.968, 33.963), (-90.871, 34.081), (-90.954, 34.138), (-90.808, 34.161), (-90.936, 34.237), (-90.848, 34.207), (-90.766, 34.362), (-90.669, 34.313), (-90.575, 34.415), (-90.588, 34.671), (-90.463, 34.688), (-90.566, 34.721), (-90.548, 34.785), (-90.455, 34.736), (-90.466, 34.891), (-90.307, 34.846), (-90.244, 34.938), (-90.309, 34.996), (-88.2, 34.996), (-88.098, 34.892), (-88.473, 31.894), (-88.394, 30.349), (-88.841, 30.41), (-89.286, 30.303), (-89.336, 30.374), (-89.448, 30.185), (-89.57, 30.18), (-89.852, 30.663), (-89.73, 31.004)], [(-88.507, 30.214), (-88.443, 30.202), (-88.401, 30.21), (-88.507, 30.214)], [(-88.945, 30.21), (-88.921, 30.221), (-88.874, 30.242), (-88.9, 30.225), (-88.945, 30.21)], [(-89.067, 30.25), (-89.118, 30.223), (-89.157, 30.231), (-89.067, 30.25)], [(-88.587, 30.219), (-88.718, 30.253), (-88.562, 30.227), (-88.587, 30.219)], [(-90.152, 36.498), (-94.618, 36.499), (-94.592, 39.155), (-94.824, 39.21), (-94.885, 39.39), (-95.109, 39.542), (-94.965, 39.739), (-94.863, 39.743), (-94.93, 39.889), (-95.128, 39.874), (-95.407, 40.033), (-95.478, 40.243), (-95.657, 40.311), (-95.656, 40.547), (-95.766, 40.585), (-91.729, 40.614), (-91.419, 40.378), (-91.51, 40.128), (-91.37, 39.733), (-90.73, 39.256), (-90.657, 38.92), (-90.556, 38.871), (-90.44, 38.967), (-90.109, 38.844), (-90.368, 38.34), (-90.354, 38.214), (-89.925, 37.96), (-89.951, 37.882), (-89.843, 37.905), (-89.517, 37.693), (-89.421, 37.388), (-89.518, 37.285), (-89.384, 37.046), (-89.279, 36.989), (-89.255, 37.072), (-89.099, 36.961), (-89.217, 36.576), (-89.366, 36.625), (-89.464, 36.457), (-89.479, 36.568), (-89.567, 36.564), (-89.51, 36.374), (-89.62, 36.323), (-89.535, 36.253), (-89.704, 36.243), (-89.592, 36.144), (-89.707, 36.001), (-90.378, 35.996), (-90.064, 36.303), (-90.152, 36.498)], [(-113.452, 45.059), (-113.739, 45.33), (-113.807, 45.602), (-113.972, 45.701), (-114.333, 45.459), (-114.559, 45.566), (-114.495, 45.703), (-114.566, 45.774), (-114.388, 45.882), (-114.527, 46.146), (-114.446, 46.174), (-114.321, 46.647), (-114.767, 46.697), (-115.327, 47.256), (-115.729, 47.429), (-115.653, 47.476), (-115.747, 47.543), (-115.724, 47.697), (-116.049, 47.977), (-116.049, 49.001), (-104.049, 49.0), (-104.04, 44.998), (-111.055, 45.001), (-111.049, 44.474), (-111.385, 44.755), (-111.489, 44.705), (-111.472, 44.541), (-112.286, 44.568), (-112.387, 44.448), (-112.781, 44.485), (-112.845, 44.358), (-113.004, 44.451), (-113.131, 44.773), (-113.455, 44.865), (-113.452, 45.059)], [(-95.308, 40.0), (-102.052, 40.003), (-102.052, 41.002), (-104.053, 41.001), (-104.053, 43.001), (-98.499, 42.999), (-98.035, 42.764), (-97.845, 42.868), (-97.232, 42.851), (-96.691, 42.656), (-96.611, 42.506), (-96.386, 42.474), (-96.348, 42.167), (-96.13, 41.972), (-96.065, 41.796), (-96.094, 41.539), (-96.001, 41.541), (-95.875, 41.307), (-95.927, 41.202), (-95.841, 41.175), (-95.809, 40.891), (-95.885, 40.721), (-95.763, 40.528), (-95.656, 40.547), (-95.657, 40.311), (-95.478, 40.243), (-95.414, 40.038), (-95.308, 40.0)], [(-114.633, 35.002), (-120.001, 39.0), (-119.999, 41.995), (-114.042, 41.994), (-114.047, 36.194), (-114.154, 36.024), (-114.405, 36.147), (-114.756, 36.087), (-114.569, 35.183), (-114.633, 35.002)], [(-72.459, 42.727), (-72.556, 42.867), (-72.444, 43.006), (-72.396, 43.524), (-72.032, 44.076), (-72.065, 44.277), (-71.578, 44.503), (-71.536, 44.588), (-71.632, 44.752), (-71.496, 44.905), (-71.539, 44.988), (-71.465, 45.014), (-71.443, 45.238), (-71.084, 45.305), (-70.988, 43.39), (-70.704, 43.06), (-70.817, 42.872), (-71.031, 42.859), (-71.294, 42.697), (-72.459, 42.727)], [(-70.626, 42.967), (-70.615, 42.978), (-70.611, 42.975), (-70.626, 42.967)], [(-74.963, 38.931), (-74.887, 39.159), (-75.139, 39.18), (-75.536, 39.461), (-75.559, 39.63), (-75.354, 39.84), (-74.723, 40.15), (-75.059, 40.418), (-75.204, 40.691), (-75.051, 40.866), (-75.131, 40.991), (-74.695, 41.357), (-73.894, 40.997), (-74.025, 40.709), (-74.189, 40.644), (-74.273, 40.488), (-73.978, 40.44), (-74.097, 39.763), (-74.793, 38.992), (-74.963, 38.931)], [(-103.064, 32.001), (-106.636, 31.986), (-106.636, 31.866), (-106.529, 31.784), (-108.208, 31.784), (-108.209, 31.333), (-109.05, 31.333), (-109.045, 36.999), (-103.002, 37.0), (-103.064, 32.001)], [(-75.36, 41.999), (-79.761, 41.999), (-79.762, 42.27), (-79.149, 42.554), (-78.853, 42.784), (-79.074, 43.078), (-79.07, 43.262), (-78.489, 43.375), (-77.76, 43.341), (-77.534, 43.235), (-76.795, 43.31), (-76.218, 43.545), (-76.213, 43.754), (-76.296, 43.854), (-76.064, 43.985), (-76.2, 43.968), (-76.121, 44.031), (-76.208, 44.072), (-76.281, 43.96), (-76.301, 44.057), (-76.367, 44.1), (-76.313, 44.199), (-75.913, 44.368), (-75.283, 44.849), (-74.827, 45.016), (-73.343, 45.011), (-73.39, 44.618), (-73.294, 44.441), (-73.438, 44.045), (-73.351, 43.772), (-73.431, 43.588), (-73.306, 43.628), (-73.242, 43.535), (-73.265, 42.746), (-73.508, 42.086), (-73.551, 41.295), (-73.483, 41.213), (-73.728, 41.101), (-73.656, 40.98), (-73.757, 40.913), (-73.815, 40.831), (-73.776, 40.795), (-73.485, 40.946), (-73.229, 40.905), (-73.118, 40.978), (-72.585, 40.998), (-72.279, 41.159), (-72.317, 41.089), (-72.102, 40.992), (-71.856, 41.071), (-73.055, 40.666), (-73.941, 40.543), (-74.042, 40.625), (-73.894, 40.997), (-74.983, 41.481), (-75.116, 41.845), (-75.261, 41.864), (-75.36, 41.999)], [(-76.301, 43.918), (-76.326, 43.881), (-76.356, 43.879), (-76.301, 43.918)], [(-76.389, 43.908), (-76.406, 43.921), (-76.378, 43.921), (-76.389, 43.908)], [(-76.321, 44.031), (-76.337, 44.034), (-76.318, 44.051), (-76.321, 44.031)], [(-76.38, 44.045), (-76.347, 44.039), (-76.381, 44.035), (-76.38, 44.045)], [(-74.201, 40.631), (-74.059, 40.594), (-74.25, 40.497), (-74.201, 40.631)], [(-74.043, 40.69), (-74.047, 40.691), (-74.039, 40.7), (-74.043, 40.69)], [(-73.773, 40.848), (-73.766, 40.857), (-73.766, 40.845), (-73.773, 40.848)], [(-73.771, 40.888), (-73.767, 40.88), (-73.775, 40.882), (-73.771, 40.888)], [(-72.084, 41.102), (-72.142, 41.094), (-72.127, 41.115), (-72.084, 41.102)], [(-72.189, 41.189), (-72.199, 41.165), (-72.211, 41.173), (-72.189, 41.189)], [(-71.929, 41.288), (-72.002, 41.253), (-72.037, 41.25), (-72.019, 41.274), (-71.929, 41.288)], [(-83.109, 35.001), (-84.322, 34.988), (-84.29, 35.226), (-84.053, 35.27), (-83.88, 35.519), (-83.498, 35.563), (-83.159, 35.765), (-82.984, 35.778), (-82.899, 35.945), (-82.805, 35.927), (-82.637, 36.066), (-82.558, 35.954), (-82.355, 36.116), (-82.033, 36.12), (-81.908, 36.302), (-81.707, 36.335), (-81.678, 36.588), (-75.867, 36.551), (-75.533, 35.787), (-75.724, 36.003), (-75.907, 36.486), (-76.032, 36.482), (-75.924, 36.426), (-75.794, 36.072), (-75.922, 36.244), (-75.905, 36.164), (-76.185, 36.298), (-76.064, 36.144), (-76.274, 36.189), (-76.217, 36.095), (-76.448, 36.193), (-76.304, 36.093), (-76.581, 36.007), (-76.689, 36.061), (-76.693, 36.278), (-76.752, 36.147), (-76.692, 35.945), (-76.062, 35.993), (-76.03, 35.649), (-75.987, 35.888), (-75.85, 35.976), (-75.727, 35.823), (-75.73, 35.626), (-76.15, 35.326), (-76.486, 35.371), (-76.586, 35.509), (-76.477, 35.512), (-76.471, 35.557), (-76.634, 35.51), (-76.572, 35.388), (-77.025, 35.515), (-76.468, 35.277), (-76.569, 35.097), (-76.801, 34.964), (-77.046, 35.138), (-76.977, 35.005), (-76.763, 34.92), (-76.463, 35.076), (-76.396, 34.975), (-76.242, 34.999), (-76.525, 34.682), (-76.605, 34.787), (-76.675, 34.698), (-76.519, 34.638), (-76.323, 34.861), (-76.036, 35.059), (-76.536, 34.589), (-76.676, 34.693), (-76.99, 34.67), (-77.557, 34.417), (-77.829, 34.163), (-77.96, 33.84), (-78.178, 33.914), (-78.541, 33.851), (-79.675, 34.805), (-80.798, 34.82), (-80.782, 34.936), (-80.935, 35.107), (-81.041, 35.045), (-81.044, 35.15), (-82.393, 35.215), (-83.109, 35.001)], [(-75.989, 35.101), (-75.536, 35.273), (-75.522, 35.774), (-75.459, 35.597), (-75.528, 35.216), (-75.989, 35.101)], [(-75.62, 35.809), (-75.727, 35.936), (-75.645, 35.906), (-75.62, 35.809)], [(-96.563, 45.935), (-104.045, 45.945), (-104.049, 49.0), (-97.229, 49.001), (-97.097, 48.685), (-97.142, 48.145), (-96.855, 47.609), (-96.835, 47.008), (-96.76, 46.926), (-96.799, 46.658), (-96.6, 46.33), (-96.563, 45.935)], [(-83.954, 38.786), (-84.213, 38.806), (-84.455, 39.12), (-84.82, 39.105), (-84.806, 41.696), (-83.454, 41.733), (-82.934, 41.514), (-82.834, 41.588), (-82.481, 41.381), (-82.012, 41.516), (-81.739, 41.489), (-81.287, 41.76), (-80.519, 41.978), (-80.519, 40.639), (-80.668, 40.582), (-80.6, 40.318), (-80.88, 39.621), (-81.217, 39.388), (-81.376, 39.342), (-81.456, 39.409), (-81.57, 39.268), (-81.684, 39.271), (-81.814, 39.079), (-81.763, 38.924), (-81.899, 38.875), (-82.036, 39.025), (-82.222, 38.787), (-82.177, 38.604), (-82.291, 38.579), (-82.341, 38.441), (-82.58, 38.41), (-82.844, 38.591), (-82.889, 38.756), (-83.294, 38.597), (-83.521, 38.703), (-83.762, 38.652), (-83.954, 38.786)], [(-82.719, 41.62), (-82.689, 41.586), (-82.736, 41.601), (-82.719, 41.62)], [(-82.797, 41.658), (-82.834, 41.657), (-82.793, 41.665), (-82.797, 41.658)], [(-82.813, 41.692), (-82.805, 41.672), (-82.826, 41.685), (-82.813, 41.692)], [(-82.82, 41.725), (-82.816, 41.707), (-82.836, 41.711), (-82.82, 41.725)], [(-98.107, 34.153), (-98.482, 34.062), (-98.6, 34.161), (-99.19, 34.214), (-99.359, 34.456), (-99.403, 34.373), (-99.666, 34.374), (-100.0, 34.561), (-100.0, 36.5), (-103.002, 36.5), (-103.002, 37.0), (-94.618, 36.998), (-94.618, 36.499), (-94.431, 35.394), (-94.492, 33.625), (-95.226, 33.962), (-95.288, 33.875), (-95.6, 33.934), (-95.772, 33.844), (-96.148, 33.838), (-96.348, 33.686), (-96.629, 33.845), (-96.588, 33.895), (-96.762, 33.824), (-96.981, 33.956), (-97.126, 33.717), (-97.211, 33.916), (-97.426, 33.819), (-97.672, 33.991), (-97.877, 33.85), (-97.984, 33.897), (-97.946, 33.991), (-98.088, 34.005), (-98.107, 34.153)], [(-117.026, 42.0), (-124.3, 42.052), (-124.433, 42.324), (-124.401, 42.627), (-124.566, 42.835), (-124.15, 43.911), (-123.939, 45.662), (-123.994, 45.946), (-123.929, 46.042), (-124.011, 46.236), (-123.855, 46.157), (-123.501, 46.271), (-123.371, 46.146), (-123.116, 46.185), (-122.814, 45.961), (-122.764, 45.657), (-122.295, 45.544), (-121.811, 45.707), (-121.338, 45.705), (-121.168, 45.606), (-120.635, 45.746), (-120.404, 45.699), (-118.941, 46.001), (-116.916, 45.995), (-116.464, 45.616), (-116.848, 45.023), (-116.852, 44.888), (-117.062, 44.727), (-117.243, 44.397), (-117.198, 44.274), (-116.894, 44.16), (-117.027, 43.832), (-117.026, 42.0)], [(-80.519, 39.721), (-80.519, 41.978), (-79.762, 42.27), (-79.761, 41.999), (-75.36, 41.999), (-75.261, 41.864), (-75.072, 41.814), (-75.075, 41.606), (-74.983, 41.481), (-74.69, 41.364), (-75.131, 40.991), (-75.051, 40.866), (-75.204, 40.691), (-75.059, 40.418), (-74.723, 40.15), (-75.415, 39.802), (-75.617, 39.834), (-75.788, 39.722), (-80.519, 39.721)], [(-71.574, 41.228), (-71.547, 41.154), (-71.612, 41.153), (-71.574, 41.228)], [(-71.857, 41.306), (-71.799, 42.008), (-71.381, 42.019), (-71.242, 41.667), (-71.449, 41.687), (-71.48, 41.361), (-71.857, 41.306)], [(-71.343, 41.496), (-71.327, 41.491), (-71.328, 41.483), (-71.343, 41.496)], [(-71.379, 41.505), (-71.354, 41.479), (-71.4, 41.449), (-71.379, 41.505)], [(-71.196, 41.675), (-71.121, 41.497), (-71.197, 41.461), (-71.216, 41.625), (-71.241, 41.475), (-71.356, 41.449), (-71.317, 41.478), (-71.272, 41.624), (-71.196, 41.675)], [(-71.326, 41.624), (-71.306, 41.623), (-71.326, 41.579), (-71.326, 41.624)], [(-71.274, 41.638), (-71.287, 41.643), (-71.278, 41.647), (-71.274, 41.638)], [(-81.491, 33.008), (-81.94, 33.345), (-81.929, 33.466), (-82.557, 33.945), (-82.877, 34.475), (-83.035, 34.483), (-83.339, 34.682), (-83.109, 35.001), (-82.393, 35.215), (-81.044, 35.15), (-81.041, 35.045), (-80.935, 35.107), (-80.782, 34.936), (-80.798, 34.82), (-79.675, 34.805), (-78.541, 33.851), (-78.938, 33.64), (-79.36, 33.007), (-79.558, 33.021), (-79.576, 32.906), (-79.999, 32.612), (-80.472, 32.497), (-80.455, 32.326), (-80.639, 32.256), (-80.734, 32.319), (-80.669, 32.217), (-80.886, 32.035), (-81.117, 32.118), (-81.187, 32.464), (-81.419, 32.629), (-81.491, 33.008)], [(-98.499, 42.999), (-104.053, 43.001), (-104.045, 45.945), (-96.563, 45.935), (-96.583, 45.82), (-96.858, 45.606), (-96.453, 45.298), (-96.453, 43.5), (-96.603, 43.451), (-96.522, 43.386), (-96.569, 43.232), (-96.437, 43.121), (-96.64, 42.737), (-96.443, 42.489), (-97.238, 42.853), (-97.845, 42.868), (-98.035, 42.764), (-98.499, 42.999)], [(-84.322, 34.988), (-90.309, 34.996), (-90.065, 35.138), (-90.169, 35.279), (-90.075, 35.384), (-90.179, 35.385), (-90.099, 35.479), (-90.068, 35.466), (-90.069, 35.408), (-90.055, 35.39), (-90.042, 35.397), (-90.033, 35.553), (-89.909, 35.521), (-89.957, 35.591), (-89.851, 35.657), (-89.956, 35.733), (-89.647, 35.895), (-89.733, 36.001), (-89.592, 36.15), (-89.705, 36.24), (-89.535, 36.253), (-89.62, 36.323), (-89.513, 36.36), (-89.539, 36.498), (-88.053, 36.497), (-88.071, 36.678), (-81.647, 36.612), (-81.707, 36.335), (-81.908, 36.302), (-82.033, 36.12), (-82.355, 36.116), (-82.558, 35.954), (-82.637, 36.066), (-82.805, 35.927), (-82.899, 35.945), (-82.992, 35.774), (-83.159, 35.765), (-83.498, 35.563), (-83.88, 35.519), (-84.053, 35.27), (-84.29, 35.226), (-84.322, 34.988)], [(-102.315, 29.88), (-102.677, 29.738), (-102.884, 29.348), (-102.867, 29.225), (-103.157, 28.973), (-104.038, 29.32), (-104.54, 29.676), (-104.68, 29.925), (-104.713, 30.238), (-105.007, 30.686), (-105.394, 30.853), (-106.646, 31.896), (-106.618, 32.0), (-103.064, 32.001), (-103.042, 36.5), (-100.0, 36.5), (-100.0, 34.561), (-99.666, 34.374), (-99.403, 34.373), (-99.359, 34.456), (-99.19, 34.214), (-98.6, 34.161), (-98.482, 34.062), (-98.364, 34.157), (-98.109, 34.154), (-98.088, 34.005), (-97.946, 33.99), (-97.968, 33.882), (-97.834, 33.858), (-97.672, 33.991), (-97.426, 33.819), (-97.211, 33.916), (-97.126, 33.717), (-96.981, 33.956), (-96.762, 33.824), (-96.588, 33.895), (-96.629, 33.845), (-96.348, 33.686), (-96.148, 33.838), (-95.772, 33.844), (-95.6, 33.934), (-95.288, 33.875), (-95.219, 33.962), (-94.869, 33.746), (-94.449, 33.643), (-94.386, 33.545), (-94.043, 33.552), (-94.042, 31.992), (-93.823, 31.774), (-93.835, 31.586), (-93.727, 31.512), (-93.6, 31.176), (-93.533, 31.184), (-93.516, 31.03), (-93.74, 30.54), (-93.699, 30.059), (-93.928, 29.81), (-93.838, 29.691), (-94.133, 29.646), (-94.779, 29.361), (-94.48, 29.55), (-94.781, 29.531), (-94.693, 29.694), (-94.735, 29.785), (-94.893, 29.661), (-94.966, 29.7), (-95.015, 29.54), (-94.864, 29.369), (-95.165, 29.114), (-94.811, 29.353), (-94.723, 29.331), (-95.382, 28.866), (-96.38, 28.387), (-95.979, 28.651), (-96.229, 28.581), (-96.223, 28.698), (-96.488, 28.57), (-96.649, 28.71), (-96.611, 28.586), (-96.404, 28.442), (-96.673, 28.336), (-96.841, 28.428), (-96.8, 28.224), (-96.963, 28.123), (-96.929, 28.194), (-96.942, 28.248), (-96.971, 28.133), (-97.037, 28.186), (-97.214, 28.087), (-97.138, 28.03), (-97.023, 28.108), (-97.187, 27.824), (-97.225, 27.826), (-97.251, 27.876), (-97.274, 27.882), (-97.48, 27.856), (-97.254, 27.697), (-97.402, 27.336), (-97.544, 27.284), (-97.498, 27.309), (-97.493, 27.378), (-97.609, 27.285), (-97.699, 27.369), (-97.629, 27.243), (-97.424, 27.264), (-97.563, 26.842), (-97.472, 26.759), (-97.295, 26.108), (-97.2, 26.077), (-97.217, 25.994), (-97.152, 26.062), (-97.148, 25.953), (-97.35, 25.925), (-97.373, 25.84), (-97.649, 26.021), (-98.197, 26.056), (-98.451, 26.22), (-98.669, 26.236), (-98.807, 26.369), (-99.085, 26.399), (-99.269, 26.843), (-99.447, 27.023), (-99.442, 27.25), (-99.538, 27.316), (-99.512, 27.568), (-99.842, 27.766), (-99.932, 27.981), (-100.293, 28.278), (-100.334, 28.499), (-100.5, 28.662), (-100.798, 29.247), (-101.255, 29.52), (-101.251, 29.604), (-101.467, 29.78), (-102.074, 29.787), (-102.315, 29.88)], [(-97.154, 26.067), (-97.387, 26.821), (-97.387, 27.205), (-97.317, 27.464), (-97.134, 27.825), (-97.057, 27.842), (-96.879, 28.131), (-96.399, 28.388), (-96.967, 27.951), (-97.304, 27.408), (-97.371, 26.91), (-97.195, 26.307), (-97.154, 26.067)], [(-97.452, 26.99), (-97.466, 26.998), (-97.454, 27.001), (-97.452, 26.99)], [(-97.46, 27.038), (-97.466, 27.011), (-97.469, 27.04), (-97.46, 27.038)], [(-97.463, 27.043), (-97.475, 27.045), (-97.472, 27.07), (-97.463, 27.043)], [(-97.45, 27.061), (-97.454, 27.085), (-97.452, 27.085), (-97.45, 27.061)], [(-97.228, 27.674), (-97.216, 27.683), (-97.232, 27.641), (-97.228, 27.674)], [(-97.143, 27.816), (-97.228, 27.809), (-97.142, 27.822), (-97.143, 27.816)], [(-97.252, 27.871), (-97.257, 27.864), (-97.269, 27.874), (-97.252, 27.871)], [(-97.13, 27.898), (-97.118, 27.883), (-97.135, 27.895), (-97.13, 27.898)], [(-97.1, 27.84), (-97.061, 27.891), (-97.067, 27.915), (-97.054, 27.903), (-97.056, 27.862), (-97.1, 27.84)], [(-109.045, 36.999), (-114.051, 37.0), (-114.042, 41.994), (-111.047, 42.002), (-111.047, 40.998), (-109.05, 41.001), (-109.045, 36.999)], [(-72.546, 42.887), (-72.459, 42.727), (-73.276, 42.746), (-73.242, 43.535), (-73.306, 43.628), (-73.431, 43.588), (-73.351, 43.772), (-73.438, 44.045), (-73.294, 44.441), (-73.39, 44.618), (-73.343, 45.011), (-71.465, 45.014), (-71.632, 44.752), (-71.536, 44.588), (-71.578, 44.503), (-72.065, 44.277), (-72.032, 44.076), (-72.379, 43.574), (-72.444, 43.006), (-72.546, 42.887)], [(-75.867, 36.551), (-83.675, 36.601), (-83.136, 36.743), (-83.073, 36.855), (-82.879, 36.89), (-82.722, 37.12), (-81.968, 37.538), (-81.926, 37.357), (-81.678, 37.201), (-81.362, 37.338), (-81.225, 37.235), (-80.901, 37.315), (-80.86, 37.43), (-80.77, 37.372), (-80.309, 37.503), (-80.221, 37.628), (-80.257, 37.756), (-79.789, 38.269), (-79.649, 38.592), (-79.283, 38.418), (-78.998, 38.847), (-78.869, 38.763), (-78.404, 39.167), (-78.347, 39.466), (-77.828, 39.132), (-77.73, 39.316), (-77.567, 39.306), (-77.458, 39.225), (-77.52, 39.121), (-77.041, 38.871), (-77.042, 38.719), (-77.247, 38.635), (-77.317, 38.384), (-77.24, 38.332), (-77.044, 38.401), (-76.962, 38.214), (-76.614, 38.149), (-76.237, 37.889), (-76.34, 37.656), (-76.28, 37.614), (-76.362, 37.61), (-76.785, 37.87), (-76.543, 37.617), (-76.3, 37.562), (-76.36, 37.519), (-76.265, 37.481), (-76.276, 37.31), (-76.415, 37.402), (-76.349, 37.274), (-76.504, 37.234), (-76.292, 37.127), (-76.304, 37.001), (-76.429, 36.97), (-76.65, 37.221), (-76.924, 37.216), (-76.73, 37.145), (-76.686, 37.199), (-76.663, 37.046), (-76.47, 36.883), (-76.298, 36.968), (-75.996, 36.922), (-75.867, 36.551)], [(-75.758, 37.313), (-75.976, 37.086), (-76.019, 37.318), (-75.818, 37.792), (-75.69, 37.862), (-75.758, 37.904), (-75.624, 37.994), (-75.242, 38.027), (-75.515, 37.799), (-75.758, 37.313)], [(-75.972, 37.831), (-76.001, 37.835), (-75.997, 37.85), (-75.972, 37.831)], [(-76.047, 37.954), (-76.018, 37.935), (-76.032, 37.915), (-76.047, 37.954)], [(-123.475, 46.268), (-124.082, 46.269), (-124.069, 46.647), (-124.026, 46.463), (-123.944, 46.477), (-123.894, 46.537), (-123.961, 46.636), (-123.846, 46.717), (-124.092, 46.742), (-124.138, 46.906), (-123.86, 46.949), (-124.122, 47.042), (-124.18, 46.926), (-124.183, 47.134), (-124.425, 47.738), (-124.672, 47.964), (-124.733, 48.163), (-124.659, 48.331), (-124.726, 48.386), (-123.981, 48.165), (-123.333, 48.113), (-123.101, 48.186), (-122.872, 47.993), (-122.876, 48.111), (-122.76, 48.143), (-122.749, 48.03), (-122.733, 48.091), (-122.687, 48.102), (-122.718, 47.988), (-122.61, 47.887), (-122.812, 47.68), (-122.791, 47.793), (-122.82, 47.836), (-123.156, 47.356), (-122.574, 47.858), (-122.617, 47.939), (-122.549, 47.919), (-122.47, 47.757), (-122.554, 47.746), (-122.479, 47.584), (-122.543, 47.556), (-122.495, 47.51), (-122.576, 47.326), (-122.548, 47.285), (-122.692, 47.28), (-122.671, 47.367), (-122.759, 47.166), (-122.814, 47.363), (-122.864, 47.27), (-122.86, 47.166), (-122.678, 47.104), (-122.591, 47.178), (-122.528, 47.292), (-122.547, 47.318), (-122.444, 47.267), (-122.325, 47.349), (-122.421, 47.576), (-122.34, 47.599), (-122.43, 47.659), (-122.225, 48.017), (-122.396, 48.229), (-122.479, 48.176), (-122.358, 48.056), (-122.512, 48.134), (-122.531, 48.25), (-122.372, 48.288), (-122.557, 48.444), (-122.712, 48.464), (-122.607, 48.522), (-122.472, 48.471), (-122.56, 48.583), (-122.425, 48.6), (-122.536, 48.776), (-122.673, 48.733), (-122.822, 48.941), (-122.758, 49.002), (-117.032, 48.999), (-117.063, 46.354), (-116.922, 46.168), (-116.982, 46.089), (-116.916, 45.995), (-118.987, 46.0), (-120.404, 45.699), (-120.635, 45.746), (-121.168, 45.606), (-121.338, 45.705), (-121.811, 45.707), (-122.295, 45.544), (-122.764, 45.657), (-122.904, 46.084), (-123.116, 46.185), (-123.371, 46.146), (-123.475, 46.268)], [(-122.833, 47.256), (-122.84, 47.269), (-122.827, 47.272), (-122.833, 47.256)], [(-122.929, 48.134), (-122.909, 48.126), (-122.951, 48.118), (-122.929, 48.134)], [(-122.869, 48.564), (-122.849, 48.448), (-122.829, 48.523), (-122.769, 48.51), (-122.802, 48.425), (-122.942, 48.458), (-122.869, 48.564)], [(-123.105, 48.623), (-122.963, 48.45), (-123.204, 48.595), (-123.105, 48.623)], [(-122.83, 48.575), (-122.77, 48.552), (-122.808, 48.531), (-122.83, 48.575)], [(-122.949, 48.546), (-123.013, 48.588), (-122.903, 48.58), (-122.949, 48.546)], [(-122.804, 48.594), (-122.815, 48.601), (-122.805, 48.598), (-122.804, 48.594)], [(-123.042, 48.619), (-123.052, 48.613), (-123.054, 48.618), (-123.042, 48.619)], [(-123.164, 48.648), (-123.116, 48.64), (-123.105, 48.633), (-123.164, 48.648)], [(-122.836, 48.618), (-122.895, 48.695), (-122.871, 48.595), (-123.03, 48.63), (-122.952, 48.712), (-122.742, 48.662), (-122.836, 48.618)], [(-123.159, 48.665), (-123.237, 48.689), (-123.127, 48.657), (-123.159, 48.665)], [(-123.01, 48.722), (-123.042, 48.676), (-123.07, 48.7), (-123.01, 48.722)], [(-122.764, 48.708), (-122.777, 48.695), (-122.775, 48.705), (-122.764, 48.708)], [(-122.843, 48.751), (-122.831, 48.743), (-122.847, 48.748), (-122.843, 48.751)], [(-122.897, 48.77), (-122.897, 48.746), (-122.925, 48.756), (-122.897, 48.77)], [(-122.948, 48.781), (-122.971, 48.79), (-122.939, 48.786), (-122.948, 48.781)], [(-123.084, 48.976), (-123.035, 49.002), (-123.021, 48.977), (-123.084, 48.976)], [(-122.695, 47.126), (-122.705, 47.187), (-122.674, 47.175), (-122.695, 47.126)], [(-122.63, 47.154), (-122.639, 47.155), (-122.632, 47.167), (-122.63, 47.154)], [(-122.679, 47.19), (-122.685, 47.232), (-122.642, 47.205), (-122.679, 47.19)], [(-122.628, 47.267), (-122.608, 47.217), (-122.669, 47.275), (-122.628, 47.267)], [(-122.475, 47.511), (-122.374, 47.389), (-122.519, 47.333), (-122.475, 47.511)], [(-122.485, 47.529), (-122.506, 47.544), (-122.48, 47.542), (-122.485, 47.529)], [(-122.322, 48.02), (-122.326, 48.01), (-122.335, 48.019), (-122.322, 48.02)], [(-122.53, 48.019), (-122.491, 48.094), (-122.351, 47.953), (-122.547, 47.967), (-122.61, 48.152), (-122.77, 48.224), (-122.665, 48.402), (-122.505, 48.3), (-122.732, 48.229), (-122.606, 48.208), (-122.53, 48.019)], [(-122.543, 48.522), (-122.553, 48.527), (-122.544, 48.526), (-122.543, 48.522)], [(-122.649, 48.529), (-122.579, 48.548), (-122.573, 48.529), (-122.649, 48.529)], [(-122.74, 48.584), (-122.671, 48.569), (-122.722, 48.541), (-122.74, 48.584)], [(-122.603, 48.605), (-122.61, 48.616), (-122.598, 48.611), (-122.603, 48.605)], [(-122.699, 48.621), (-122.674, 48.63), (-122.657, 48.61), (-122.699, 48.621)], [(-122.578, 48.648), (-122.593, 48.651), (-122.587, 48.66), (-122.578, 48.648)], [(-122.716, 48.749), (-122.61, 48.645), (-122.719, 48.717), (-122.716, 48.749)], [(-81.678, 37.201), (-81.997, 37.477), (-81.944, 37.531), (-82.304, 37.676), (-82.502, 37.933), (-82.464, 37.983), (-82.645, 38.165), (-82.596, 38.418), (-82.33, 38.445), (-82.291, 38.579), (-82.177, 38.604), (-82.222, 38.787), (-82.036, 39.025), (-81.899, 38.875), (-81.763, 38.924), (-81.814, 39.079), (-81.684, 39.271), (-81.57, 39.268), (-81.456, 39.409), (-81.376, 39.342), (-81.217, 39.388), (-80.88, 39.621), (-80.6, 40.318), (-80.627, 40.62), (-80.519, 40.639), (-80.519, 39.721), (-79.477, 39.721), (-79.487, 39.206), (-79.097, 39.473), (-78.957, 39.44), (-78.766, 39.648), (-78.689, 39.546), (-78.471, 39.516), (-78.43, 39.623), (-78.171, 39.696), (-77.838, 39.606), (-77.866, 39.518), (-77.766, 39.496), (-77.719, 39.321), (-77.828, 39.132), (-78.347, 39.466), (-78.404, 39.167), (-78.869, 38.763), (-78.998, 38.847), (-79.283, 38.418), (-79.649, 38.592), (-79.789, 38.269), (-80.257, 37.756), (-80.221, 37.628), (-80.309, 37.503), (-80.77, 37.372), (-80.86, 37.43), (-80.901, 37.315), (-81.225, 37.235), (-81.362, 37.338), (-81.678, 37.201)], [(-90.637, 42.519), (-90.709, 42.636), (-91.054, 42.738), (-91.145, 42.906), (-91.178, 43.129), (-91.058, 43.255), (-91.215, 43.366), (-91.244, 43.775), (-91.367, 43.937), (-91.875, 44.201), (-91.964, 44.362), (-92.336, 44.554), (-92.548, 44.568), (-92.808, 44.751), (-92.762, 45.287), (-92.647, 45.442), (-92.884, 45.575), (-92.869, 45.718), (-92.708, 45.895), (-92.294, 46.074), (-92.291, 46.668), (-92.108, 46.749), (-91.79, 46.695), (-90.856, 46.962), (-90.751, 46.888), (-90.942, 46.588), (-90.737, 46.692), (-90.23, 46.51), (-90.12, 46.337), (-88.103, 45.922), (-88.129, 45.809), (-87.782, 45.683), (-87.888, 45.355), (-87.657, 45.369), (-87.737, 45.173), (-87.587, 45.089), (-87.63, 44.977), (-87.839, 44.932), (-88.006, 44.539), (-87.756, 44.649), (-87.61, 44.838), (-87.385, 44.866), (-87.238, 45.167), (-86.978, 45.291), (-87.468, 44.552), (-87.513, 44.193), (-87.647, 44.105), (-87.736, 43.88), (-87.703, 43.688), (-87.912, 43.25), (-87.896, 43.016), (-87.756, 42.78), (-87.8, 42.492), (-90.637, 42.519)], [(-90.79, 46.97), (-90.796, 46.98), (-90.785, 46.979), (-90.79, 46.97)], [(-90.932, 46.963), (-90.937, 47.003), (-90.923, 46.989), (-90.932, 46.963)], [(-90.853, 46.986), (-90.876, 46.985), (-90.878, 46.99), (-90.853, 46.986)], [(-90.738, 47.014), (-90.777, 47.024), (-90.76, 47.033), (-90.738, 47.014)], [(-90.764, 46.755), (-90.616, 46.874), (-90.569, 46.847), (-90.764, 46.755)], [(-90.745, 46.836), (-90.749, 46.862), (-90.723, 46.872), (-90.745, 46.836)], [(-90.494, 46.87), (-90.45, 46.899), (-90.448, 46.896), (-90.494, 46.87)], [(-90.678, 46.898), (-90.675, 46.881), (-90.702, 46.885), (-90.678, 46.898)], [(-90.545, 46.909), (-90.635, 46.943), (-90.508, 46.957), (-90.545, 46.909)], [(-90.715, 46.957), (-90.737, 46.915), (-90.765, 46.947), (-90.715, 46.957)], [(-90.651, 46.957), (-90.655, 46.977), (-90.634, 46.978), (-90.651, 46.957)], [(-90.695, 46.983), (-90.697, 47.008), (-90.669, 47.0), (-90.695, 46.983)], [(-90.617, 46.989), (-90.609, 47.007), (-90.603, 46.995), (-90.617, 46.989)], [(-90.561, 47.04), (-90.563, 46.997), (-90.573, 47.036), (-90.561, 47.04)], [(-90.638, 47.029), (-90.65, 47.039), (-90.637, 47.038), (-90.638, 47.029)], [(-90.679, 47.019), (-90.687, 47.044), (-90.649, 47.053), (-90.679, 47.019)], [(-90.403, 47.025), (-90.449, 47.066), (-90.395, 47.077), (-90.403, 47.025)], [(-90.591, 47.067), (-90.583, 47.069), (-90.589, 47.06), (-90.591, 47.067)], [(-90.724, 47.078), (-90.727, 47.062), (-90.731, 47.08), (-90.724, 47.078)], [(-87.497, 45.061), (-87.49, 45.055), (-87.506, 45.06), (-87.497, 45.061)], [(-87.327, 45.157), (-87.375, 45.199), (-87.334, 45.212), (-87.327, 45.157)], [(-86.957, 45.305), (-86.948, 45.312), (-86.944, 45.301), (-86.957, 45.305)], [(-86.9, 45.295), (-86.937, 45.421), (-86.81, 45.423), (-86.9, 45.295)], [(-104.053, 41.001), (-111.047, 40.998), (-111.055, 45.001), (-104.058, 44.997), (-104.053, 41.001)], [(-66.764, 18.006), (-67.214, 17.962), (-67.153, 18.203), (-67.271, 18.362), (-67.138, 18.508), (-65.615, 18.382), (-65.598, 18.212), (-65.728, 18.186), (-65.885, 17.989), (-66.16, 17.929), (-66.764, 18.006)], [(-67.932, 18.113), (-67.871, 18.058), (-67.941, 18.08), (-67.932, 18.113)], [(-67.478, 18.379), (-67.482, 18.391), (-67.472, 18.383), (-67.478, 18.379)], [(-66.515, 17.893), (-66.523, 17.896), (-66.51, 17.9), (-66.515, 17.893)], [(-65.365, 18.12), (-65.576, 18.116), (-65.275, 18.134), (-65.365, 18.12)], [(-65.585, 18.256), (-65.598, 18.248), (-65.6, 18.256), (-65.585, 18.256)], [(-65.328, 18.296), (-65.337, 18.308), (-65.33, 18.316), (-65.328, 18.296)], [(-65.245, 18.31), (-65.316, 18.31), (-65.342, 18.345), (-65.245, 18.31)], [(-65.222, 18.321), (-65.23, 18.311), (-65.238, 18.321), (-65.222, 18.321)], [(-65.247, 18.333), (-65.266, 18.342), (-65.246, 18.335), (-65.247, 18.333)], [(-65.572, 18.352), (-65.565, 18.347), (-65.569, 18.342), (-65.572, 18.352)], [(-65.572, 18.382), (-65.566, 18.378), (-65.572, 18.376), (-65.572, 18.382)], [(-65.588, 18.391), (-65.591, 18.384), (-65.593, 18.391), (-65.588, 18.391)]]
    # Convert the list of (FIPS, distance) pairs into a labelled table for plotting.
    peers = pd.DataFrame(peers_list, columns=["FIPS", "distance"])
    base = gaz[["GEOID", "lat", "lon", "NAME", "USPS"]].rename(columns={"GEOID":"FIPS"}).copy()
    base["FIPS"] = base["FIPS"].astype(str).str.zfill(5)
    peers["FIPS"] = peers["FIPS"].astype(str).str.zfill(5)
    # A left join attaches county coordinates and names to recommended peers. Rows without usable
    # coordinates or distances are omitted from the map.
    df = peers.merge(base, on="FIPS", how="left").dropna(subset=["lat","lon","distance"])
    focus = base[base.FIPS == str(focus_fips).zfill(5)].dropna(subset=["lat","lon"])
    coords = pd.concat([df[["lat","lon"]], focus[["lat","lon"]]])
    fig = go.Figure()
    if coords.empty:
        return fig.update_layout(title="No mapped county coordinates available")
    # Unwrap longitudes around the circular mean to handle the Aleutian Islands.
    # Trigonometric functions use radians. The circular mean avoids incorrect averaging of
    # longitudes near the date line.
    angle = np.deg2rad(coords.lon.to_numpy())
    center = float(np.rad2deg(np.arctan2(np.sin(angle).mean(),np.cos(angle).mean())))
    def wrap(lon):
        return (np.asarray(lon,dtype=float)-center+180)%360+center-180
    bx, by = [], []
    # Each outline is a sequence of geographic coordinate pairs. None separates segments so Plotly
    # does not draw unwanted connecting lines.
    for ring in outlines:
        xx = wrap([v[0] for v in ring]); yy = [v[1] for v in ring]
        for i,(x,y) in enumerate(zip(xx,yy)):
            if i and abs(x-xx[i-1])>180: bx.append(None); by.append(None)
            bx.append(float(x)); by.append(y)
        bx.append(None); by.append(None)
    # A Plotly trace is one visual layer. Draw geographic outlines first, then county markers on
    # top.
    fig.add_trace(go.Scatter(x=bx,y=by,mode="lines",line=dict(color="#a3adb5",width=1),hoverinfo="skip",showlegend=False))
    # Always draw county centers; no remote tiles, GeoJSON or WebGL required.
    if not df.empty:
        fig.add_trace(go.Scatter(x=wrap(df.lon), y=df.lat, mode="markers", name="Peer counties", showlegend=False,
            customdata=df[["NAME","USPS","FIPS","distance"]].to_numpy(),
            hovertemplate="%{customdata[0]}, %{customdata[1]}<br>FIPS: %{customdata[2]}<br>Distance: %{customdata[3]:.4f}<extra></extra>",
            marker=dict(size=13,color=df.distance,colorscale="Viridis_r",showscale=True,
                line=dict(color="#263746",width=1),colorbar=dict(title=dict(text="Similarity<br>distance"),x=1.03,y=.5,len=.8,thickness=18))))
    if not focus.empty:
        fig.add_trace(go.Scatter(x=wrap(focus.lon), y=focus.lat,mode="markers+text",name="Focused county",
            text=focus.NAME+", "+focus.USPS,textposition="top center", textfont=dict(color="#263746",size=13),
            customdata=focus[["FIPS"]].to_numpy(),hovertemplate="%{text}<br>FIPS: %{customdata[0]}<extra>Focus</extra>",
            marker=dict(size=17,color="#d62728",symbol="diamond",line=dict(color="white",width=2))))
    xs=wrap(coords.lon); ys=coords.lat.to_numpy(); dx=max(float(np.ptp(xs))*.15,1.5); dy=max(float(np.ptp(ys))*.15,1.0)
    # Default to a familiar continental view, while retaining all selected points.
    continental = coords.lon.between(-125,-66).all() and coords.lat.between(24,50).all()
    xmin,xmax=float(xs.min()-dx),float(xs.max()+dx)
    ymin,ymax=float(ys.min()-dy),float(ys.max()+dy)
    if continental and map_view == "US National View":
        xmin,xmax=-126,-65
        ymin,ymax=23,51
    if not df.empty:
        fig.add_trace(go.Scatter(x=[None],y=[None],mode="markers",name="Peer counties (color scale)",marker=dict(size=11,color="#84939e",line=dict(color="#263746",width=1)),hoverinfo="skip",legendrank=1))
    fig.update_layout(autosize=True,height=560,margin=dict(l=45,r=100,t=15,b=95),
        legend=dict(orientation="h",x=0,y=-.16,xanchor="left",yanchor="top",itemclick=False,itemdoubleclick=False),
        plot_bgcolor="#f4f8fb",dragmode="pan",
        xaxis=dict(title="Longitude (°; wrapped if needed)",range=[xmin,xmax],showgrid=True,gridcolor="#e0e7eb"),
        yaxis=dict(title="Latitude (°)",range=[ymin,ymax],showgrid=True,gridcolor="#e0e7eb"))
    return fig


# Project standardized recommendation features to two dimensions using PCA or UMAP; preserve
# county identifiers.
# BEGINNER: def defines a reusable function. Inputs: X, idx, method, highlight. Indented
# statements form its body; return (when present) sends the result back to the caller.
def plot_projection_timeseries(X: pd.DataFrame, idx: pd.DataFrame, method: str, highlight: str, gaz=None) -> go.Figure:
    if method == "UMAP" and HAS_UMAP:
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
        Z = reducer.fit_transform(X.values.astype(np.float32))
    elif method == "PCA" and HAS_PCA:
        pca = PCA(n_components=2, random_state=42)
        Z = pca.fit_transform(X.values.astype(np.float32))
    else:
        raise RuntimeError(f"{method} not available")
    d = pd.DataFrame(Z, columns=["x","y"]); d["FIPS"] = X.index.astype(str).to_numpy()
    d["County"] = _county_labels(gaz, d["FIPS"]) if gaz is not None else d["FIPS"]
    d["Selection"] = np.where(d["FIPS"] == highlight, "Focused", "Other")
    fig = px.scatter(d, x="x", y="y", color="Selection", hover_name="County", hover_data={"FIPS": True},
                     color_discrete_map={"Other":"#0068c9", "Focused":"#d62728"},
                     category_orders={"Selection":["Other","Focused"]},
                     title=f"{method} Projection", height=DEFAULT_HEIGHT)
    fig.update_traces(marker=dict(size=5, opacity=.55), selector=dict(name="Other"))
    fig.update_traces(marker=dict(size=13, symbol="diamond", opacity=1, line=dict(width=2,color="white")), selector=dict(name="Focused"))
    for trace in fig.data:
        if trace.name == "Focused":
            trace.name = "Focused: " + str(d.loc[d["FIPS"] == highlight, "County"].iloc[0])
    _projection_style(fig, method)
    fig.update_layout(margin=dict(l=40, r=30, t=60, b=40), legend_title_text="Selection")
    return fig

# Offer interactive HTML and optional static exports; Chrome/Kaleido failures must not stop the
# analysis.
# BEGINNER: def defines a reusable function. Inputs: fig, prefix. Indented statements form its
# body; return (when present) sends the result back to the caller.
def fig_download_buttons(fig: go.Figure, prefix: str) -> None:
    """Offer an HTML export everywhere, and static exports only when supported.

    Kaleido 1.x requires a locally installed Chrome/Chromium executable.
    A missing browser must never stop the Peer Finder or other app pages.
    """
    import shutil

    with st.expander("⬇️ Export figure", expanded=False):
        st.download_button(
            "Download interactive HTML",
            data=fig.to_html(full_html=True, include_plotlyjs="cdn").encode("utf-8"),
            file_name=f"{prefix}.html",
            mime="text/html",
            key=_unique_key("dl", prefix, "html"), on_click="ignore",
        )
        chrome_available = any(shutil.which(name) for name in (
            "google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome"
        ))
        if not HAS_KALEIDO or not chrome_available:
            st.caption(
                "PNG, SVG and PDF exports are unavailable on this server "
                "(Kaleido and Google Chrome/Chromium are required). "
                "Interactive HTML export remains available."
            )
            return

        # Keep one prepared figure per export panel in this browser session.
        # A changed figure invalidates its old bytes, preventing stale downloads.
        state_key = _unique_key("export_state", prefix.split("_")[0] + "_" + prefix.split("_")[1] if "_" in prefix else prefix)
        signature = hashlib.sha256((prefix + fig.to_json()).encode("utf-8")).hexdigest()
        prepared = st.session_state.get(state_key, {})
        if prepared.get("signature") != signature:
            prepared = {}
        if st.button("Prepare PNG, SVG and PDF downloads", key=_unique_key("prepare", prefix)):
            prepared = {"signature": signature, "files": {}, "errors": {}}
            with st.spinner("Preparing publication figures..."):
                for fmt in ("png", "svg", "pdf"):
                    try:
                        export_fig = _publication_figure(fig) if fmt in ("svg", "pdf") else go.Figure(fig)
                        if fmt == "png":
                            w = int(export_fig.layout.width or 1000)
                            h = int(export_fig.layout.height or 480)
                            image_bytes = export_fig.to_image(format=fmt, width=w, height=h, scale=max(3, 3000 / w))
                        else:
                            image_bytes = export_fig.to_image(format=fmt, scale=1)
                        prepared["files"][fmt] = image_bytes
                    except Exception as exc:
                        prepared["errors"][fmt] = str(exc)
            st.session_state[state_key] = prepared
        for fmt, mime in (("png", "image/png"), ("svg", "image/svg+xml"), ("pdf", "application/pdf")):
            if fmt in prepared.get("files", {}):
                st.download_button(f"Download {fmt.upper()}", data=prepared["files"][fmt],
                    file_name=f"{prefix}.{fmt}", mime=mime,
                    key=_unique_key("dl", prefix, fmt), on_click="ignore")
            if fmt in prepared.get("errors", {}):
                st.warning(f"{fmt.upper()} export unavailable: {prepared['errors'][fmt]}")

# Time-series overlay (focus vs peers) — cases & deaths in the current window
# Draw selected and peer county weekly outcome series using the current analysis units.
# BEGINNER: def defines a reusable function. Inputs: nyt_w, focus_fips, peer_fips_list. Indented
# statements form its body; return (when present) sends the result back to the caller.
def plot_timeseries_overlay(nyt_w: pd.DataFrame, focus_fips: str, peer_fips_list: list[str]) -> go.Figure:
    """Overlay weekly cases+deaths for focus vs peers (per 100k if enabled)."""
    
    # --- FIX: ensure FIPS are strings for matching ---
    nyt_w["FIPS"] = nyt_w["FIPS"].astype(str).str.zfill(5)
    focus_fips = str(focus_fips).zfill(5)
    peer_fips_list = [str(p).zfill(5) for p in peer_fips_list]
    
     # --- DEBUG overlay FIPS info ---
    

    use_percap = bool(st.session_state.get("percap", False))
    keep = [focus_fips] + [p for p in peer_fips_list if p != focus_fips]
    df = (
        nyt_w.loc[nyt_w["FIPS"].isin(keep), ["FIPS", "week_end", "cases", "deaths"]]
            .copy()
            .assign(
                week_end=lambda d: pd.to_datetime(d["week_end"]),
                cases=lambda d: pd.to_numeric(d["cases"], errors="coerce"),
                deaths=lambda d: pd.to_numeric(d["deaths"], errors="coerce"),
            )
            .sort_values(["FIPS", "week_end"])
    )

    fig = go.Figure()

    # BEGINNER: def defines a reusable function. Inputs: fid, dash, width. Indented statements
    # form its body; return (when present) sends the result back to the caller.
    def add_pair(fid: str, dash: Optional[str], width: int):
        sub = df[df["FIPS"] == fid]
        if sub.empty:
            return
        fig.add_trace(go.Scatter(
            x=sub["week_end"], y=sub["cases"], name=f"{fid} — cases",
            mode="lines", line=dict(width=width, dash=dash)
        ))
        if sub["deaths"].notna().any():
            fig.add_trace(go.Scatter(
                x=sub["week_end"], y=sub["deaths"], name=f"{fid} — deaths",
                mode="lines", line=dict(width=width, dash=dash)
            ))

    # Focus (bold)
    add_pair(focus_fips, dash=None, width=3)
    # Peers (dotted)
    for p in keep:
        if p == focus_fips:
            continue
        add_pair(p, dash="dot", width=2)

    fig.update_layout(
        title="Weekly COVID-19 " + ("cases & deaths" if "deaths" in available_outcomes(df) else "cases (mortality unavailable)") + " (overlay)",
        height=DEFAULT_HEIGHT,
        xaxis_title="Week",
        yaxis_title=("Per 100k" if use_percap else "Counts"),
        margin=dict(l=40, r=30, t=60, b=40),
        legend_title_text="Series"
    )
    return fig

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar (streamlined — removed per-section info boxes)
# ─────────────────────────────────────────────────────────────────────────────

# RECOVIZ 2.0.4: accessible display metadata, separate from analytical data.
TABLE_COLUMNS = {
    'FIPS': ('County FIPS', 'Five-digit county or county-equivalent geographic identifier; leading zeros are significant.', None),
    'NAME': ('County Name', 'Name of the county or county-equivalent area.', None),
    'USPS': ('State', 'Two-letter postal abbreviation for the state or territory.', None),
    'distance': ('Similarity Distance', 'Weighted feature-space dissimilarity using the selected metric. Lower is closer; not geographic distance or a probability.', '%.4f'),
    'feature': ('Feature', 'Indicator and, for weekly observations, the week-ending date.', None),
    'focus_z': ('Focus County Z-Score', 'Standardized value for the selected county: number of standard deviations from the reference cohort mean; negative is below average.', '%.4f'),
    'peer_z': ('Peer County Z-Score', 'Standardized value for the recommended county, using the same reference cohort.', '%.4f'),
    'contribution': ('Distance Contribution', 'Nonnegative weighted contribution to squared Euclidean, Manhattan, or cosine distance, depending on the metric. Larger means more dissimilarity contribution, not causal importance.', '%.6f'),
    'DTW distance': ('DTW Distance', 'Constrained dynamic time warping distance: square root of accumulated squared alignment cost. Lower indicates closer trajectories. Units depend on the chosen normalization.', '%.4f'),
    'retention_frequency': ('Peer Retention Frequency', 'Fraction of perturbation trials in which this baseline peer remains in the top-k set, from 0 to 1. Higher indicates stability, not accuracy.', '%.3f'),
    'trial': ('Trial', 'Sequential number of the sensitivity scenario.', '%d'),
    'Jaccard': ('Jaccard Overlap', 'Intersection divided by union of baseline and trial peer sets; 0 means no overlap and 1 means identical membership.', '%.3f'),
    'retention': ('Baseline Peer Retention', 'Fraction of baseline peers retained in this scenario, from 0 to 1.', '%.3f'),
    'focus': ('Focus County FIPS', 'Five-digit identifier of the selected reference county.', None),
    'start': ('Window Start', 'First week-ending date included in the analysis.', None),
    'end': ('Window End', 'Last week-ending date included in the analysis.', None),
    'counties': ('Eligible Counties', 'Number of county or county-equivalent rows in the feature matrix after screening.', '%d'),
    'features': ('Standardized Features', 'Number of columns in the standardized feature matrix; zero-weight columns may be included.', '%d'),
    'outcomes': ('Available Outcomes', 'COVID-19 outcomes with observations in the eligible analysis window.', None),
    'observed_rows': ('Weekly Data Rows', 'Number of county-week rows in the screened COVID-19 data; not the number of nonmissing outcome values.', '%d'),
    'per_100k': ('Per 100,000 Residents', 'True if population normalization is enabled; false if raw counts are used.', None),
    'coverage': ('Minimum Coverage', 'Required fraction of weekly observations used to screen counties, from 0 to 1.', '%.2f'),
    'weights': ('Requested Group Weights', 'User-entered relative feature-group weights in JSON; unavailable groups are ignored and active weights normalized.', None),
    'k': ('Requested Peer Count', 'Maximum number of peers requested; fewer may be returned if insufficient candidates exist.', '%d'),
    'optional_data_acknowledged': ('Optional Data Acknowledged', 'True if the user enabled the optional local-data provenance acknowledgment; does not certify data quality.', None),
    'metric': ('Distance Metric', 'Similarity method used to rank counties: Euclidean, Manhattan or cosine.', None),
    'Jaccard_vs_Euclidean': ('Overlap with Euclidean', 'Jaccard overlap with the Euclidean baseline peer set, from 0 to 1; agreement is not accuracy.', '%.3f'),
    'seconds': ('Elapsed Time (s)', 'Elapsed wall-clock seconds for the operation, as timed by this evaluation; not a hardware-independent benchmark.', '%.4f'),
    'method': ('Method', 'Clustering or dimensionality reduction algorithm evaluated.', None),
    'clusters': ('Clusters Found', 'Number of distinct non-noise cluster labels.', '%d'),
    'noise_fraction': ('Noise Fraction', 'Fraction of observations labeled noise (-1); K-Means does not assign noise labels.', '%.3f'),
    'silhouette': ('Silhouette Score', 'Cluster cohesion versus separation, from -1 to 1. Higher generally indicates better separation on the evaluated non-noise subset.', '%.4f'),
    'davies_bouldin': ('Davies-Bouldin Index', 'Average relative within-cluster scatter versus between-cluster separation. Lower is generally better.', '%.4f'),
    'calinski_harabasz': ('Calinski-Harabasz Index', 'Ratio of between-cluster to within-cluster dispersion adjusted for sample and cluster counts. Higher generally indicates better separation on comparable data.', '%.3f'),
    'trustworthiness': ('Projection Trustworthiness', 'Neighborhood preservation score from 0 to 1; higher means fewer false neighbors introduced by projection.', '%.4f'),
    'retained_trials': ('Retained Trials', 'Number of scenarios in which the baseline peer reappeared.', '%d'),
    'total_trials': ('Total Trials', 'Number of valid scenarios evaluated.', '%d'),
    'rank_agreement': ('Exact Rank Agreement', 'Fraction of baseline peers occupying the same rank in the scenario; missing peers count as disagreements.', '%.3f'),
    'scenario': ('Scenario', 'Type of sensitivity comparison performed.', None),
    'peer_ids': ('Ordered Peer FIPS', 'Ordered list of recommended county identifiers for reproducibility.', None),
    'perturbation_pct': ('Weight Range (%)', 'Maximum relative weight perturbation in either direction.', '%.0f'),
    'Cases': ('Cases Trial Weight', 'Requested group weight before normalization; unavailable groups do not affect ranking.', '%.3f'),
    'Deaths': ('Deaths Trial Weight', 'Requested group weight before normalization; unavailable groups do not affect ranking.', '%.3f'),
    'ILI': ('ILI Trial Weight', 'Requested group weight before normalization; unavailable groups do not affect ranking.', '%.3f'),
    'Health': ('Health Trial Weight', 'Requested group weight before normalization; unavailable groups do not affect ranking.', '%.3f'),
}
TABLE_GUIDES = {
    'overview_peers': ('Recommended Peer Counties', 'Rows are ordered by increasing distance under the chosen features, weights and metric. Lower distance indicates closer profiles; zero does not imply identical raw values when weights are zero or cosine is used.'),
    'peer_rankings': ('Recommended Peer Counties', 'Read from top to bottom for the closest matches. The selected county is excluded; geographic proximity is not measured by this distance.'),
    'feature_explanation': ('Feature Contributions', 'Rows are sorted by decreasing contribution. Z-scores are relative to the reference cohort and may reflect imputed observations. Negative scores are below the mean; positive scores are above it. Contributions sum to squared Euclidean distance, Manhattan distance or cosine distance respectively; they do not establish causation.'),
    'temporal_peers': ('Temporal Peer Counties', 'Smaller DTW distances indicate closer aligned trajectories. Only complete observed trajectories are compared; shape-only mode standardizes each county separately. Distances across different settings are not directly comparable.'),
    'robustness_trials': ('Detailed Sensitivity Trials', 'Jaccard measures membership; exact rank agreement measures ordering. These are not accuracy metrics.'),
    'peer_retention': ('Baseline Peer Retention', 'A frequency of 1 means the peer appeared in every trial; 0 means it never reappeared. These frequencies measure stability across the selected sensitivity scenarios, not recommendation accuracy.'),
    'table1_dataset': ('Table 1. Dataset and Analysis Settings', 'Use this table to document the cohort, observation window and configuration. Requested weights are not necessarily the effective normalized weights.'),
    'table2_metrics': ('Table 2. Distance Metric Agreement and Runtime', 'Higher overlap means closer agreement with Euclidean recommendations, not greater accuracy. The Euclidean self-comparison is a baseline. Runtime includes ranking under the stated metric.'),
    'table3_clusters': ('Table 3. Clustering Quality and Runtime', 'Metrics are calculated on non-noise observations in weighted original feature space. Higher silhouette and Calinski-Harabasz and lower Davies-Bouldin generally indicate better separation. Different noise fractions complicate comparisons. Runtime measures fitting; blank values indicate unavailable or undefined metrics.'),
    'table4_projection': ('Table 4. Projection Quality and Runtime', 'Higher trustworthiness indicates better neighborhood preservation. Runtime includes projection and trustworthiness calculation. These are internal metrics, not external validation.'),
}


# Convert internal feature keys into display labels without changing the underlying research
# data.
# BEGINNER: def defines a reusable function. Inputs: value. Indented statements form its body;
# return (when present) sends the result back to the caller.
def readable_feature(value):
    """Format a feature name for display without changing the exported value."""
    value = str(value)
    for prefix, label in [('nyt_cases_', 'COVID-19 cases'), ('nyt_deaths_', 'COVID-19 deaths'), ('ili_', 'ILI rate')]:
        if value.startswith(prefix):
            raw = value[len(prefix):]
            try:
                return f"{label} (week ending {pd.Timestamp(raw):%b %d, %Y})"
            except (ValueError, TypeError):
                return f'{label} ({raw})'
    return {'smoking_rate':'Adult smoking rate', 'obesity_rate':'Adult obesity rate', 'diabetes_rate':'Diabetes prevalence'}.get(value, value)


# Construct display-only column labels, help, formatting and guides while preserving original
# CSV headers.
# BEGINNER: def defines a reusable function. Inputs: df, table_id. Indented statements form its
# body; return (when present) sends the result back to the caller.
def guided_table(df, table_id, **kwargs):
    """Display a copy with readable labels, header help and an accessible glossary."""
    title, guidance = TABLE_GUIDES[table_id]
    # The display table is a copy: friendly names and ranks do not modify the original analytical
    # table or its CSV headers.
    view = df.copy()
    if 'feature' in view:
        # map applies readable_feature to each entry in the feature column.
        view['feature'] = view['feature'].map(readable_feature)
    if table_id in ('overview_peers', 'peer_rankings', 'temporal_peers'):
        view.insert(0, 'Rank', range(1, len(view)+1))
    descriptions = {'Rank': ('Rank', 'Position in ascending distance order; 1 is the closest match.', '%d')}
    descriptions.update(TABLE_COLUMNS)
    config = {}
    st.markdown(f'**{title}**')
    st.caption(guidance)
    with st.expander('ℹ️ Table guide and column definitions', expanded=False):
        if view.empty:
            st.caption('No results are available for this configuration.')
        for col in view.columns:
            label, help_text, fmt = descriptions[col]
            st.markdown(f'**{label}:** {help_text}')
    for col in view.columns:
        label, help_text, fmt = descriptions[col]
        if fmt is not None:
            config[col] = st.column_config.NumberColumn(label, help=help_text, format=fmt)
        elif pd.api.types.is_bool_dtype(view[col]):
            config[col] = st.column_config.CheckboxColumn(label, help=help_text)
        else:
            config[col] = st.column_config.TextColumn(label, help=help_text)
    st.dataframe(view, column_config=config, hide_index=True, **kwargs)

# Everything inside this indented with block is rendered in the sidebar rather than the main page.
with st.sidebar:
    st.session_state.pop("active_analysis", None)
    st.title("RECOVIZ 2.1.4")
    st.header("Step 1: Choose a workspace")
    st.markdown("Click a section to open its workspace. The highlighted button shows your current section. Select the ℹ️ icon beside any section for instructions. Use the settings below to customize your analysis.")

    # Native Streamlit navigation buttons with independent information popovers.
    # Callbacks update the selected section before the next script run.
    nav_options = list(WORKSPACE_PAGES)
    # Migrate previously selected sections from release 2.0.9.
    previous = st.session_state.get("nav_section", "Overview")
    if previous in ("2D Explorer", "Clustering"):
        st.session_state["nav_section"] = "County Explorer"
    elif previous == "Robustness Analysis":
        st.session_state["nav_section"] = "Research & Evaluation"
    if st.session_state.get("nav_section") not in nav_options:
        st.session_state["nav_section"] = "Overview"
    st.caption("Sections")
    # Create one navigation button and one help control for each module; the active section is
    # kept in session state.
    for section in nav_options:
        col_nav, col_help = st.columns([0.82, 0.18], gap="small", vertical_alignment="center")
        with col_nav:
            st.button(section, key=f"nav_v2_{section}",
                      type="primary" if st.session_state["nav_section"] == section else "secondary",
                      use_container_width=True,
                      on_click=lambda name=section: st.session_state.update(nav_section=name))
        with col_help:
            with safe_popover("ℹ️"):
                st.markdown(f"**{section}**")
                st.write(WORKSPACE_HELP[section])
    # Session state is a per-user dictionary-like store that survives Streamlit reruns. get
    # supplies a default if the key is absent.
    nav = st.session_state["nav_section"]

    # Data window
    st.header("Step 2: Data window")
    focus_weeks = option_with_info("Number of weeks", st.slider, HELPER_INFO["focus_weeks"],
                                   min_value=8, max_value=78, value=int(st.session_state.get("focus_weeks",26)), step=1)
    st.session_state["focus_weeks"] = focus_weeks

    align_mode = option_with_info("Align features by…", st.radio, HELPER_INFO["align_mode"],
                                  options=["Calendar end date", "Pick explicit end week"],
                                  index=0 if st.session_state.get("align_mode","Calendar end date")=="Calendar end date" else 1)
    st.session_state["align_mode"] = align_mode

    default_align = st.session_state.get("align_date") or date(2021, 12, 26)
    align_date = None if align_mode == "Calendar end date" else option_with_info(
        "Pick end-of-week (Sunday)", st.date_input, HELPER_INFO["align_date"],
        value=default_align)
    st.session_state["align_date"] = align_date

    # Preprocessing
    st.header("Step 3: Preprocessing")
    st.session_state["trust_optional"] = st.checkbox("Use local CHR / county-varying ILI (verify provenance)", value=False)
    percap = option_with_info("Normalize per 100k (population)", st.checkbox, HELPER_INFO["percap"],
                              value=bool(st.session_state.get("percap", False)))
    st.session_state["percap"] = percap
    if percap:
        st.warning("Confirm chr_min.csv contains verified population estimates; missing populations are excluded.")
    coverage = option_with_info("Min county coverage (0–1)", st.slider, HELPER_INFO["coverage"],
                                min_value=0.0, max_value=1.0, value=float(st.session_state.get("coverage",0.6)), step=0.05)
    st.session_state["coverage"] = coverage

    # Neighbors & Projection
    st.header("Step 4: Neighbors & projection")
    st.session_state["metric_v2"] = st.selectbox("Similarity metric", ["Euclidean", "Manhattan", "Cosine"])
    for group in ["Cases", "Deaths", "ILI", "Health"]:
        st.session_state["weight_" + group] = st.slider(group + " weight", 0, 100, 50, key="v2_weight_" + group, help="Ignored when this feature group is unavailable.")
    k_neighbors = option_with_info("Number of peers (k)", st.slider, HELPER_INFO["k_neighbors"],
                                   min_value=3, max_value=30, value=int(st.session_state.get("k_neighbors",10)), step=1)
    st.session_state["k_neighbors"] = k_neighbors
    proj_method = option_with_info("2D projection (recommender features)", st.selectbox, HELPER_INFO["proj_method"],
                                   options=["UMAP","PCA","None"],
                                   index=["UMAP","PCA","None"].index(st.session_state.get("proj_method","UMAP")))
    st.session_state["proj_method"] = proj_method
    use_hdb = option_with_info("HDBSCAN clustering (if installed)", st.checkbox, HELPER_INFO["use_hdb"],
                               value=bool(st.session_state.get("use_hdb", False)))
    st.session_state["use_hdb"] = use_hdb

    with st.expander("📌 Case-study presets", expanded=False):
        c1, c2, c3 = st.columns(3)
        if c1.button("Dallas 2021"):
            st.session_state["preset"] = {"name":"Dallas 2021","fips":"48113",
                                          "align_to": pd.Timestamp("2021-12-26"), "focus_weeks": 26}
        if c2.button("NYC early COVID"):
            st.session_state["preset"] = {"name":"NYC early COVID","fips":"36061",
                                          "align_to": pd.Timestamp("2020-04-05"), "focus_weeks": 20}
        if c3.button("Clear preset"):
            st.session_state.pop("preset", None)

    if st.button("Reset app & data"):
        st.cache_data.clear()
        st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# Coverage & window helpers
# ─────────────────────────────────────────────────────────────────────────────
# Load the cached sources, reconcile county IDs with Gazetteer coverage and reject an empty
# matched NYT dataset.
# BEGINNER: def defines a reusable function. This function takes no explicit arguments. Indented
# statements form its body; return (when present) sends the result back to the caller.
def _load_all():
    gaz    = load_gazetteer()
    chr_df = load_chr(gaz)
    ili    = load_ili() if st.session_state.get("trust_optional", False) else pd.DataFrame({"FIPS": pd.Series(dtype=str), "week_end": pd.Series(dtype="datetime64[ns]"), "ili_rate": pd.Series(dtype=float)})
    nyt    = load_nyt_weekly()
    nyt["FIPS"] = normalize_fips(nyt["FIPS"])
    gaz["GEOID"] = normalize_fips(gaz["GEOID"])
    matched = nyt["FIPS"].isin(gaz["GEOID"])
    if not matched.any():
        raise ValueError(f"No NYT counties match the Gazetteer. NYT sample: {nyt['FIPS'].dropna().head(5).tolist()}; Gazetteer sample: {gaz['GEOID'].dropna().head(5).tolist()}. Check both files.")
    nyt = nyt.loc[matched].copy()
    nyt_coverage(nyt)
    return gaz, chr_df, ili, nyt

# Apply presets or sidebar date settings and build an inclusive Sunday-ending sequence of weeks.
# BEGINNER: def defines a reusable function. Inputs: nyt, ili. Indented statements form its body;
# return (when present) sends the result back to the caller.
def _current_window(nyt, ili):
    preset = st.session_state.get("preset") or {}
    n = int(preset.get("focus_weeks", st.session_state.get("focus_weeks", 26)))
    requested = preset.get("align_to") or st.session_state.get("align_date") or nyt["week_end"].max()
    end, _, _ = clamp_to_nyt(pd.Timestamp(requested), nyt)
    end = end - pd.Timedelta(days=(end.weekday() + 1) % 7)
    weeks = pd.date_range(end=end, periods=n, freq="W-SUN")
    return weeks[0], weeks[-1], weeks

# ─────────────────────────────────────────────────────────────────────────────
# Safe per-capita normalization (fix for missing/zero population)
# ─────────────────────────────────────────────────────────────────────────────
# Convert outcomes to rates per 100,000 using positive county population; missing denominators
# remain missing.
# BEGINNER: def defines a reusable function. Inputs: df, chr_df. Indented statements form its
# body; return (when present) sends the result back to the caller.
def _safe_percap(df, chr_df):
    tmp = df.copy()
    # Index the population table by FIPS so each county observation can retrieve its denominator.
    pop = pd.to_numeric(chr_df.set_index("FIPS")["population"], errors="coerce")
    # Map every row to its county population; repeated weeks for a county use the same population
    # snapshot.
    denominator = tmp["FIPS"].map(pop)
    # Zero, negative or missing population cannot be a valid denominator; preserve those results
    # as missing.
    denominator = denominator.where(denominator > 0)
    for c in available_outcomes(tmp):
        # Compute weekly counts per 100,000 residents by dividing by population then multiplying
        # by 100,000.
        tmp[c] = pd.to_numeric(tmp[c], errors="coerce") / denominator * 100000
    return tmp

# Restrict dates, apply optional normalization and screen county coverage before creating the
# feature matrix.
# BEGINNER: def defines a reusable function. Inputs: nyt, ili, chr_df, weeks. Indented statements
# form its body; return (when present) sends the result back to the caller.
def _window_frames(nyt, ili, chr_df, weeks):
    # Boolean filtering retains only observations whose date belongs to the selected analysis
    # window.
    nyt_w = nyt.loc[nyt["week_end"].isin(weeks)].copy()
    if "deaths" not in nyt_w:
        nyt_w["deaths"] = np.nan
    for c in ("cases", "deaths"):
        nyt_w[c] = pd.to_numeric(nyt_w[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if nyt_w.duplicated(["FIPS", "week_end"]).any():
        raise ValueError("Duplicate weekly NYT county records")
    if st.session_state.get("percap", False):
        nyt_w = _safe_percap(nyt_w, chr_df)
    ili_w = ili.loc[ili["week_end"].isin(weeks)].copy()
    # Coverage counts distinct weeks with observations for all currently available NYT
    # outcomes.
    # For each county count distinct observed weeks, divide by the number requested, and obtain a
    # coverage fraction between zero and one.
    cov = nyt_w.dropna(subset=available_outcomes(nyt_w)).groupby("FIPS")["week_end"].nunique() / len(weeks)
    # Retain county IDs meeting the selected minimum coverage and having at least one observed
    # week.
    keep = cov.index[(cov >= st.session_state.get("coverage", .6)) & (cov > 0)]
    nyt_w = nyt_w.loc[nyt_w["FIPS"].isin(keep)].copy()
    if "deaths" not in available_outcomes(nyt_w):
        st.caption("Cases-only analysis: no observed mortality in the eligible window. Death weights are ignored.")
    X, idx = make_raw_weekly_features(nyt_w, ili_w, chr_df, list(weeks))
    return nyt_w, ili_w, X, idx

# Expose eligible county names and FIPS, honoring the selected preset where possible.
# BEGINNER: def defines a reusable function. Inputs: gaz, idx_df, preset, label. Indented
# statements form its body; return (when present) sends the result back to the caller.
def _select_county(gaz, idx_df, preset=None, label="Choose a county name…"):
    meta = gaz[["GEOID","NAME","USPS"]].copy()
    meta["label"] = meta["NAME"] + " (" + meta["USPS"] + ") — " + meta["GEOID"]
    meta = meta[meta["GEOID"].isin(idx_df["FIPS"].tolist())].sort_values("label")
    fips_to_label = dict(zip(meta["GEOID"], meta["label"]))
    options = meta["label"].tolist()
    if not options:
        st.warning("No eligible counties in this selection.")
        st.stop()
    default_index = 0
    if preset and preset.get("fips") in fips_to_label:
        try:
            default_index = options.index(fips_to_label[preset["fips"]])
        except ValueError:
            default_index = 0
    selected_label = option_with_info(
        label, st.selectbox,
        "This is your focus county; recommendations and highlights are relative to this selection.",
        options=options, index=default_index
    )
    sel_fips = selected_label.split("—")[-1].strip()
    return sel_fips, fips_to_label

# ─────────────────────────────────────────────────────────────────────────────
# Pages
# ─────────────────────────────────────────────────────────────────────────────
# Summarize historical source coverage and produce a first weighted peer ranking and CSV.
# BEGINNER: This is a page-rendering function, called by the router when its section is selected.
# It reads the current settings, creates widgets and sends results to the browser. Defining it
# does not immediately run its body.
def page_overview():
    page_header("Overview")
    # A short welcome stays visible; detailed instructions can be opened when needed.
    # An expander hides long text without changing any calculation or user selection.
    st.subheader("👋 Welcome to RECOVIZ")
    st.info("**Step 1:** Choose a workspace in the left sidebar.  \n"
            "**Step 2:** Set the observation window, preprocessing and similarity options.  \n"
            "**Step 3:** Choose a focus county in the main panel and explore the results.")
    with st.expander("📘 Show Instructions / About RECOVIZ", expanded=False):
        st.markdown("""
### What is RECOVIZ?
RECOVIZ helps researchers and other users explore historical county-level COVID-19 data, identify comparable counties, understand recommendations and assess their sensitivity to analytical choices.

#### Operating workflow
1. **Choose a workspace** from the sidebar. Start with Overview or Peer Finder.
2. **Set the data window.** Choose the number of weeks and, if desired, an explicit ending Sunday.
3. **Configure preprocessing.** Set minimum coverage, optionally normalize counts per 100,000 residents, and enable optional health data only after verifying provenance.
4. **Choose similarity settings.** Select Euclidean, Manhattan or cosine distance, feature weights and number of peers. Unavailable feature groups are ignored.
5. **Choose a focus county** in the main panel. Results update using your selections.
6. **Explore and export.** Use the relevant workspace to inspect explanations, maps, trajectories or research tables. Download results where export controls are provided.

#### Three analytical capabilities
| Capability | Workspaces | Purpose |
|:--|:--|:--|
| Explainable recommendations | Peer Finder | Rank similar counties and explain feature contributions. |
| Multidimensional and temporal exploration | County Explorer, Temporal Explorer | Explore projections, geographic groups and disease trajectory similarity. |
| Robustness and evaluation | Research & Evaluation | Assess sensitivity and compute internal evaluation metrics. |

Overview provides orientation, dataset coverage and an initial peer ranking. Five main workspaces retain all seven original analytical views. County Explorer contains 2D Explorer and geographic Clustering; Research & Evaluation contains Robustness Analysis and Evaluation Tables.

#### Data sources and coverage
| Dataset | Source | Coverage |
|:--|:--|:--|
| Weekly COVID-19 cases and deaths | [The New York Times](https://github.com/nytimes/covid-19-data) | Historical; see loaded coverage below |
| County health indicators and population | [County Health Rankings & Roadmaps](https://www.countyhealthrankings.org/health-data) | 2023 source snapshot |
| Geographic attributes | [U.S. Census Gazetteer](https://www.census.gov/geographies/reference-files/time-series/geo/gazetteer-files.html) | 2023 snapshot |
| Optional county-varying ILI | User-verified local data | Not included in the supplied package |

**Interpretation notes:** Peer rankings depend on the selected data and settings. Stability is not evidence of clinical accuracy. The Clustering view in County Explorer applies K-Means to projected geographic attributes; the Evaluation Tables view instead evaluates clustering in weighted recommendation feature space. These are different analyses. RECOVIZ is a retrospective research tool, not a live surveillance or clinical decision system.

#### Data citation and developer attribution
Designed and developed by **[Mohammad Shaito, Ph.D.](https://sites.google.com/view/mohammad-shaito/home)**.

Contact: [mohammad.shaito@mavs.uta.edu](mailto:mohammad.shaito@mavs.uta.edu) | [mshaito78@gmail.com](mailto:mshaito78@gmail.com).

Related research applications: [STPH-Viz](https://doi.org/10.1007/s10708-025-11311-x) and [PhysioViz](https://doi.org/10.1007/978-3-032-38039-5_29).
""")
    st.markdown("""<style>.recoviz-mobile-tip {display:none;} @media (max-width:768px) {.recoviz-mobile-tip {display:block; margin:8px 0;}}</style><div class="recoviz-mobile-tip">📱 Open the sidebar using the control at the top left.</div>""", unsafe_allow_html=True)

    try:
        gaz, chr_df, ili, nyt = _load_all()
        # Coverage caption
        _, nyt_max = nyt_coverage(nyt)
        ili_min, ili_max = pd.to_datetime(ili["week_end"].min()), pd.to_datetime(ili["week_end"].max())
        st.caption(f"NYT last week: **{nyt_max.date()}** | ILI: {ili_max.date() if pd.notna(ili_max) else 'not included'}")
        st.info("Historical COVID-19 data. Local CHR/ILI provenance must be verified independently; optional features are disabled by default. Missing weekly values are median-imputed after coverage screening.")

        # Window + features
        _, _, weeks = _current_window(nyt, ili)
        nyt_w, ili_w, X_df, idx_df = _window_frames(nyt, ili, chr_df, weeks)

        # County selector + peers
        county_picker_heading()
        preset = st.session_state.get("preset")
        sel_fips, _ = _select_county(gaz, idx_df, preset)

        idx_list = X_df.index.tolist()
        if sel_fips not in idx_list:
            st.stop()
        q_idx = idx_list.index(sel_fips)
        X_np = X_df.values.astype(np.float32 if HAS_FAISS else np.float64)
        k = int(st.session_state.get("k_neighbors", 10))
        peers = weighted_ui_peers(X_df.loc[idx_list], sel_fips, k)
        peers_df = pd.DataFrame(peers, columns=["FIPS","distance"])
        peers_named = (peers_df.merge(gaz[["GEOID","NAME","USPS"]], left_on="FIPS", right_on="GEOID", how="left")
                              .drop(columns=["GEOID"])[["FIPS","NAME","USPS","distance"]])

        st.subheader("Counties most similar to yours")
        guided_table(peers_named, "overview_peers", width="stretch", height=360)

        # Peers CSV download
        st.download_button("⬇️ Download peers (CSV)",
                           peers_named.to_csv(index=False).encode("utf-8"),
                           file_name=f"peers_{sel_fips}.csv",
                           mime="text/csv",
                           key=_unique_key("dl", "peers_overview_csv"))

    except Exception as ex:
        st.error(f"Overview failed: {ex}")
        st.stop()

# Rank peers, optionally restrict candidates by state, explain distances, and visualize
# geographic and temporal comparisons.
# BEGINNER: This is a page-rendering function, called by the router when its section is selected.
# It reads the current settings, creates widgets and sends results to the browser. Defining it
# does not immediately run its body.
def page_peer_finder():
    page_header("Peer Finder")
    try:
        gaz, chr_df, ili, nyt = _load_all()
        _, _, weeks = _current_window(nyt, ili)
        nyt_w, ili_w, X_df, idx_df = _window_frames(nyt, ili, chr_df, weeks)

        # --- State filter + limit-peers toggle ---
        states = ["All"] + sorted(gaz["USPS"].dropna().unique().tolist())
        state_sel = option_with_info(
            "Filter by state (optional)", st.selectbox,
            HELPER_INFO["state_filter"],
            options=states,
            index=0
        )
        limit_peers_state = option_with_info(
            "Limit peers to this state", st.checkbox,
            HELPER_INFO["limit_peers_state"],
            value=False
        )

        # Apply state filter to the county dropdown list only
        if state_sel != "All":
            allowed_fips = set(gaz.loc[gaz["USPS"] == state_sel, "GEOID"].astype(str))
            idx_df = idx_df[idx_df["FIPS"].isin(allowed_fips)].reset_index(drop=True)

        county_picker_heading()
        preset = st.session_state.get("preset")
        sel_fips, _ = _select_county(gaz, idx_df, preset)

        # Build peers with optional in-state scope
        idx_list = X_df.index.tolist()
        if sel_fips not in idx_list:
            st.stop()

        k = int(st.session_state.get("k_neighbors", 10))

        if state_sel != "All" and limit_peers_state:
            allowed_fips = list(gaz.loc[gaz["USPS"] == state_sel, "GEOID"].astype(str))
            idx_scope = [f for f in idx_list if f in allowed_fips]
            if sel_fips not in idx_scope:
                st.info("Focused county not in the selected state's filtered set; showing all-state peers instead.")
                q_idx = idx_list.index(sel_fips)
                X_np = X_df.loc[idx_list].values.astype(np.float32 if HAS_FAISS else np.float64)
                peers = weighted_ui_peers(X_df.loc[idx_list], sel_fips, k)
            else:
                q_idx = idx_scope.index(sel_fips)
                X_np = X_df.loc[idx_scope].values.astype(np.float32 if HAS_FAISS else np.float64)
                peers = weighted_ui_peers(X_df.loc[idx_scope], sel_fips, k)
        else:
            q_idx = idx_list.index(sel_fips)
            X_np = X_df.loc[idx_list].values.astype(np.float32 if HAS_FAISS else np.float64)
            peers = weighted_ui_peers(X_df.loc[idx_list], sel_fips, k)

        peers_df = pd.DataFrame(peers, columns=["FIPS","distance"])
        peers_named = (peers_df.merge(gaz[["GEOID","NAME","USPS"]], left_on="FIPS", right_on="GEOID", how="left")
                              .drop(columns=["GEOID"])[["FIPS","NAME","USPS","distance"]])

        if not peers:
            st.info("No eligible peers in this scope.")
            return
        guided_table(peers_named, "peer_rankings", width="stretch")
        explain_peer_ui(X_df, sel_fips, peers)
        # --- Feature comparison (Gazetteer)
        st.markdown("## Compare your county with one peer")
        gaz_view = prepare_gaz_feature_view(gaz)
        feature_choices = ["gaz_aland","gaz_awater","gaz_aland_sqmi","gaz_awater_sqmi","gaz_intptlat","gaz_intptlong"]
        sel_features = option_with_info(
            "Pick numeric features", st.multiselect,
            "Choose Gazetteer attributes to compare side-by-side.",
            options=feature_choices,
            default=["gaz_aland","gaz_awater","gaz_aland_sqmi","gaz_awater_sqmi"]
        )
        feature_glossary_ui(feature_choices)

        peer_labels    = (peers_named["NAME"] + " (" + peers_named["USPS"] + ")").tolist()
        peer_fips_list = peers_named["FIPS"].tolist()
        peer_ix = option_with_info(
            "Choose a peer to overlay", st.selectbox,
            "Pick one recommended county to compare against the focused county in the feature bar chart.",
            options=list(range(len(peer_labels))),
            format_func=lambda i: peer_labels[i] if 0 <= i < len(peer_labels) else "—",
            index=0 if len(peer_labels) else 0
        )
        peer_fips = peer_fips_list[peer_ix] if len(peer_fips_list) else sel_fips

        if sel_features and (gaz_view["fips"] == sel_fips).any() and (gaz_view["fips"] == peer_fips).any():
            focus_row = gaz_view[gaz_view["fips"] == sel_fips].iloc[0]
            peer_row  = gaz_view[gaz_view["fips"] == peer_fips].iloc[0]
            df_bar = pd.DataFrame({
                "feature": sel_features,
                "Focused county": [focus_row[f] for f in sel_features],
                "Peer":            [peer_row[f]  for f in sel_features],
            })
            fig_bar = px.bar(df_bar.melt(id_vars="feature", var_name="who", value_name="value"),
                             x="feature", y="value", color="who", barmode="group",
                             title="Feature comparison (focused vs peer)")
            fig_bar.update_traces(hovertemplate="%{x}<br>%{y}<br>%{customdata}",
                                  customdata=[FEATURE_INFO.get(f, "") for f in df_bar["feature"]])
            fig_bar.update_layout(height=DEFAULT_HEIGHT, margin=dict(l=40, r=30, t=60, b=40))
            st.plotly_chart(fig_bar, width="stretch", theme=None)
            fig_download_buttons(fig_bar, f"overlay_features_{sel_fips}_vs_{peer_fips}")
            
            # --- Legend for Feature Comparison ---
            st.markdown(
                """
                <div style='font-size:0.92rem; color:gray; background-color:#f8f9fa;
                         border:1px solid #e0e0e0; padding:10px 12px; border-radius:8px;'>
                <b>Legend — Feature Comparison:</b><br>
                • Each bar pair compares the selected (<b>Focused</b>) county and a chosen <b>Peer</b>.<br>
                • Values are based on <b>Gazetteer attributes</b> such as land and water area.<br>
                <b>Note:</b> Gazetteer values are not population-normalized.
                </div>
                """,
                unsafe_allow_html=True
            )
            
        else:
            st.info("Select at least one feature to show the overlay.")

        # --- Epidemic overlay (cases + deaths)
        
        
        try:
            focus_id = str(sel_fips).zfill(5)
            peer_ids = [str(f).zfill(5) for f in peers_named["FIPS"].tolist()]
            available_ids = nyt_w["FIPS"].astype(str).unique().tolist()
            
            # Check if focus or peers exist AND if there are any non-zero cases/deaths
            has_data = (
                 (focus_id in available_ids or any(p in available_ids for p in peer_ids))
                  and nyt_w[["cases", "deaths"]].notna().any().any()
            )
            
            if has_data:
                st.markdown("## Epidemic overlay (available outcomes)")
                top_peer_fips = peers_named["FIPS"].tolist()[: min(5, len(peers_named))]
                fig_ts = plot_timeseries_overlay(nyt_w, sel_fips, top_peer_fips)
                st.plotly_chart(fig_ts, width="stretch", theme=None)
                fig_download_buttons(fig_ts, f"overlay_timeseries_{sel_fips}")
            else:
                st.info("Epidemic overlay hidden — no matching data for selected county or peers.")
        except Exception as e:
                 st.info(f"Epidemic overlay unavailable ({e}).")
                
       # st.markdown("## Epidemic overlay (available outcomes)")
        #top_peer_fips = peers_named["FIPS"].tolist()[: min(5, len(peers_named))]

        # Debug: show NYT weekly values before plotting
       # st.write("🧾 Debug NYT Weekly Data", nyt_w.head(10))
        #st.write("Total cases:", float(nyt_w["cases"].sum()), "Total deaths:", float(nyt_w["deaths"].sum()))

        #fig_ts = plot_timeseries_overlay(nyt_w, sel_fips, top_peer_fips)
        #st.plotly_chart(fig_ts, width="stretch")
        #fig_download_buttons(fig_ts, f"overlay_timeseries_{sel_fips}")
        
        # Peer map (scatter fallback)
        st.markdown("## Peer County Map (similarity distance)")
        map_view = st.radio("Map view", ["US National View", "Zoom to Peer Counties"], horizontal=True, help="National view includes all mapped peers; locations outside the contiguous US trigger an expanded view.")
        fig_map = plot_choropleth(peers, gaz, title="Peer Counties: Similarity Distance", focus_fips=sel_fips, map_view=map_view)
        st.plotly_chart(fig_map, width="stretch", config={"scrollZoom": True, "displaylogo": False}, theme=None)
        st.caption("Lower similarity distances indicate closer feature profiles. Geographic outlines: Natural Earth and historical Basemap US county data (dissolved to states). County centers: US Census Gazetteer. Coordinate view may stretch with screen width; not an equal-area map.")
        fig_download_buttons(fig_map, f"peer_map_{sel_fips}")
        
        # --- Legend for Peer Choropleth ---
        st.markdown(
            """
            <div style='font-size:0.92rem; color:gray; background-color:#f8f9fa;
                    border:1px solid #e0e0e0; padding:10px 12px; border-radius:8px;'>
            <b>Legend — Peer County Map:</b><br>
            • Each circle marks the geographic center of a <b>recommended peer county</b>.<br>
            • Color reflects <b>feature-space distance</b>. Lower values indicate greater similarity. The focused county is marked with a red diamond.<br>
            • The map shows county centers, not filled county boundaries. Scroll to zoom or drag to pan.<br><br>
            <b>Note:</b> These distances are derived from multi-feature comparisons (epidemic and optional verified health data)
            and do <u>not</u> represent physical map distance.
            </div>
            """,
            unsafe_allow_html=True
        )

    except Exception as ex:
        st.error(f"Peer Finder failed: {ex}")
        st.stop()

# Display exploratory PCA/UMAP of standardized epidemiological features, optional nearest-
# neighbor view and HDBSCAN.
# BEGINNER: This is a page-rendering function, called by the router when its section is selected.
# It reads the current settings, creates widgets and sends results to the browser. Defining it
# does not immediately run its body.
def page_2d_explorer():
    page_header("2D Explorer")
    try:
        gaz, chr_df, ili, nyt = _load_all()
        _, _, weeks = _current_window(nyt, ili)
        _, _, X_df, idx_df = _window_frames(nyt, ili, chr_df, weeks)

        county_picker_heading()
        preset = st.session_state.get("preset")
        sel_fips, _ = _select_county(gaz, idx_df, preset, label="Choose a county name…")

        proj_method = st.session_state.get("proj_method","UMAP")
        if proj_method == "None":
            st.warning("Projection disabled. Choose UMAP or PCA in the sidebar.")
            return

        #fig_proj = plot_projection_timeseries(X_df, idx_df, proj_method, highlight=sel_fips, gaz=gaz)
        #st.plotly_chart(fig_proj, width="stretch")
        #fig_download_buttons(fig_proj, f"projection_{proj_method.lower()}_{sel_fips}")
        
        # --- Optional Focus View Toggle ---
        show_focus_view = st.checkbox(
             "🔍 Focus view (nearest 200 counties)",
            value=False,
            help="Show only the selected county and its nearest 200 neighbors in feature space."
        )

        # Compute projection
        fig_proj = None
        if show_focus_view:
            # Calculate nearest neighbors in the projected space
            try:
                from sklearn.metrics.pairwise import euclidean_distances

                Z = X_df.values.astype(float)
                ids = idx_df["FIPS"].tolist()
                if sel_fips not in ids:
                     st.warning("Selected county not in dataset.")
                else:
                    i_sel = ids.index(sel_fips)
                    dists = euclidean_distances(Z, Z[i_sel:i_sel+1]).ravel()
                    nearest_ids = [ids[i] for i in np.argsort(dists)[:200]]

                    # Filter to focus + neighbors
                    X_focus = X_df.loc[nearest_ids]
                    idx_focus = pd.DataFrame({"FIPS": nearest_ids})
                    fig_proj = plot_projection_timeseries(X_focus, idx_focus, proj_method, highlight=sel_fips, gaz=gaz)

                    st.caption(f"Viewing nearest 200 counties around **{sel_fips}**.")
            except Exception as e:
                st.info(f"Focus view unavailable ({e}). Using global view instead.")
                fig_proj = plot_projection_timeseries(X_df, idx_df, proj_method, highlight=sel_fips, gaz=gaz)
        else:
             # Global default
            fig_proj = plot_projection_timeseries(X_df, idx_df, proj_method, highlight=sel_fips, gaz=gaz)

        # Show chart
        if fig_proj is None:
            fig_proj = plot_projection_timeseries(X_df, idx_df, proj_method, highlight=sel_fips, gaz=gaz)
        st.plotly_chart(fig_proj, width="stretch", theme=None)
        fig_download_buttons(fig_proj, f"projection_{proj_method.lower()}_{sel_fips}")
        
        # --- Explanation of color meaning (small user guide) ---
        st.markdown(
             """
             <div style='font-size:0.92rem; color:gray; background-color:#f8f9fa;
                 border:1px solid #e0e0e0; padding:8px 12px; border-radius:8px;'>
            <b>Legend:</b><br>
            <span style='color:#1f77b4;'>● Other</span> — all other U.S. counties plotted in the same 2D feature space.<br>
            <span style='color:#d62728;'>◆ Focused</span> — your selected county, highlighted to show its relative location.<br><br>
             <b>Note:</b> The two labeled projection axes represent abstract similarity dimensions derived from all features 
            (COVID-19 cases and deaths, plus optional verified ILI and health indicators). They do <u>not</u> correspond to geographic coordinates.
            </div>
            """,
            unsafe_allow_html=True
        )
        
################################################################
        # Optional HDBSCAN clustering
        use_hdb = st.session_state.get("use_hdb", False)
        if use_hdb and HAS_HDBSCAN:
            try:
                if proj_method == "UMAP" and HAS_UMAP:
                    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
                    Z = reducer.fit_transform(X_df.values.astype(np.float32))
                elif proj_method == "PCA" and HAS_PCA:
                    pca = PCA(n_components=2, random_state=42)
                    Z = pca.fit_transform(X_df.values.astype(np.float32))
                else:
                    Z = X_df.values[:, :2]
                labels = hdbscan.HDBSCAN(min_cluster_size=25).fit_predict(X_df.values.astype(np.float32))
                d = pd.DataFrame(Z, columns=["x","y"]); d["cluster"] = labels.astype(int).astype(str)
                d["FIPS"] = idx_df["FIPS"].values
                d["County"] = _county_labels(gaz, d["FIPS"])
                order, colors = _cluster_style(d["cluster"])
                fig_hdb = px.scatter(d, x="x", y="y", color="cluster", hover_name="County", hover_data={"FIPS": True},
                                     category_orders={"cluster": order}, color_discrete_map=colors,
                                     title="Recommender projection with HDBSCAN clusters")
                fig_hdb.update_traces(marker=dict(size=5, opacity=.65))
                _projection_style(fig_hdb, proj_method)
                foc = d[d["FIPS"] == sel_fips]
                if not foc.empty:
                    fig_hdb.add_trace(go.Scatter(x=foc["x"], y=foc["y"], mode="markers",
                        marker=dict(size=15, symbol="circle-open", color="#D62728", line=dict(width=3)),
                        name="Focused: " + str(foc["County"].iloc[0]), text=foc["County"],
                        customdata=foc[["FIPS"]].to_numpy(),
                        hovertemplate="%{text}<br>FIPS: %{customdata[0]}<extra></extra>"))
                st.plotly_chart(fig_hdb, width="stretch", theme=None)
                fig_download_buttons(fig_hdb, "recommender_hdbscan")
            except Exception:
                st.info("HDBSCAN plotting failed (library missing or small sample).")

    except Exception as ex:
        st.error(f"2D Explorer failed: {ex}")
        st.stop()

# Project standardized land/water area and coordinates, then apply K-Means to the two-
# dimensional geographic projection.
# BEGINNER: This is a page-rendering function, called by the router when its section is selected.
# It reads the current settings, creates widgets and sends results to the browser. Defining it
# does not immediately run its body.
def page_clustering():
    page_header("Clustering")
    st.markdown("**Phase 6: Projection + optional clustering**")
    try:
        gaz, chr_df, ili, nyt = _load_all()

        # Gazetteer feature matrix
        feature_choices = ["gaz_aland","gaz_awater","gaz_aland_sqmi","gaz_awater_sqmi","gaz_intptlat","gaz_intptlong"]
        M = prepare_gaz_feature_view(gaz)
        Zmat = M[["gaz_aland_sqmi", "gaz_awater_sqmi", "gaz_intptlat", "gaz_intptlong"]].astype(float).dropna()
        M = M.loc[Zmat.index].copy()
        Zmat = (Zmat - Zmat.mean()) / (Zmat.std() + 1e-8)

        # Projection
        proj_method = st.session_state.get("proj_method","UMAP")
        if proj_method == "UMAP" and HAS_UMAP:
            reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
            Z = reducer.fit_transform(Zmat.values.astype(np.float32)); used = "UMAP"
        elif proj_method == "PCA" and HAS_PCA:
            pca = PCA(n_components=2, random_state=42)
            Z = pca.fit_transform(Zmat.values.astype(np.float32)); used = "PCA"
        else:
            st.warning("UMAP/PCA not available.")
            return

        clusters = None
        if HAS_KMEANS:
            try:
                km = KMeans(n_clusters=min(12, len(Z)-1), n_init=10, random_state=42)
                clusters = km.fit_predict(Z)
                st.caption(f"KMeans clustering applied (k={min(12, len(Z)-1)}).")
            except Exception:
                clusters = None

        # Focused county selection (reuse recommender index for dropdown)
        county_picker_heading()
        _, _, weeks = _current_window(nyt, ili)
        _, _, X_df, idx_df = _window_frames(nyt, ili, chr_df, weeks)
        preset = st.session_state.get("preset")
        sel_fips, _ = _select_county(gaz, idx_df, preset)

        d2 = pd.DataFrame(Z, columns=["x","y"])
        d2["fips"] = M["fips"].values
        d2["County"] = M["county_name"].astype(str).values + ", " + M["state_abbr"].astype(str).values
        color_arg = None
        if clusters is not None:
            d2["cluster"] = clusters.astype(int).astype(str)
            color_arg = "cluster"
        d2["is_focus"] = (d2["fips"] == sel_fips)

        order, colors = _cluster_style(d2["cluster"]) if color_arg else ([], {})
        fig_proj2 = px.scatter(
            d2, x="x", y="y", color=color_arg, hover_name="County", hover_data={"fips": True},
            category_orders={"cluster": order} if color_arg else {}, color_discrete_map=colors,
            color_discrete_sequence=_CLUSTER_COLORS,
            title=f"{used} projection of Gazetteer features; closer points ≈ more similar.",
            height=DEFAULT_HEIGHT
        )
        fig_proj2.update_traces(marker=dict(size=5, opacity=.65))
        _projection_style(fig_proj2, used)
        foc = d2[d2["is_focus"]]
        if not foc.empty:
            fig_proj2.add_trace(go.Scatter(
                x=foc["x"], y=foc["y"], mode="markers",
                marker=dict(size=15, symbol="circle-open", line=dict(width=3, color="#D62728"), color="#D62728"),
                name="Focused: " + str(foc["County"].iloc[0]),
                text=foc["County"], customdata=foc[["fips"]].to_numpy(),
                hovertemplate="%{text}<br>FIPS: %{customdata[0]}<br>x: %{x:.3f}<br>y: %{y:.3f}<extra></extra>"
            ))
        fig_proj2.update_layout(margin=dict(l=40, r=30, t=60, b=40), legend_title_text="Cluster" if color_arg else "Selection")
        st.plotly_chart(fig_proj2, width="stretch", theme=None)
        fig_download_buttons(fig_proj2, f"projection_gaz_{used.lower()}")
        
        # --- Dynamic legend for clustering page ---
        legend_method = "UMAP" if used.upper() == "UMAP" else "PCA"
        st.markdown(
            f"""
            <div style='font-size:0.92rem; color:gray; background-color:#f8f9fa;
                    border:1px solid #e0e0e0; padding:10px 12px; border-radius:8px;'>
            <b>Legend:</b><br>
            Each color represents a <b>KMeans cluster</b> of counties with similar geographic (Gazetteer) features
            such as land area, water area, latitude, and longitude.<br>
            <span style='color:red;'>○ Focused county</span> — the county you selected from the dropdown.<br><br>
            <b>Note:</b> The two labeled projection axes represent <u>abstract similarity dimensions</u> derived from
            the <b>{legend_method}</b> projection of Gazetteer features. They do <u>not</u> correspond to physical map coordinates.<br>
            The cluster layout remains fixed; only the highlighted county changes when you make a new selection.
            </div>
            """,
            unsafe_allow_html=True
        )

    except Exception as ex:
        st.error(f"Clustering failed: {ex}")
        st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Router
# ─────────────────────────────────────────────────────────────────────────────
# RECOVIZ 2.0 research methods. Each group receives its requested total weight,
# divided equally among its retained standardized features.
# Map internal feature prefixes to the four weight categories.
# BEGINNER: def defines a reusable function. Inputs: column. Indented statements form its body;
# return (when present) sends the result back to the caller.
def feature_group(column):
    return ('Cases' if column.startswith('nyt_cases_') else 'Deaths' if column.startswith('nyt_deaths_') else 'ILI' if column.startswith('ili_') else 'Health')


# Allocate each group weight equally across its retained columns, then normalize all active
# column weights to sum to one.
# BEGINNER: def defines a reusable function. Inputs: X, group_weights. Indented statements form
# its body; return (when present) sends the result back to the caller.
def feature_weights(X, group_weights):
    # Label every column with its feature group. For example, all weekly case columns belong to
    # Cases.
    groups = pd.Series([feature_group(c) for c in X.columns], index=X.columns)
    # Dividing by group size prevents a group with many weekly columns from automatically
    # dominating.
    # Count how many retained features belong to each group, so a group with more weeks does not
    # automatically receive more total weight.
    counts = groups.value_counts()
    # Split each group weight equally among its columns. get(g, 0) assigns zero when a group was
    # not given a weight.
    weights = np.array([group_weights.get(g, 0)/counts[g] for g in groups], dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError('Set at least one available feature group to a positive weight.')
    # Normalize feature weights to sum to one. Multiplying every input group weight by the same
    # positive factor does not change the result.
    return weights / weights.sum()


# Return both county distances and per-feature terms. Euclidean terms sum to squared distance;
# Manhattan and cosine terms sum to distance.
# BEGINNER: def defines a reusable function. Inputs: X, focus, weights, metric. Indented
# statements form its body; return (when present) sends the result back to the caller.
def distance_components(X, focus, weights, metric):
    # a holds all county feature vectors; q holds just the focus county. NumPy broadcasts q across
    # the rows of a.
    a = X.to_numpy(dtype=float); q = X.loc[focus].to_numpy(dtype=float)
    if metric == 'Euclidean':
        # Squared deviations are weighted before summing and taking the square root.
        # For Euclidean distance each feature contributes its weight times the squared difference.
        # Summing the terms and taking the square root gives the distance.
        parts = (a-q)**2 * weights
        distance = np.sqrt(parts.sum(axis=1))
    elif metric == 'Manhattan':
        # Manhattan contributions use absolute deviations.
        # Manhattan distance sums weighted absolute differences instead of squared differences.
        parts = np.abs(a-q) * weights
        distance = parts.sum(axis=1)
    elif metric == 'Cosine':
        # Square-root weighting produces the weighted cosine geometry.
        # Apply the square roots of the weights to both vectors before calculating cosine
        # distance, so their dot products use the intended weights.
        a = a*np.sqrt(weights); q = q*np.sqrt(weights)
        norm = np.linalg.norm(a, axis=1); qnorm = np.linalg.norm(q)
        # Cosine is undefined for zero vectors; exclude these candidates.
        if qnorm == 0:
            raise ValueError('Cosine distance undefined for a zero focus vector.')
        # Replace zero candidate vector norms with NaN to avoid dividing by zero. Such candidates
        # will not be ranked.
        safe = np.where(norm > 0, norm, np.nan)
        # Half the squared difference between unit vectors equals cosine distance when
        # summed.
        # For unit vectors, half the sum of squared differences equals one minus cosine
        # similarity. These terms are additive contributions to cosine distance.
        parts = .5*(a/safe[:, None] - q/qnorm)**2
        distance = parts.sum(axis=1)
    else:
        raise ValueError('Unknown metric')
    # Attach county and feature labels to the numerical results so subsequent lookups use FIPS and
    # feature names rather than row positions.
    return pd.Series(distance,index=X.index), pd.DataFrame(parts,index=X.index,columns=X.columns)


# Exclude the focus and undefined distances, sort ascending with deterministic FIPS tie-
# breaking, and return at most k peers.
# BEGINNER: def defines a reusable function. Inputs: X, focus, k, group_weights, metric. Indented
# statements form its body; return (when present) sends the result back to the caller.
def rank_peers(X, focus, k, group_weights, metric='Euclidean'):
    d, _ = distance_components(X, focus, feature_weights(X, group_weights), metric)
    # Remove self-matches and undefined distances. Sorting FIPS first and then using a stable
    # distance sort gives deterministic tie-breaking.
    d = d.drop(index=focus).dropna().sort_index().sort_values(kind='stable').head(k)
    # zip pairs each county ID with its distance; list makes those pairs reusable by tables and
    # charts.
    return list(zip(d.index, d.astype(float)))


# Collect the current group weights from Streamlit session state.
# BEGINNER: def defines a reusable function. This function takes no explicit arguments. Indented
# statements form its body; return (when present) sends the result back to the caller.
def ui_weights():
    return {g: st.session_state.get('weight_'+g,50) for g in ['Cases','Deaths','ILI','Health']}


# Adapt sidebar metric and group weight choices to the reusable ranking function.
# BEGINNER: def defines a reusable function. Inputs: X, focus, k. Indented statements form its
# body; return (when present) sends the result back to the caller.
def weighted_ui_peers(X, focus, k):
    return rank_peers(X,focus,k,ui_weights(),st.session_state.get('metric_v2','Euclidean'))


# Download the original analytical DataFrame without presentation-only labels or indices.
# BEGINNER: def defines a reusable function. Inputs: df, name. Indented statements form its body;
# return (when present) sends the result back to the caller.
def csv_export(df, name):
    st.download_button('Download '+name+' (CSV)', df.to_csv(index=False), name+'.csv', 'text/csv', key=_unique_key('v2csv',name), on_click='ignore')


# Show the selected peer distance and additive contributions by group and feature; contributions
# are descriptive, not causal.
# BEGINNER: def defines a reusable function. Inputs: X, focus, peers. Indented statements form its
# body; return (when present) sends the result back to the caller.
def explain_peer_ui(X, focus, peers):
    st.subheader('Why was this county recommended?')
    peer = st.selectbox('Explain peer (FIPS)', [p[0] for p in peers], key='v2_explain')
    metric = st.session_state.get('metric_v2','Euclidean')
    d, parts = distance_components(X,focus,feature_weights(X,ui_weights()),metric)
    # Retrieve only the selected peer's feature contributions. Larger contributions indicate
    # larger weighted differences, not causes of disease.
    v = parts.loc[peer]
    group = v.groupby([feature_group(c) for c in v.index]).sum().rename_axis('group').reset_index(name='contribution')
    st.metric('Feature-space distance', f'{d.loc[peer]:.4f}')
    st.caption('Lower is closer. Contributions sum to squared Euclidean distance, Manhattan distance, or cosine distance, respectively. They are differences, not causal explanations or probabilities.')
    st.plotly_chart(px.bar(group,x='group',y='contribution'), width='stretch', theme=None)
    detail = pd.DataFrame({'feature':v.index,'focus_z':X.loc[focus].values,'peer_z':X.loc[peer].values,'contribution':v.values}).sort_values('contribution',ascending=False)
    guided_table(detail, 'feature_explanation', width='stretch'); csv_export(detail,'feature_explanation')


# Share the same data-window and county-selection pipeline between temporal, robustness and
# evaluation pages.
# BEGINNER: def defines a reusable function. This function takes no explicit arguments. Indented
# statements form its body; return (when present) sends the result back to the caller.
def research_context():
    gaz, chr_df, ili, nyt = _load_all()
    _, _, weeks = _current_window(nyt,ili)
    nyt_w, _, X, idx = _window_frames(nyt,ili,chr_df,weeks)
    focus, _ = _select_county(gaz,idx,st.session_state.get('preset'))
    st.caption(f'{weeks[0].date()} to {weeks[-1].date()} | {len(X)} eligible counties | {X.shape[1]} standardized features')
    return gaz, nyt_w, X, focus, weeks


# Constrained dynamic programming: match only points within the index radius and take the square
# root of minimum accumulated squared cost.
# BEGINNER: def defines a reusable function. Inputs: a, b, radius. Indented statements form its
# body; return (when present) sends the result back to the caller.
def dtw_distance(a, b, radius):
    """Constrained DTW with squared local cost and square-root total cost."""
    # Convert both trajectories to numeric arrays. DTW compares ordered weekly values, not
    # geographic coordinates.
    a=np.asarray(a,float); b=np.asarray(b,float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return float('inf')
    # Store only the previous DP row to avoid retaining the entire cost matrix.
    # The dynamic programming row starts with zero cost at the origin and infinity elsewhere
    # (unreachable paths).
    prev=np.full(len(b)+1,np.inf); prev[0]=0
    # Iterate through observations of the first series. The extra array element represents an
    # empty prefix before the first observation.
    for i in range(1,len(a)+1):
        cur=np.full(len(b)+1,np.inf)
        # The radius limits the warping path to a band around the diagonal.
        for j in range(max(1,i-radius),min(len(b),i+radius)+1):
            # Choose the cheapest predecessor: vertical, horizontal or diagonal.
            # Add the squared difference for this pair of weeks to the cheapest allowed preceding
            # path. Python array indices start at zero.
            cur[j]=(a[i-1]-b[j-1])**2+min(prev[j],cur[j-1],prev[j-1])
        prev=cur
    # The final cell is the cheapest complete alignment cost. Take its square root and return a
    # normal Python float.
    return float(np.sqrt(prev[-1]))


# Translate internal outcome keys into friendly UI labels; retain keys for computations.
# BEGINNER: def defines a reusable function. Inputs: outcome. Indented statements form its body;
# return (when present) sends the result back to the caller.
def temporal_outcome_label(outcome):
    """Display friendly labels while preserving machine-readable outcome keys."""
    return {'cases': 'COVID-19 Cases', 'deaths': 'COVID-19 Deaths'}.get(outcome, str(outcome))


# Use complete observed trajectories, optionally within-county z-score, and rank candidates by
# constrained DTW.
# BEGINNER: This is a page-rendering function, called by the router when its section is selected.
# It reads the current settings, creates widgets and sends results to the browser. Defining it
# does not immediately run its body.
def plot_temporal_trajectories(wide, focus, peers, gaz, outcome, shape, percap):
    """Plot observed calendar-week trajectories; DTW is used for ranking, not warping the displayed dates."""
    ids = [focus] + list(peers)
    names = _county_labels(gaz, ids)
    outcome_label = temporal_outcome_label(outcome)
    unit = 'Within-county z-score (unitless)' if shape else (
        f'Weekly {outcome} per 100,000 residents' if percap else f'Weekly reported {outcome} (count)')
    mode = 'Shape-only comparison' if shape else ('Population-normalized comparison' if percap else 'Reported counts')
    fig = go.Figure()
    palette = list(dict.fromkeys(_CLUSTER_COLORS + list(px.colors.qualitative.Dark24)))
    # Reserve red for the focus and draw it last, above the peers.
    for i in list(range(1, len(ids))) + [0]:
        fid = ids[i]
        is_focus = i == 0
        label = f'{names[i]} ({fid})'
        fig.add_trace(go.Scatter(x=wide.columns, y=wide.loc[fid].values, mode='lines',
            name=('Focus: ' if is_focus else '') + label, legendrank=i,
            line=dict(color='#D62728' if is_focus else palette[(i-1)%len(palette)],
                      width=4 if is_focus else 2, dash='solid'),
            opacity=1 if is_focus else 0.8,
            hovertemplate=label + '<br>Week ending: %{x|%b %d, %Y}<br>' + unit + ': %{y:.3f}<extra></extra>'))
    fig.update_layout(template='plotly_white', title=dict(text=f'Weekly {outcome_label}: Focus County and Temporal Peers<br><sup>{mode}</sup>'),
        xaxis_title='Week ending (Sunday)', yaxis_title=unit, legend_title_text='County (FIPS)',
        height=560, margin=dict(l=80,r=30,t=90,b=70), hovermode='closest',
        paper_bgcolor='white', plot_bgcolor='white', font=dict(color='#263746'))
    fig.update_xaxes(showgrid=True, gridcolor='#E6E6E6', automargin=True, tickformat='%b %d, %Y')
    fig.update_yaxes(showgrid=True, gridcolor='#E6E6E6', automargin=True, zeroline=False)
    return fig


def page_temporal():
    page_header('Temporal Explorer')
    try:
        gaz, nyt, X, focus, weeks = research_context()
        col=option_with_info('Select Health Outcome', st.selectbox,
            '**COVID-19 Cases:** Weekly reported COVID-19 cases, not all infections.  \n'
            '**COVID-19 Deaths:** Weekly reported COVID-19 deaths.  \n'
            'DTW compares the selected outcome across counties. Values are weekly counts, '
            'or counts per 100,000 residents when population normalization is enabled. '
            'Shape-only mode further standardizes each county trajectory. '
            'Only outcomes with available observations are offered.',
            options=available_outcomes(nyt), format_func=temporal_outcome_label, key='temporal_outcome')
        radius=option_with_info('Maximum alignment shift (weeks)', st.slider,
            'Limits how far apart two weekly observations may be matched by Dynamic Time Warping (DTW). '
            'Zero compares the same calendar weeks; two permits matching observations up to two weeks apart. '
            'Larger limits allow more timing differences but may align distinct epidemic waves.',
            min_value=0, max_value=8, value=2, key='temporal_shift')
        shape=option_with_info('Compare shape only (within-county z-score)', st.checkbox,
            'Enabled: standardizes each county using its own mean and standard deviation, '
            'so matching emphasizes trajectory shape rather than absolute magnitude. Constant trajectories '
            'are excluded. Disabled: compares the weekly counts or population-normalized rates directly.',
            value=True, key='temporal_shape')
        # Unlike the standard recommendation matrix, DTW uses complete observations without
        # median imputation.
        # Unlike recommendation features, temporal matching requires all requested weekly
        # observations to be present. dropna removes incomplete trajectories.
        wide=nyt.pivot(index='FIPS',columns='week_end',values=col).reindex(columns=weeks).dropna()
        if focus not in wide.index:
            st.warning('Focus county lacks a complete observed trajectory for this window.'); return
        if shape:
            # Constant trajectories have undefined shape z-scores and are excluded.
            # Exclude trajectories with no variation before shape-only standardization, because a
            # constant series cannot be divided by its standard deviation.
            varying=wide.std(axis=1,ddof=0)>0
            wide=wide.loc[varying]
            if focus not in wide.index:
                st.warning('Focus trajectory is constant. Disable shape-only mode.'); return
            # axis=1 calculates each county's own mean and standard deviation; axis=0 aligns those
            # row statistics for subtraction and division. This compares shape rather than
            # magnitude.
            wide=wide.sub(wide.mean(axis=1),axis=0).div(wide.std(axis=1,ddof=0),axis=0)
        st.caption('Complete observed trajectories only. DTW permits limited shifts, not forecasting or causal inference.')
        # Hash the actual analysis inputs so results cannot survive a changed configuration.
        k = st.session_state.get('k_neighbors', 10)
        signature = hashlib.sha256(pd.util.hash_pandas_object(wide, index=True).values.tobytes() +
            repr((tuple(wide.columns), focus, col, radius, shape, k, st.session_state.get('percap', False))).encode()).hexdigest()
        if option_with_info('Run temporal matching', st.button,
            'Ranks counties with complete observed trajectories by constrained DTW distance for the chosen outcome. '
            'Lower distances indicate closer matches under the selected settings. Results are exploratory, '
            'not predictions or evidence of causality.', key='temporal_run'):
            q=wide.loc[focus].values
            d=pd.Series({fid:dtw_distance(q,row.values,radius) for fid,row in wide.iterrows() if fid!=focus},dtype=float).sort_index().sort_values(kind='stable').head(st.session_state.get('k_neighbors',10))
            st.session_state['temporal_result_v213'] = (signature, d)
        saved = st.session_state.get('temporal_result_v213')
        if saved is not None and saved[0] == signature:
            d = saved[1]
            result=d.rename_axis('FIPS').reset_index(name='DTW distance').merge(gaz[['GEOID','NAME','USPS']],left_on='FIPS',right_on='GEOID').drop(columns='GEOID')
            guided_table(result, 'temporal_peers'); csv_export(result,'temporal_peers')
            fig = plot_temporal_trajectories(wide, focus, d.index.tolist(), gaz, col, shape, bool(st.session_state.get('percap', False)))
            st.plotly_chart(fig, width='stretch', theme=None)
            fig_download_buttons(fig, f'temporal_{col}_{focus}')
            st.caption('Lines show the original calendar weeks, not DTW-warped dates.')
        elif saved is not None:
            st.session_state.pop('temporal_result_v213', None)
    except Exception as e:
        st.error(str(e))


# Compute set Jaccard intersection divided by union; empty unions are undefined.
# BEGINNER: def defines a reusable function. Inputs: a, b. Indented statements form its body;
# return (when present) sends the result back to the caller.
def overlap(a,b):
    # Convert ranked lists to sets, which discard ordering and duplicates. & is intersection and |
    # is union.
    a,b=set(a),set(b)
    # Jaccard = number of shared peers divided by number of unique peers across both lists.
    # Identical membership gives 1; ordering may still differ.
    return len(a&b)/len(a|b) if a|b else np.nan


# Compare ordered peer lists with a fixed baseline and calculate membership, exact-rank
# agreement and per-peer retention.
# BEGINNER: def defines a reusable function. Inputs: baseline, scenarios. Indented statements form
# its body; return (when present) sends the result back to the caller.
def summarize_scenarios(baseline, scenarios):
    """Compare ordered top-k lists against a fixed baseline; exclude no scenario silently."""
    if not baseline or not scenarios:
        raise ValueError('At least one baseline peer and one valid scenario are required.')
    # Initialize a retention counter at zero for every baseline peer.
    counts = dict.fromkeys(baseline, 0); rows = []
    for metadata, ids in scenarios:
        ids = list(ids)
        # Track exact positions separately from set membership; absent peers count as rank
        # disagreements.
        # enumerate provides each peer and its zero-based rank. Store positions so exact rank
        # agreement can be checked separately from membership.
        positions = {f: i for i, f in enumerate(ids)}
        common = set(baseline) & set(ids)
        rows.append({**metadata, 'trial': len(rows)+1, 'Jaccard': overlap(baseline, ids),
                     'retention': len(common)/len(baseline),
                     'rank_agreement': sum(positions.get(f, -1)==i for i,f in enumerate(baseline))/len(baseline),
                     'peer_ids': ','.join(ids)})
        for f in counts: counts[f] += f in common
    n = len(rows)
    return pd.DataFrame(rows), pd.DataFrame({'FIPS':list(counts), 'retention_frequency':[v/n for v in counts.values()],
                                             'retained_trials':list(counts.values()), 'total_trials':n})


# Generate reproducible independent multiplicative weight perturbations with a seeded random
# generator.
# BEGINNER: def defines a reusable function. Inputs: X, focus, k, weights, metric, n, seed,
# perturbation. Indented statements form its body; return (when present) sends the result back to
# the caller.
def robustness_trials(X,focus,k,weights,metric,n=50,seed=42,perturbation=.25):
    if n < 1 or not 0 <= perturbation < 1:
        raise ValueError('Invalid trial count or perturbation range.')
    # Create a seeded random-number generator. Reusing the seed and inputs reproduces the same
    # perturbations.
    rng=np.random.default_rng(seed)
    baseline=[f for f,_ in rank_peers(X,focus,k,weights,metric)]
    scenarios=[]
    for i in range(n):
        # Multiply each group weight independently by a random factor in the specified interval. A
        # zero baseline weight stays zero.
        w={g:v*float(rng.uniform(1-perturbation,1+perturbation)) for g,v in weights.items()}
        ids=[f for f,_ in rank_peers(X,focus,k,w,metric)]
        scenarios.append(({'scenario':'Weight perturbation','metric':metric,'perturbation_pct':perturbation*100,**w},ids))
    return summarize_scenarios(baseline,scenarios)


# Rebuild earlier windows, then restrict all matrices to common eligible counties and available
# feature groups.
# BEGINNER: def defines a reusable function. Inputs: X, focus, weeks, shifts. Indented statements
# form its body; return (when present) sends the result back to the caller.
def time_sensitivity_matrices(X, focus, weeks, shifts):
    """Earlier windows, common eligible cohort and common available feature groups."""
    _, chr_df, ili, nyt = _load_all()
    matrices = [('Baseline', X, weeks)]
    earliest = nyt['week_end'].min()
    for shift in shifts:
        window = weeks - pd.Timedelta(weeks=shift)
        if window[0] < earliest:
            raise ValueError(f'Cannot shift {shift} weeks: window precedes available COVID-19 data.')
        _, _, matrix, _ = _window_frames(nyt, ili, chr_df, window)
        matrices.append((f'{shift} weeks earlier', matrix, window))
    # Each window has already been standardized independently. Intersect cohorts and groups
    # afterward.
    cohort = X.index
    groups = set(feature_group(c) for c in X.columns)
    for _, matrix, _ in matrices:
        # Keep only counties eligible in both the original and shifted time windows so comparisons
        # use a common candidate population.
        cohort = cohort.intersection(matrix.index)
        # Intersect available feature groups across windows. Each window has already been
        # standardized separately.
        groups &= set(feature_group(c) for c in matrix.columns)
    if focus not in cohort or len(cohort)<2:
        raise ValueError('Focus county or sufficient peers unavailable in the common eligible cohort.')
    return [(label, matrix.loc[cohort, [c for c in matrix if feature_group(c) in groups]], window)
            for label,matrix,window in matrices]


# Run weight, metric, time or combined separate scenarios, cache results by configuration and
# export summaries and detailed results.
# BEGINNER: This is a page-rendering function, called by the router when its section is selected.
# It reads the current settings, creates widgets and sends results to the browser. Defining it
# does not immediately run its body.
def robustness_figures(chart, trials, focus_label, mode):
    """Presentation only: preserve retention statistics and count each Jaccard trial once."""
    subtitle = f"{focus_label} | {mode} | {len(trials)} valid scenarios"
    fig = go.Figure(go.Bar(x=chart.percent, y=chart.county, orientation='h',
        name='Baseline peer retention', marker_color='#0072B2',
        text=chart.percent.map(lambda v: f'{v:.1f}%'), textposition='auto',
        customdata=chart[['FIPS','retained_trials','total_trials']].to_numpy(),
        hovertemplate='%{y}<br>FIPS: %{customdata[0]}<br>Retention: %{x:.1f}%<br>Retained: %{customdata[1]} / %{customdata[2]} scenarios<extra></extra>'))
    fig.update_layout(title=dict(text='Peer Retention Across Sensitivity Scenarios<br><sup>'+subtitle+'</sup>'),
        template='plotly_white', showlegend=True, height=max(480,35*len(chart)+170),
        xaxis=dict(title='Peer retention (%)',range=[0,105],ticksuffix='%',tickvals=[0,20,40,60,80,100]),
        yaxis=dict(title='Recommended peer county',autorange='reversed',automargin=True),
        legend=dict(orientation='h',y=-0.18),margin=dict(l=15,r=25,t=85,b=90))
    # Fixed 0.05-wide bins, with exact agreement in its own category.
    values = trials.Jaccard.to_numpy(dtype=float)
    edges = np.linspace(0,1,21)
    counts, _ = np.histogram(values[values < 1], bins=edges)
    exact = int(np.sum(values == 1))
    labels = [f'[{a:.2f}, {b:.2f})' for a,b in zip(edges[:-1],edges[1:])] + ['1.00 (exact)']
    hist = go.Figure()
    hist.add_bar(x=labels[:-1],y=counts,name='Partial agreement (Jaccard < 1)',marker_color='#0072B2',hovertemplate='%{x}<br>Scenarios: %{y}<extra></extra>')
    hist.add_bar(x=[labels[-1]],y=[exact],name='Perfect membership agreement',marker_color='#009E73',hovertemplate='Jaccard = 1<br>Scenarios: %{y}<extra></extra>')
    hist.update_layout(title=dict(text='Distribution of Jaccard Similarity Across Sensitivity Scenarios<br><sup>'+subtitle+'</sup>'),
        template='plotly_white',showlegend=True,barmode='overlay',height=520,
        xaxis=dict(title='Jaccard similarity (0 to 1)',categoryorder='array',categoryarray=labels,tickangle=-55,automargin=True),
        yaxis=dict(title='Number of sensitivity scenarios',rangemode='tozero',dtick=1 if len(trials)<10 else None),
        legend=dict(orientation='h',y=-0.40),margin=dict(t=85,b=160))
    return fig, hist


def page_robustness():
    page_header('Robustness Analysis')
    try:
        gaz,_,X,focus,weeks=research_context()
        weights=ui_weights(); metric=st.session_state.get('metric_v2','Euclidean'); k=st.session_state.get('k_neighbors',10)
        mode=st.radio('Sensitivity method',['Feature weights','Distance metric','Time window','Combined'],horizontal=True,
                      help='Combined compares separate weight, metric and time scenarios against one baseline, not simultaneous perturbations.')
        do_weights=mode in ('Feature weights','Combined'); do_time=mode in ('Time window','Combined'); do_metric=mode in ('Distance metric','Combined')
        n=50; pct=25; shifts=[]
        if do_weights:
            n=st.slider('Weight perturbation trials',10,200,50,10)
            pct=st.select_slider('Maximum relative weight variation (%)',options=[10,25,50,75],value=25)
            st.caption(f'Independent uniform weight multipliers from {1-pct/100:.2f} to {1+pct/100:.2f}; random seed 42.')
        # Compare earlier equal-length windows using the restricted common cohort.
        if do_time:
            shifts=st.multiselect('Earlier observation windows (weeks)',[4,8,12,26],default=[4,8,12])
            st.caption('Same window length, common eligible counties and available feature groups. Each window is standardized using its own eligible cohort before restriction. This tests time sensitivity including changes in feature distributions.')
        st.caption('Jaccard measures peer membership; exact rank agreement measures ordering. Neither establishes recommendation accuracy.')
        # Include the analytical inputs in the cache signature so changed settings do not
        # display stale results.
        # Build a cache signature from settings and a hash of the feature matrix. Matching
        # signatures allow results to be displayed across reruns without showing stale
        # experiments.
        signature = (focus, tuple(weeks), mode, n, pct, tuple(shifts), metric, k, tuple(weights.items()),
                     tuple(X.columns), hashlib.sha256(pd.util.hash_pandas_object(X,index=True).values.tobytes()).hexdigest(),
                     st.session_state.get('percap',False),st.session_state.get('coverage',.6),st.session_state.get('trust_optional',False))
        if st.button('Run robustness analysis'):
            st.session_state.pop('robustness_v207_result',None)
            matrices=time_sensitivity_matrices(X,focus,weeks,shifts) if do_time and shifts else [('Baseline',X,weeks)]
            base=matrices[0][1]
            active={feature_group(c) for c,w in zip(base.columns,feature_weights(base,weights)) if w>0}
            baseline=[f for f,_ in rank_peers(base,focus,k,weights,metric)]
            scenarios=[]
            if do_weights:
                # With only one positive group, normalized relative weights cannot change.
                # With one active weight group, normalization cancels every common weight change.
                # Skip this uninformative experiment rather than report artificial robustness.
                if len(active)<2:
                    st.warning('Weight sensitivity is uninformative with fewer than two positively weighted feature groups; weight trials skipped.')
                else:
                    # Create a seeded random-number generator. Reusing the seed and inputs
                    # reproduces the same perturbations.
                    rng=np.random.default_rng(42)
                    for _ in range(n):
                        # Multiply each group weight independently by a random factor in the
                        # specified interval. A zero baseline weight stays zero.
                        w={g:v*float(rng.uniform(1-pct/100,1+pct/100)) for g,v in weights.items()}
                        ids=[f for f,_ in rank_peers(base,focus,k,w,metric)]
                        scenarios.append(({'scenario':'Weight perturbation','metric':metric,'perturbation_pct':pct,**w},ids))
            # Compare alternative metrics without changing the baseline cohort or group
            # weights.
            if do_metric:
                for alternative in ['Euclidean','Manhattan','Cosine']:
                    if alternative==metric: continue
                    try:
                        ids=[f for f,_ in rank_peers(base,focus,k,weights,alternative)]
                    except ValueError as exc:
                        st.warning(f'{alternative} excluded: {exc}'); continue
                    scenarios.append(({'scenario':'Distance metric','metric':alternative,**weights},ids))
            if do_time:
                for label,matrix,window in matrices[1:]:
                    ids=[f for f,_ in rank_peers(matrix,focus,k,weights,metric)]
                    scenarios.append(({'scenario':label,'metric':metric,'start':str(window[0].date()),'end':str(window[-1].date()),**weights},ids))
            if not scenarios:
                st.info('No informative scenarios selected. Change the sensitivity method or enable additional feature groups.'); return
            for meta, _ in scenarios:
                meta.setdefault('start',str(weeks[0].date())); meta.setdefault('end',str(weeks[-1].date()))
            trials,peers=summarize_scenarios(baseline,scenarios)
            st.session_state['robustness_v207_result']=(signature,trials,peers,len(base),baseline,active)
        cached=st.session_state.get('robustness_v207_result')
        if cached is not None and cached[0]==signature:
            _,trials,peers,cohort_size,baseline,active=cached
            st.caption(f'Baseline: {cohort_size:,} eligible counties, {len(baseline)} peers; {len(trials)} valid scenarios. Active groups: {", ".join(sorted(active))}.')
            cols=st.columns(4)
            for col,label,value in zip(cols,['Mean Jaccard overlap','Minimum Jaccard','Maximum Jaccard','Jaccard SD (population)'],[trials.Jaccard.mean(),trials.Jaccard.min(),trials.Jaccard.max(),trials.Jaccard.std(ddof=0)]):
                col.metric(label,f'{value:.3f}')
            st.metric('Mean exact rank agreement',f'{trials.rank_agreement.mean():.3f}',help='Fraction of baseline peers occupying the identical rank, averaged across scenarios.')
            with st.expander('ℹ️ How to interpret robustness results'):
                st.write('Jaccard ranges from 0 (no shared peers) to 1 (identical membership). Exact rank agreement can be lower even when Jaccard is 1. Standard deviation describes variation across the tested scenarios, not statistical uncertainty.')
                if mode=='Combined': st.write('Combined summary pools separate scenario types. Weight trials may dominate the mean; inspect the individual scenarios as well.')
            # Attach readable county names and state abbreviations to retention statistics using
            # the geographic identifier.
            named=peers.merge(gaz[['GEOID','NAME','USPS']],left_on='FIPS',right_on='GEOID',how='left').drop(columns='GEOID')
            named=named[['FIPS','NAME','USPS','retained_trials','total_trials','retention_frequency']]
            always=int((peers.retention_frequency==1).sum())
            least=named.loc[named.retention_frequency.idxmin()]
            st.write(f'{always} of {len(peers)} baseline peers were retained in every valid scenario. Lowest retention: {least.NAME}, {least.USPS} ({least.retention_frequency:.0%}). Results apply only to the tested settings.')
            guided_table(named,'peer_retention',width='stretch')
            chart=named.assign(county=named.NAME+' ('+named.USPS+')', percent=named.retention_frequency*100)
            fig, hist = robustness_figures(chart, trials, _county_labels(gaz, [focus])[0], mode)
            st.plotly_chart(fig,width='stretch', theme=None); fig_download_buttons(fig,'robustness_retention')
            st.caption('100% retention means a baseline peer appeared in every valid sensitivity scenario. It does not establish recommendation accuracy.')
            st.plotly_chart(hist,width='stretch', theme=None); fig_download_buttons(hist,'robustness_jaccard')
            st.caption('Jaccard similarity of 1 means identical peer membership; ordering may still differ. Exact values of 1 are shown separately from partial agreement.')
            guided_table(trials,'robustness_trials',width='stretch')
            csv_export(trials,'robustness_trials'); csv_export(named,'peer_retention')
            csv_export(pd.DataFrame([{'focus':focus,'start':str(weeks[0].date()),'end':str(weeks[-1].date()),'counties':cohort_size,'metric':metric,'k':k,'weights':str(weights),'peer_ids':','.join(baseline),'seed':42,'per_100k':st.session_state.get('percap',False),'coverage':st.session_state.get('coverage',.6),'active_groups':','.join(sorted(active))}]),'robustness_baseline')
    except Exception as e: st.error(str(e))


# Generate four internal evaluation tables. Weighted original feature space is distinct from the
# geographic Clustering page.
# BEGINNER: This is a page-rendering function, called by the router when its section is selected.
# It reads the current settings, creates widgets and sends results to the browser. Defining it
# does not immediately run its body.
def page_evaluation():
    page_header('Research & Evaluation')
    try:
        import time, json
        from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
        from sklearn.manifold import trustworthiness
        _,nyt,X,focus,weeks=research_context()
        k=st.session_state.get('k_neighbors',10); w=ui_weights()
        st.caption('Exploratory internal validation, not external recommendation accuracy. Clustering uses weighted original feature space.')
        if st.button('Generate evaluation tables'):
            meta=pd.DataFrame([{'focus':focus,'start':str(weeks[0].date()),'end':str(weeks[-1].date()),'counties':len(X),'features':X.shape[1],'outcomes':','.join(available_outcomes(nyt)),'observed_rows':len(nyt),'per_100k':st.session_state.get('percap',False),'coverage':st.session_state.get('coverage',.6),'weights':json.dumps(w),'k':k,'optional_data_acknowledged':st.session_state.get('trust_optional',False)}])
            rows=[]; base=[f for f,_ in rank_peers(X,focus,k,w)]
            for metric in ['Euclidean','Manhattan','Cosine']:
                try:
                    t=time.perf_counter(); ids=[f for f,_ in rank_peers(X,focus,k,w,metric)]
                    rows.append({'metric':metric,'Jaccard_vs_Euclidean':overlap(base,ids),'seconds':time.perf_counter()-t})
                except ValueError: rows.append({'metric':metric,'Jaccard_vs_Euclidean':np.nan,'seconds':np.nan})
            # Square-root weighting makes Euclidean geometry correspond to the weighted
            # squared-distance metric.
            # Scale feature columns by square-root weights so ordinary Euclidean distances in this
            # array equal the intended weighted Euclidean distances.
            a=X.to_numpy()*np.sqrt(feature_weights(X,w)); clusters=[]; projections=[]
            if len(X)>3 and a.shape[1]>=2:
                for name in ['PCA','UMAP']:
                    if name=='UMAP' and not HAS_UMAP: continue
                    t=time.perf_counter()
                    z=PCA(n_components=2).fit_transform(a) if name=='PCA' else umap.UMAP(n_neighbors=min(15,len(a)-1),random_state=42).fit_transform(a)
                    projections.append({'method':name,'trustworthiness':trustworthiness(a,z,n_neighbors=min(5,(len(a)-1)//2)), 'seconds':time.perf_counter()-t})
                algorithms={'KMeans':KMeans(n_clusters=min(12,len(a)-1),n_init=10,random_state=42)}
                if HAS_HDBSCAN: algorithms['HDBSCAN']=hdbscan.HDBSCAN(min_cluster_size=min(25,max(2,len(a)//3)))
                # Run each clustering model on the same weighted original feature matrix. HDBSCAN
                # labels noise as -1; exclude noise from internal cluster-quality scores.
                for name,model in algorithms.items():
                    t=time.perf_counter(); labels=model.fit_predict(a); valid=labels!=-1; distinct=len(set(labels[valid])); row={'method':name,'clusters':distinct,'noise_fraction':float((~valid).mean()),'seconds':time.perf_counter()-t}
                    # Internal clustering scores require multiple non-noise clusters and
                    # enough observations.
                    # Internal clustering scores need more than one cluster and fewer clusters
                    # than valid observations. Otherwise leave the scores unavailable.
                    if 1<distinct<valid.sum():
                        row.update(silhouette=silhouette_score(a[valid],labels[valid]),davies_bouldin=davies_bouldin_score(a[valid],labels[valid]),calinski_harabasz=calinski_harabasz_score(a[valid],labels[valid]))
                    clusters.append(row)
            for name,df in [('table1_dataset',meta),('table2_metrics',pd.DataFrame(rows)),('table3_clusters',pd.DataFrame(clusters)),('table4_projection',pd.DataFrame(projections))]:
                guided_table(df, name); csv_export(df,name)
    except Exception as e: st.error(str(e))

# The page router is the final part of the script. All page functions must have been defined
# before the router calls them.
# Each workspace dispatches exactly one original view. Radio controls are lazy:
# unlike ordinary tabs, inactive analyses are not executed during a rerun.
NAV_OPTIONS = list(WORKSPACE_PAGES)
current = st.session_state.get("nav_section", "Overview")
app_branding()
if current == "County Explorer":
    st.subheader("County Explorer")
    current = st.radio("Choose an analysis", WORKSPACE_PAGES[current], horizontal=True,
                       key="county_explorer_view")
elif current == "Research & Evaluation":
    st.subheader("Research & Evaluation")
    view = st.radio("Choose an analysis", ["Robustness Analysis", "Evaluation Tables"],
                    horizontal=True, key="research_evaluation_view")
    current = "Research & Evaluation" if view == "Evaluation Tables" else view
# Separate widget identities for the views within a shared workspace.
st.session_state["active_analysis"] = current
pages = {
    "Overview": page_overview,
    "Peer Finder": page_peer_finder,
    "2D Explorer": page_2d_explorer,
    "Clustering": page_clustering,
    "Temporal Explorer": page_temporal,
    "Robustness Analysis": page_robustness,
    "Research & Evaluation": page_evaluation,
}
pages[current]()
