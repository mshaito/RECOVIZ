# RECOVIZ 2.1.0

**Explainable Public Health Visual Analytics**  
Documentation edition of the stable application, November 2026.

RECOVIZ is an interactive Streamlit application for comparing U.S. counties using historical COVID-19 cases and deaths, optional community health indicators, and geographic context. It recommends counties with similar weighted feature profiles, explains their differences, compares disease trajectories, and evaluates recommendation sensitivity. It is a research and exploratory analysis tool, not a live surveillance, forecasting, clinical decision, or causal inference system.

## Get started

Use Python 3.12 (recommended deployment target). Extract the complete package, open a terminal in its root, and run:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell alternative: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run recoviz_v2.py
```

Open the local URL displayed by Streamlit. The included data are sufficient for the core application. For Community Cloud, upload the contents to GitHub, keep `data/` intact, select `recoviz_v2.py` as the entrypoint, and select Python 3.12. `packages.txt` requests Chromium for optional static figure export. [Deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app).

## Five workspaces

| Workspace | Purpose |
|---|---|
| Overview | Inspect historical coverage and initial peer ranking. |
| Peer Finder | Rank and explain peers; compare locations and weekly curves. |
| County Explorer | Choose 2D Explorer (recommendation features) or Clustering (geographic attributes). |
| Temporal Explorer | Match complete weekly trajectories using constrained DTW. |
| Research & Evaluation | Choose Robustness Analysis or Evaluation Tables. |

## Quick example

1. Open Overview and review source coverage. Select Dallas County, TX (48113).
2. Set 26 weeks, latest available end week, coverage 0.60, ten peers, Euclidean distance and equal case/death weights. Leave optional health features and per-capita normalization off for this baseline.
3. Open Peer Finder and select the same county. Read the rankings, choose a peer for its feature explanation, and inspect the map and time series.
4. Open Temporal Explorer, select COVID-19 Cases or Deaths, keep the two-week alignment limit and shape-only option, and run matching.
5. Open Research & Evaluation, then Robustness Analysis, choose the same county and feature-weight sensitivity, and run 50 trials at ±25%. Compare membership and exact rank agreement.
6. Open Research & Evaluation, select Evaluation Tables and generate tables and download the CSV files. Record all settings and data hashes.

## Included data

| File | Content | Coverage |
|---|---|---|
| `data/nyt_weekly.csv.gz` | Incident weekly cases and deaths | 348,282 rows; 3,202 IDs; 2020-02-02 to 2022-05-08; 340,174 observed death entries |
| `data/chr_min.csv` | Population and three health indicators | 3,133 rows; CHR 2023 release subset |
| `data/2023_Gaz_counties_national.txt` | Geographic identifiers, area and coordinates | 3,222 rows; 2023 Gazetteer |

These are historical local snapshots, not current incidence data. Actual eligible counts depend on the selected window, matched FIPS, outcome availability, coverage threshold and population normalization. The original supplied ILI file was excluded because its weekly values were replicated across counties. Do not add it back as county-specific evidence. The optional ILI loader is retained for independently verified county-varying data.

## Analytical workflow

Load and validate local sources → match county IDs → select Sunday-ending weeks → optionally normalize per 100,000 → screen coverage → median-impute retained feature gaps → remove all-missing and constant columns → standardize across counties → allocate normalized group weights → rank peers or perform exploratory analysis.

Euclidean, Manhattan and cosine distance are supported. Smaller distances indicate closer profiles under the chosen settings, not physical distance or accuracy. DTW uses complete observations instead of imputed weekly values. Robustness measures stability, not accuracy. The geographic Clustering page, unweighted recommendation-feature 2D Explorer and weighted Research & Evaluation feature space are distinct analytical views.

## Files and further documentation

```text
RECOVIZ/
  recoviz_v2.py          # Fully annotated application
  README.md              # This overview and setup guide
  USER_GUIDE.md          # Step-by-step interface instructions
  DEVELOPER_GUIDE.md     # Code architecture and methods
  DATA_DICTIONARY.md     # Fields, units, provenance and limitations
  REPRODUCIBILITY.md     # Testing and publication checklist
  VALIDATION.txt         # Checks performed on documentation edition
  test_recoviz_v2.py     # Existing regression suite
  requirements.txt      # Python dependency ranges
  packages.txt          # System dependency for optional export
  DATA_SHA256.txt       # Packaged dataset hashes
  data/                 # Three required release datasets
```

## Verify the release

```bash
python -m pip install pytest
python -m py_compile recoviz_v2.py
python -m pytest -q test_recoviz_v2.py
# Linux: sha256sum -c DATA_SHA256.txt
# macOS: shasum -a 256 -c DATA_SHA256.txt
```

The maintainer reported successful operation of release 2.0.8. Release 2.1.0 changes navigation and presentation, not analytical methods. These tests are not a replacement for browser acceptance tests or independent scientific validation. Dependency ranges are not a lockfile. No software license or citation DOI is assumed; establish these before public archiving.

## References and data providers

- [New York Times COVID-19 data](https://github.com/nytimes/covid-19-data)
- [County Health Rankings & Roadmaps](https://www.countyhealthrankings.org/health-data)
- [U.S. Census Gazetteer files](https://www.census.gov/geographies/reference-files/time-series/geo/gazetteer-files.html)
- [Natural Earth terms of use](https://www.naturalearthdata.com/about/terms-of-use/)
- [Streamlit](https://docs.streamlit.io/)
- [Scikit-learn](https://scikit-learn.org/stable/)
- [UMAP](https://umap-learn.readthedocs.io/)
- [HDBSCAN](https://hdbscan.readthedocs.io/)
- [DTW methodology](https://tslearn.readthedocs.io/en/stable/user_guide/dtw.html) (method reference; RECOVIZ implements its own constrained DTW)
- [Plotly static export](https://plotly.com/python/static-image-export/)

## Interface update (2.1.0)
Five sidebar workspaces retain all seven original views. County Explorer contains 2D Explorer and Clustering. Research & Evaluation contains Robustness Analysis and Evaluation Tables. Select one view at a time in the main panel. The original 2.0.8 research results remain the historical baseline.
