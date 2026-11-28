# RECOVIZ 2.1.0 | User guide

## 1. Purpose and navigation

Use RECOVIZ to investigate similar historical public health profiles among U.S. counties. It does not identify a medically optimal county, estimate unreported infections, predict outbreaks or establish causality. Click a navigation button to open a workspace; its highlighted color identifies the active section. Use the information icon next to a section or control to read its instructions. Table guides and header help define the displayed columns. Use the sidebar to control the analysis and reselect your focus county as needed when moving between pages.

## 2. Configure the shared analysis

| Setting | How to use it |
|---|---|
| Number of weeks | 8–78 trailing weeks; default 26. Short windows emphasize recent historical patterns, longer windows summarize a wider period. |
| Align features by | Calendar end date uses the latest included week. Pick explicit end week selects a historical date; the app clamps and aligns it to a Sunday. |
| Optional CHR/ILI | Enable only after checking provenance. Included CHR adds smoking, obesity and diabetes; no ILI data are shipped. |
| Normalize per 100k | Converts weekly case/death counts to rates using the CHR population snapshot. Missing or nonpositive denominators are excluded through coverage screening. |
| Minimum county coverage | Fraction of requested weeks with observations for all available NYT outcomes; default 0.60. Higher thresholds may reduce the cohort. |
| Similarity metric | Euclidean compares squared deviations, Manhattan absolute deviations, cosine vector orientation in weighted standardized space. |
| Group weights | Cases, Deaths, ILI, Health, each 0–100. Defaults 50. Unavailable groups do not contribute; at least one available group must be positive. |
| Number of peers | 3–30; default 10. Fewer may be returned if candidates are insufficient. |
| Projection | UMAP, PCA or None. Controls exploratory visualizations, not the core weighted ranking. |
| HDBSCAN | Optional clustering overlay in 2D Explorer when installed. |
| Case-study presets | Dallas 2021 and NYC early COVID supply preset focus and time window; clear preset before a custom study. |
| Reset app & data | Clears Streamlit data cache and reruns; not a guaranteed reset of all widget state. |

## 3. Overview

Expand Show Instructions / About RECOVIZ. Read the last available observation week; this is historical data, not today's surveillance. Choose a county. Inspect the recommended peers table. County FIPS is a five-digit identifier, State is the USPS abbreviation, and Similarity Distance is dissimilarity under the chosen features and metric. Lower is closer. Download the peer CSV if needed. Display ranks and formatting are presentation-only.

## 4. Peer Finder

Choose a state to filter the focus picker; select Limit peers to this state only if the candidate pool should be in-state. Otherwise peers remain nationwide. Select the focus county. The ranked table displays the best matches. In Why was this county recommended?, select a peer FIPS. The chart groups feature contributions by category; the detailed table gives the feature, focus and peer z-scores, and distance contribution. A z-score of zero is the eligible cohort mean; negative is below and positive above. It is not a percent or a probability. High contributions identify differences that increase distance, not reasons for disease or causal effects. Euclidean contributions sum to squared distance, not distance itself.

Inspect the peer map: colored circles are county centers, the red diamond marks the focus, and the colorbar encodes similarity distance. National view and peer-fit view provide geographic context; the map is a coordinate plot, not an equal-area or county-polygon map. Hover for county details. Zoom, pan and reset using the Plotly toolbar. Inspect weekly time-series overlays to compare disease burden; normalized values are rates if enabled. Consult each chart legend before interpretation.

## 5. County Explorer: 2D Explorer

Select PCA or UMAP and a focus county. The default chart shows the standardized recommendation features in two dimensions; its axes are abstract and not longitude/latitude. Focus view shows nearby feature-space counties (up to 200 neighbors). Optional HDBSCAN clustering identifies groups in the recommendation feature matrix. HDBSCAN noise is not a diagnosed anomaly. Proximity in the projected plot is approximate and may not reproduce the weighted peer ranking. Export the plot if needed.

## 6. County Explorer: Clustering

Select a projection and a county. This workspace analyzes Gazetteer land area, water area, latitude and longitude. K-Means operates on their two-dimensional projection with up to 12 clusters. The selected county is highlighted. Colors identify cluster membership, not an ordinal health score. Do not present these clusters as COVID-19 epidemiological groups; the evaluation workspace uses a different feature space.

## 7. Temporal Explorer

Select the focus and health outcome (COVID-19 Cases or COVID-19 Deaths, when available). The maximum alignment shift is 0–8 weeks, default 2. Zero matches the same calendar week; increasing the limit allows timing differences and may align unrelated waves. Compare shape only (default enabled) standardizes each complete county trajectory by its own mean and standard deviation, excluding constant trajectories. Disable it to compare actual weekly counts or rates. Only complete observed trajectories are used; a county eligible for standard peer ranking may be unavailable here. Click Run temporal matching. Lower DTW distance means a closer trajectory under the selected configuration. The line chart shows the selected trajectories in their original calendar order (not the warped alignment path). Download temporal peers. Do not compare distances from different outcome/scale/shift settings as if they were interchangeable.

## 8. Research & Evaluation: Robustness Analysis

Choose the focus county and sensitivity method. Feature weight sensitivity multiplies group weights by seeded random factors; choose 10, 25, 50 or 75 percent variation and the number of trials (10–200). At least two positive available groups are needed. Distance metric sensitivity compares other metrics. Time-window sensitivity compares earlier windows of the same length and uses common eligible counties and common available groups. Combined pools separate scenarios, not simultaneous changes. Click Run robustness analysis.

- Mean/minimum/maximum Jaccard: membership overlap, 0 means no shared peers, 1 means identical membership. A mean of 1 does not imply identical ordering.
- Jaccard SD: population standard deviation across tested scenarios, not a confidence interval.
- Exact rank agreement: fraction of baseline peers holding the same position, counting absent peers as disagreements.
- Peer retention frequency: fraction of valid scenarios retaining that peer; retained trials and total trials show the numerator and denominator.
- Horizontal chart: 0–100 percent retention; histogram: distribution of scenario Jaccard values.

Read scenario rows and exports, not just the pooled mean. In combined mode, many weight trials can dominate the summary. Results describe sensitivity under the tested settings, not recommendation accuracy. For publication, save baseline metadata, scenario CSV, retention CSV and figures. Time-window comparisons may use a smaller cohort than the ordinary peer ranking.

## 9. Research & Evaluation: Evaluation Tables

Choose the focus and analysis settings, then Generate evaluation tables. Download each CSV while the results are displayed.

| Table | Interpretation |
|---|---|
| 1: Dataset and Analysis Settings | Focus, dates, eligible county count, feature count, outcomes, observed rows, population mode, coverage, weights, k and optional-data acknowledgement. |
| 2: Distance Metric Agreement and Runtime | Top-k Jaccard versus Euclidean and elapsed seconds. Agreement is not accuracy. |
| 3: Clustering Quality and Runtime | K-Means/HDBSCAN in the weighted original feature space. Silhouette is higher-is-better, Davies-Bouldin lower-is-better, Calinski-Harabasz higher-is-better when compared on appropriate comparable data. Noise fraction is reported; noise excluded from scores. Undefined scores may be blank. |
| 4: Projection Quality and Runtime | PCA/UMAP trustworthiness (higher means better local neighborhood preservation) and elapsed seconds. The timing includes trustworthiness calculation. |

## 10. Export and troubleshooting

Interactive Plotly HTML exports use a CDN for Plotly.js and may require internet access when opened. PNG/SVG/PDF require Kaleido and a detected Chrome/Chromium executable. Prepare static downloads when available; if not, use HTML or browser screenshot for draft purposes. Not every chart has figure export. CSV files retain original analytical field names; spreadsheet software may drop leading zeros in FIPS, so import as text.

If a dataset error appears, verify filenames and folder layout, avoid stale data files, and clear cache/reboot after replacement. If no peers remain, use a feasible window, relax the coverage threshold or check population availability. If UMAP or HDBSCAN is unavailable, verify dependencies and select PCA where appropriate. For DTW, choose a county/window with complete observations or disable shape-only mode if the series is constant. For undefined cosine distance, choose Euclidean/Manhattan or change features. Never silently replace missing epidemiological observations with invented data.

Sources: [NYT data](https://github.com/nytimes/covid-19-data), [Streamlit](https://docs.streamlit.io/), [Scikit-learn evaluation](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation), [DTW](https://tslearn.readthedocs.io/en/stable/user_guide/dtw.html), [Plotly exports](https://plotly.com/python/static-image-export/).

## Interface update (2.1.0)
Five sidebar workspaces retain all seven original views. County Explorer contains 2D Explorer and Clustering. Research & Evaluation contains Robustness Analysis and Evaluation Tables. Select one view at a time in the main panel. The original 2.0.8 research results remain the historical baseline.
