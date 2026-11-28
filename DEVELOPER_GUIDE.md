# RECOVIZ 2.1.0 | Developer guide

## Architecture

RECOVIZ uses a single Streamlit entrypoint. Streamlit reruns the script on widget interactions; session state tracks navigation, analysis settings and selected robustness results. `st.cache_data` caches source loaders. Keep data paths relative to `BASE_DIR`, not the working directory. The commented edition deliberately retains original executable code, including legacy helpers.

| Layer | Main functions | Responsibility |
|---|---|---|
| UI foundation | `safe_popover`, `_unique_key`, `option_with_info`, `page_header`, `guided_table` | Accessible help, deterministic widget keys and presentation-only labels |
| Data ingestion | `normalize_fips`, `clean_nyt_weekly`, `load_gazetteer`, `load_chr`, `load_ili`, `load_nyt_weekly` | Local sources, validation, optional daily/remote NYT fallback |
| Cohort/preprocessing | `_load_all`, `_current_window`, `_safe_percap`, `_window_frames`, `make_raw_weekly_features` | Geographic join, Sunday dates, rates, coverage, feature construction |
| Ranking | `feature_group`, `feature_weights`, `distance_components`, `rank_peers`, `weighted_ui_peers` | Weighted distances and deterministic ranking |
| Visualization | `plot_choropleth`, `plot_projection_timeseries`, `plot_timeseries_overlay`, `fig_download_buttons` | Native coordinate maps, projections, weekly lines and exports |
| Temporal | `dtw_distance`, `page_temporal` | Banded dynamic programming on complete trajectories |
| Sensitivity | `overlap`, `summarize_scenarios`, `robustness_trials`, `time_sensitivity_matrices`, `page_robustness` | Baseline and scenario comparisons |
| Evaluation | `research_context`, `page_evaluation` | Four research tables and exports |

The module-level sidebar and final navigation dispatch execute during a Streamlit rerun. The tests extract selected function definitions from the Python AST to avoid app startup. Embedded geographic outlines make the source file relatively large; do not delete those data literals merely to reduce line count. `plot_choropleth` retains a historical name although the current implementation uses county-center markers.

## Feature construction and ranking

The feature matrix X has one row per eligible FIPS and columns for retained weekly outcomes plus optional CHR/ILI. For a requested W-week window, coverage is the number of distinct observed weeks with all available NYT outcomes divided by W. Population normalization uses 100000 × count / positive population. Across eligible counties, discard all-missing columns, median-impute the rest, discard constant columns and standardize using population SD (ddof=0). Optional indicators do not add new counties to the cohort.

For group g with user weight G_g and m_g retained columns, each column initially receives G_g/m_g. Divide all column weights by their sum; only present groups count. A zero sum raises an error. For focus q and candidate x with standardized features and normalized weights w_j:

- Euclidean: sqrt(sum_j w_j (x_j-q_j)^2).
- Manhattan: sum_j w_j abs(x_j-q_j).
- Cosine: 1 minus cosine similarity between sqrt(w)*x and sqrt(w)*q. Zero-length weighted vectors are undefined and excluded (zero focus raises an error).

Feature contributions are squared weighted differences for Euclidean, absolute weighted differences for Manhattan, and half the squared differences of normalized weighted vectors for cosine. Summing gives squared Euclidean distance or the corresponding Manhattan/cosine distance. `rank_peers` removes the focus, drops undefined scores and sorts with deterministic FIPS tie ordering before truncating to k.

## Projection and clustering distinctions

The ordinary 2D Explorer uses standardized recommendation features; optional HDBSCAN uses those original features. The separate Clustering workspace standardizes Gazetteer land/water area (square miles), latitude and longitude, projects using PCA/UMAP, then clusters the 2D projection with K-Means (up to 12 clusters, seed 42, n_init=10). Research & Evaluation instead uses X multiplied by sqrt(w), fits clustering models in this weighted original space, and evaluates PCA/UMAP on that space. Do not conflate these three geometries. PCA/UMAP are exploratory and not evidence of causality. UMAP is seeded where configured; runtime and exact layouts may vary by dependency versions.

## DTW

`dtw_distance` uses local squared cost (a_i-b_j)^2, minimum of vertical/horizontal/diagonal predecessor costs, an index-radius constraint and square root of the accumulated path cost. It uses two DP rows, O(length of second series) memory, and for equal length W approximately O(W*(2r+1)) operations. Nonfinite input returns infinity. The UI uses complete observed weekly vectors, optionally within-county z-scores, and excludes constant shape-only trajectories. No imputed DTW curves or forecasting.

## Robustness

`overlap` computes |A intersect B| / |A union B|; empty unions are undefined. `summarize_scenarios` calculates membership Jaccard, baseline retention fraction, exact positional agreement and per-peer retention across valid scenarios. Weight perturbations are independent uniform factors in [1-p,1+p] with seed 42. Time scenarios use earlier windows; each feature matrix is standardized separately before restricting to common FIPS and groups. Combined mode pools distinct scenario types, so trial counts affect averages. The robustness page guards uninformative single-group perturbations and uses a configuration/data signature for cached results. Changes to the input configuration should invalidate prior results.

## Evaluation

`page_evaluation` computes agreement against Euclidean, not expert ground truth. It times each ranking; clustering timing is model fitting, and projection timing includes trustworthiness calculation. K-Means uses up to 12 clusters; HDBSCAN min_cluster_size is up to 25, constrained by sample count. Noise label -1 is excluded from internal scores and its fraction reported. Metrics require at least two non-noise clusters with fewer clusters than valid points. PCA and UMAP projections are compared using trustworthiness with up to five neighbors. Run comparisons on consistent data and settings; report hardware, versions and repetition protocol for timing claims.

## Maintenance conventions

Keep `recoviz_v2.py` and tests together. Preserve original raw CSV field names for exports, using `guided_table` for presentation. Treat FIPS as strings. Keep packaged weekly gzip preferred over plain CSV. Retain checksums for data. Avoid introducing synthetic health records into real-data analysis. The legacy daily fallback currently fills missing cumulative values with zero, clips negative differences, and does not implement the archived reconstruction's complete-week rules; it is not equivalent to the release dataset. If changing ingestion, develop and validate an explicit data-building script before publication.

For new changes, branch from the stable release, run the regression suite, review behavior on all seven views across five workspaces, and test on a separate Streamlit deployment before replacing production. The comments in this edition are not an API refactor. Navigation behavior changed; analytical methods, dependencies and data were retained.

References: [Streamlit session state](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state), [Pandas](https://pandas.pydata.org/docs/), [Scikit-learn clustering evaluation](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation), [Trustworthiness](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html), [DTW](https://tslearn.readthedocs.io/en/stable/user_guide/dtw.html).

## Interface update (2.1.0)
Five sidebar workspaces retain all seven original views. County Explorer contains 2D Explorer and Clustering. Research & Evaluation contains Robustness Analysis and Evaluation Tables. Select one view at a time in the main panel. The original 2.0.8 research results remain the historical baseline.
