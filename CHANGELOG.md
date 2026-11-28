# RECOVIZ changelog

## 2.1.1 (candidate)

- Disable Streamlit automatic Plotly theme and use explicit Plotly white styling.
- Assign twelve distinct Gazetteer cluster colors and order legend labels numerically.
- Label PCA and UMAP axes, remove projection zero lines, improve marker visibility and county hover labels.
- Highlight the selected county by name in projection legends, including HDBSCAN.
- Increase PNG export width to at least 3000 pixels while retaining aspect ratio.
- Convert Cartesian scattergl traces to scatter for SVG and PDF exports.
- Fall back to global projection if focus view does not produce a figure.
- Keep datasets, scientific computations and workspace routing unchanged.

Validation: syntax and targeted synthetic figure checks passed. Full dataset and cloud regression tests, and actual static rendering with Kaleido/Chrome, remain pending.
