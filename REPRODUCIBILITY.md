# RECOVIZ 2.1.0 | Reproducibility and release checklist

## Repeat the software checks

From the package root, create a clean environment, install requirements and pytest, compile the entrypoint, run `python -m pytest -q test_recoviz_v2.py`, verify the three hashes in `DATA_SHA256.txt`, and start `streamlit run recoviz_v2.py`. The existing tests isolate analytical and presentation functions from Streamlit. They do not certify full UI behavior. Record Python, OS, hardware, installed library versions (`python -m pip freeze`), app commit, data hashes and date of experiment. Requirements are ranges, not locked versions; capture a verified environment after deployment.

## Suggested baseline experiment

Use Dallas County (48113), 26 weeks ending 2022-05-08, 0.60 coverage, ten peers, Euclidean distance, equal case/death weights, raw counts, CHR/ILI off. Clear presets. Record the actual cohort and feature count. Previously observed deployment for this configuration showed 3,124 eligible counties and 52 features, with mean weight-perturbation Jaccard 0.942 for 50 trials at ±25%. This is a prior reported result, not an independently rerun benchmark in this documentation task. Repeat on your deployed release and archive exported files. Compare raw counts against per-100k, with and without verified CHR, and earlier periods. Do not treat a single county as a population-wide evaluation.

## Browser acceptance checklist

- [ ] Overview loads and displays the expected last observation week.
- [ ] Peer Finder works nationally and in-state, explains each metric, and shows the focus and all peer centers.
- [ ] Map view toggles, hover, pan/zoom, and legend render without clipping.
- [ ] PCA and UMAP both run; focused county is visible; optional HDBSCAN runs.
- [ ] Clustering renders geographic clusters and highlights the selected county.
- [ ] Temporal Explorer works for cases and deaths, with shift 0 and nonzero shift, shape mode on/off, and incomplete/constant trajectory warnings.
- [ ] Robustness runs all four modes, rejects uninformative one-group weight tests and preserves results across unchanged settings.
- [ ] Research & Evaluation produces all four tables and downloadable CSV files; check optional algorithm availability.
- [ ] All information buttons and table guides are readable; verify small screens and keyboard navigation.
- [ ] Interactive HTML and available static exports open; check expected failure message without Chrome.

The maintainer reported all modules running in release 2.0.8; live deployment of 2.1.0 still needs verification. The checklist is provided for formal documentation, not marked as independently completed here.

## Publication evaluation plan (proposed, not completed)

Use predefined county samples stratified by population, region and missingness; predefine periods and parameter ranges. Compare Euclidean, Manhattan and cosine recommendations; quantify overlap and exact rank agreement. Evaluate DTW with zero and bounded alignment; report complete-series exclusions. Compare clustering and projection internal metrics using consistent feature geometry. Repeat performance timing and report environment. Assess expert relevance or task-based usability separately from internal agreement. Document failure cases, missing data and limitations. Compare with existing county peer and public health tools using official descriptions and current hands-on checks. Avoid interpreting feature contributions as causality or Jaccard as accuracy.

Archive raw-source identifiers and exact preparation scripts, processed snapshots and hashes, experiment scripts/configurations, raw result CSVs, figures, environment lockfile, a user manual, and the manuscript. A separate data-preparation script is not supplied in the current release and should be reconstructed/validated before claiming end-to-end reproducibility. Review software/data licensing and ownership; add LICENSE and CITATION.cff with verified author metadata, release date and DOI only after approval. Publish a tagged GitHub release and archive it on Zenodo if appropriate. No DOI or license has been invented here.

References: [GitHub releases](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases), [Zenodo](https://zenodo.org/), [Citation File Format](https://citation-file-format.github.io/), [Scikit-learn metrics](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation).

## Interface update (2.1.0)
Five sidebar workspaces retain all seven original views. County Explorer contains 2D Explorer and Clustering. Research & Evaluation contains Robustness Analysis and Evaluation Tables. Select one view at a time in the main panel. The original 2.0.8 research results remain the historical baseline.
