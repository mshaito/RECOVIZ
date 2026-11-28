# RECOVIZ 2.1.0 | Data dictionary and provenance

## Weekly COVID-19 data

`data/nyt_weekly.csv.gz`: 348,282 rows, 3,202 distinct identifiers, Sunday labels 2020-02-02 through 2022-05-08, 340,174 nonmissing mortality entries (8,108 missing). The file was previously prepared from user-supplied NYT cumulative daily data; the raw source files are not redistributed in this release package. The preparation excluded the incomplete final week. This documentation edition verifies the packaged snapshot, not independent reconstruction from the raw source. Retain the original raw archive and document exact handling of gaps, negative corrections and historical geography before publication.

| Column | Type | Meaning / units |
|---|---|---|
| FIPS | Text, five digits | County or county-equivalent geographic identifier; leading zeros significant |
| week_end | Date, ISO | Sunday ending the observation week |
| cases | Numeric | Reported incident COVID-19 cases in the weekly aggregate; not all infections |
| deaths | Numeric, nullable | Reported incident COVID-19 deaths; missing is not zero |

## County Health Rankings subset

`data/chr_min.csv`: 3,133 rows, extracted from supplied `analytic_data2023.csv`. The 2023 release is a snapshot; individual measurement years may differ. Verify original CHR codebook before asserting exact indicator definitions and measurement periods.

| Column | Type | Meaning / units |
|---|---|---|
| FIPS | Text | County identifier |
| smoking_rate | Numeric fraction | Adult smoking indicator; 0.183 corresponds to 18.3% |
| obesity_rate | Numeric fraction | Adult obesity indicator |
| diabetes_rate | Numeric fraction | Diabetes prevalence indicator |
| population | Numeric people | Population estimate used for optional per-100,000 calculation |

## Geographic data

`data/2023_Gaz_counties_national.txt`: tab-delimited, 3,222 rows. Header whitespace is stripped by the loader.

| Column | Meaning / units |
|---|---|
| USPS | Two-letter state/territory abbreviation |
| GEOID | Five-digit geographic identifier; joins to FIPS |
| ANSICODE | ANSI geographic code, not used in the core loader |
| NAME | County or county-equivalent name |
| ALAND, AWATER | Land and water area, square meters |
| ALAND_SQMI, AWATER_SQMI | Land and water area, square miles; the app derives square-mile values from meter fields |
| INTPTLAT, INTPTLONG | Geographic internal-point latitude and longitude, decimal degrees |

The current peer map uses embedded Natural Earth and historical Basemap-derived state outlines. These are contextual outlines, not authoritative current county boundaries. The 2023 Gazetteer and historical NYT records can differ in geographic definitions. Unmatched FIPS are excluded; do not interpret missing counties as zero incidence.

## Optional ILI

Not distributed. The loader expects `ili_weekly.csv.gz` or `ili_weekly.csv` with FIPS, week_end, ili_rate. A prior supplied file repeated identical values for all counties in each week and was excluded. The loader checks for absence of county variation, but passing that check does not prove valid county-level provenance. Confirm units, geographic resolution and surveillance definitions before use.

## Derived fields

| Field | Meaning |
|---|---|
| nyt_cases_DATE, nyt_deaths_DATE | Standardized weekly outcome features after optional population normalization and median imputation |
| ili_DATE | Optional standardized ILI feature |
| focus_z, peer_z | Standardized values across the eligible cohort |
| distance, contribution | Weighted feature-space dissimilarity and its component; see developer guide |
| DTW distance | Constrained temporal matching cost, dependent on units and shape setting |
| Jaccard | Set intersection divided by union |
| retention_frequency | Fraction of scenarios retaining a baseline peer |
| rank_agreement | Fraction of baseline peers at identical positions |
| noise_fraction | Proportion assigned HDBSCAN noise label |
| trustworthiness | Local neighborhood preservation metric |
| seconds | Elapsed wall-clock seconds for the measured operation |

## Official sources

[NYT COVID-19 repository](https://github.com/nytimes/covid-19-data), [CHR data and documentation](https://www.countyhealthrankings.org/health-data), [Census Gazetteer](https://www.census.gov/geographies/reference-files/time-series/geo/gazetteer-files.html), [Census geographic identifiers](https://www.census.gov/programs-surveys/geography/guidance/geo-identifiers.html), [Natural Earth](https://www.naturalearthdata.com/).

## Interface update (2.1.0)
Five sidebar workspaces retain all seven original views. County Explorer contains 2D Explorer and Clustering. Research & Evaluation contains Robustness Analysis and Evaluation Tables. Select one view at a time in the main panel. The original 2.0.8 research results remain the historical baseline.
