<div align="center">

# 🏙️ CrimeSense

### A Leakage-Aware Study of Crime-Type Prediction, Text Label Structure, Hotspot Stability, and Crime-Volume Forecasting

**Four research questions · Temporal and grouped evaluation · Spatial analysis · Deployed research prototype**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

[**Live Demo**](https://urban-crime-intelligence.vercel.app/) · [**API**](https://aqibniazi-crime-analytics-api.hf.space/) · [**Training Notebook**](https://www.kaggle.com/code/maqibniazi/urban-crime-intelligence-platform) · [**Dataset**](https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-Present/ijzp-q8t2)

</div>

> **Research prototype only.** CrimeSense analyses historical, publicly reported incidents. It is not a policing tool and must not be used to direct enforcement, assess individuals, allocate enforcement resources, or make operational decisions.

## Overview

CrimeSense investigates how much can be learned from public urban incident records, and how evaluation choices affect the apparent performance of crime analytics models. It studies four related tasks using the City of Chicago *Crimes – 2001 to Present* dataset:

1. **Crime-type classification** from location and time features.
2. **Incident-description classification** using TF-IDF and logistic regression.
3. **Spatial hotspot analysis** using K-Means and haversine DBSCAN, with an exploratory year-to-year stability analysis.
4. **Daily incident-volume forecasting** using Prophet and seasonal-naive baselines.

The central theme is evaluation discipline. A random split can place similar incidents in both training and test sets; repeated categorical descriptions can make text classification look easier than generalising to unseen descriptions; a forecast plot alone does not demonstrate forecasting skill. CrimeSense therefore compares random and chronological classification, tests a grouped text split, examines spatial persistence, and evaluates forecasts at multiple rolling origins.

The project also includes a Flask API and React dashboard. The deployed application is an engineering demonstration; the stricter research evaluations are performed in the notebook.

![CrimeSense application dashboard](assets/research_figures/dashboard.png)

## Research questions

**RQ1 — Spatio-temporal signal.** How much information about recorded crime type is carried by incident location and time? How does performance change when evaluation moves from a stratified random split to a chronological holdout?

**RQ2 — Text signal and label structure.** How well can the `Description` field predict `Primary Type`? How much does performance change when identical descriptions are held out from training, and what does description-to-label purity reveal about the dataset's label hierarchy?

**RQ3 — Hotspot stability.** How do spatial clustering approaches describe incident concentrations, and how stable are high-count grid cells across adjacent years? Do areas selected in one year capture incidents in the following year?

**RQ4 — Forecasting.** Does Prophet improve on weekly and yearly seasonal-naive baselines when forecasting daily recorded incident counts at rolling origins? How often do observations fall within Prophet's nominal 80% prediction interval?

These are exploratory questions. The current experiments do not establish causal relationships, transfer to other cities, or operational value for policing.

## Dataset

CrimeSense uses the City of Chicago's public *Crimes – 2001 to Present* dataset, accessed through a Kaggle-hosted copy. The source contains reported incident records with fields including date/time, geographic coordinates, `Primary Type`, `Description`, and arrest status.

The notebook reads the first 300,000 rows of the source file to keep the experiment tractable in a free Kaggle environment. This is a sequential extract, **not a random sample**. The period and record count after cleaning must therefore be interpreted as properties of this extract, not of the full seven-million-plus-row source.

| Property | Current experiment configuration |
|---|---|
| Source | City of Chicago Crimes – 2001 to Present |
| Access route | Kaggle dataset mirror |
| Raw rows requested | Up to 300,000 |
| Sampling strategy | First 300,000 rows in source-file order |
| Target for RQ1 | `Primary Type` |
| Text input for RQ2 | `Description` |
| Spatial inputs | Latitude and longitude |
| Forecast target | Daily incident count |
| Rare-class handling in RQ1 | Categories with fewer than 10 records excluded from the modelling subset |

![Records by year in the analysed extract](assets/research_figures/dataset_year_coverage.png)

### Data interpretation

These records represent crimes that were reported and recorded, not every crime that occurred. Observed counts can reflect reporting behaviour, administrative practices, and enforcement patterns in addition to underlying events. Any analysis of geographic concentration must be interpreted with this limitation in mind.

## Study design and methods

| Research task | Methods | Evaluation |
|---|---|---|
| Crime-type classification | Random Forest and XGBoost | Stratified random split; chronological holdout; majority-class baseline; district-prior baseline |
| Description classification | TF-IDF + logistic regression | Random row split; grouped split by exact description; description purity |
| Spatial analysis | K-Means; DBSCAN with haversine distance | Cluster visualisation; corrected 500 m DBSCAN radius; exploratory grid-cell persistence |
| Daily forecasting | Prophet | Three rolling-origin folds; 30-day horizon; weekly and yearly seasonal-naive baselines; MAE and sMAPE |

The spatio-temporal classification features include latitude, longitude, hour, month, day of week, weekend indicator, and season. The text experiment uses the dataset's `Description` field to predict `Primary Type`.

### Evaluation protocol and caveats

- **Random vs chronological:** the same XGBoost approach is evaluated under two split strategies. The chronological experiment fits the label encoder on training-period classes and reports performance on test records whose classes were observed during training. The proportion of test rows with seen classes must be reported alongside its scores.
- **Grouped text split:** exact `Description` strings are used as groups so the same description does not occur in both train and test. This tests generalisation to unseen description strings, not generalisation to free-form narratives.
- **DBSCAN geometry:** latitude and longitude are converted to radians and the 500-metre search radius is converted to angular distance using Earth's mean radius.
- **Hotspot stability:** the current extension defines hotspots as the top 5% of cells in a fixed geographic grid. This grid-based analysis is distinct from DBSCAN cluster identity and should not be conflated with it.
- **Rolling-origin forecast:** three 30-day evaluation windows are used. The limited number of folds makes the resulting mean metrics preliminary.

## Experimental results

The tables below reproduce the values in the uploaded experiment output CSV files. They are not claims about the full Chicago dataset.

### RQ1 — Crime type from location and time

#### Random vs chronological XGBoost

| Evaluation | Accuracy | Macro-F1 |
|---|---:|---:|
| Existing stratified random split | 0.2993 | 0.0829 |
| Chronological holdout, seen test classes | 0.2926 | 0.0649 |

![Random versus chronological classification results](assets/research_figures/rq1_random_vs_chronological.png)

The chronological macro-F1 is lower than the random-split macro-F1 in this run. The absolute difference is approximately 0.0180 macro-F1 points. Accuracy changes by approximately 0.0067 points. This suggests some optimism under random splitting, but the gap is not large in accuracy terms.

**Interpretation:** the low macro-F1 indicates that performance is uneven across crime categories. Accuracy alone would conceal this behaviour. The chronological test also excludes test records belonging to classes absent from the training period; the test-class coverage should be retained when reporting this result.

![Chronological confusion matrix](assets/research_figures/rq1_chronological_confusion_matrix.png)

![Chronological per-class F1](assets/research_figures/rq1_chronological_per_class_f1.png)

Per-class metrics: [`rq1_chronological_per_class_metrics.csv`](assets/research_figures/rq1_chronological_per_class_metrics.csv)  
Summary metrics: [`rq1_random_vs_chronological_metrics.csv`](assets/research_figures/rq1_random_vs_chronological_metrics.csv)

**Important reporting note:** the uploaded comparison CSV does not include top-3 accuracy, although the notebook extension computes it in memory. It is therefore intentionally omitted from this table until it is explicitly exported and checked.

### RQ2 — Description text and label structure

| Setting | Accuracy | Macro-F1 |
|---|---:|---:|
| Existing random row split | 0.9082 | 0.9324 |
| Grouped by exact description | 0.6662 | 0.6753 |

![Random versus grouped NLP results](assets/research_figures/rq2_random_vs_grouped_text.png)

The grouped-split macro-F1 is lower by approximately 0.2571 points compared with the random row split. This is consistent with repeated descriptions and the relationship between `Description` and `Primary Type` making random-row evaluation easier.

![Description-to-label purity analysis](assets/research_figures/rq2_description_label_purity.png)

![Grouped NLP per-class F1](assets/research_figures/rq2_grouped_nlp_per_class_f1.png)

**Interpretation limitation:** `Description` is a structured categorical field in this dataset, not a natural-language narrative. The experiment does not demonstrate that the model understands witness statements or free-form police reports. The grouped split is also class-imbalanced, so per-class support and metrics matter; the macro average should not be interpreted without that context.

Detailed outputs: [`rq2_random_vs_grouped_text_metrics.csv`](assets/research_figures/rq2_random_vs_grouped_text_metrics.csv) · [`rq2_grouped_nlp_per_class.csv`](assets/research_figures/rq2_grouped_nlp_per_class.csv)

### RQ3 — Spatial clustering and hotspot stability

The original spatial analysis includes K-Means and DBSCAN visualisations. The research extension adds a DBSCAN run using a 500-metre haversine radius and a separate grid-cell analysis of year-to-year hotspot persistence.

![K-Means spatial clusters](assets/research_figures/kmeans_hotspots.png)

![Original DBSCAN hotspot visualisation](assets/research_figures/dbscan_hotspots.png)

![Corrected 500 metre haversine DBSCAN](assets/research_figures/rq3_dbscan_500m_hotspots.png)

The grid-cell stability experiment defines the top 5% of cells by incident count in each year as hotspots. Adjacent-year Jaccard overlap is calculated between those sets.

![Year-to-year hotspot stability](assets/research_figures/rq3_hotspot_stability.png)

Detailed values: [`rq3_hotspot_stability.csv`](assets/research_figures/rq3_hotspot_stability.csv)

**Critical limitation:** the current next-year hit-rate implementation needs further validation before it can support a substantive conclusion. Some reported values are zero or one, which may indicate that the geographic grid, denominator, or coordinate coverage needs auditing. The Jaccard values are descriptive of the selected grid-cell sets, not proof of predictive hotspot performance. The table is therefore retained as exploratory output, and no claim of reliable future hotspot prediction is made.

### RQ4 — Daily incident-volume forecasting

Three rolling-origin folds were evaluated, each with a 30-day horizon.

| Model | Mean MAE | Mean sMAPE |
|---|---:|---:|
| Prophet | 0.5243 | 13.33% |
| Seasonal naive (weekly) | 0.5222 | 11.11% |
| Seasonal naive (yearly) | 0.5333 | 13.33% |

![Rolling-origin forecast comparison](assets/research_figures/rq4_rolling_origin_comparison.png)

Prophet's mean MAE is slightly higher than the weekly seasonal-naive baseline in this run. It therefore does **not** demonstrate an improvement over the simplest weekly baseline. The empirical coverage of Prophet's nominal 80% interval is 1.00 across the three folds, but three folds are far too few to establish calibration.

![Original Prophet forecast](assets/research_figures/prophet_forecast.png)

![Prophet seasonal components](assets/research_figures/prophet_components.png)

Detailed outputs: [`rq4_rolling_origin_summary.csv`](assets/research_figures/rq4_rolling_origin_summary.csv) · [`rq4_rolling_origin_fold_metrics.csv`](assets/research_figures/rq4_rolling_origin_fold_metrics.csv)

**Critical validation required:** the very small MAE values and the near-zero fold errors warrant checking the daily count series, date parsing, and forecast target scale. These results should be treated as preliminary until the daily aggregation and each test window are manually inspected. A good-looking forecast plot is not a substitute for a valid holdout evaluation.

## Exploratory data analysis and model diagnostics

![Crime category distribution](assets/research_figures/eda_crime_types.png)

![Temporal crime distribution](assets/research_figures/eda_temporal.png)

![Geographic distribution](assets/research_figures/eda_geographic.png)

![Arrest rate by category](assets/research_figures/eda_arrest_rate.png)

![Random-split confusion matrices](assets/research_figures/confusion_matrices.png)

![Feature importance](assets/research_figures/feature_importance.png)

![Original model comparison](assets/research_figures/model_comparison.png)

These figures document the original notebook's exploratory analysis and initial model comparisons. They should be read separately from the stricter research-extension results above.

## Web application and deployment

CrimeSense includes a React dashboard and Flask API that expose the project's trained model functions.

![CrimeSense dashboard](assets/research_figures/dashboard.png)

- **Live demo:** https://urban-crime-intelligence.vercel.app/
- **API:** https://aqibniazi-crime-analytics-api.hf.space/
- **Frontend:** React
- **Backend:** Flask REST API
- **Model artifacts:** exported from the training notebook and loaded by the backend

The dashboard is an interactive demonstration of the engineering pipeline. The research evaluation described in this README is performed offline in the Kaggle notebook; the web application does not execute the chronological, grouped, spatial-stability, or rolling-origin evaluations on demand.

## Engineering contributions

1. Integrated spatio-temporal classification, text classification, spatial clustering, and daily forecasting in one end-to-end project.
2. Added chronological evaluation to examine how crime-type classification changes when the test period occurs after the training period.
3. Added grouped-description evaluation and description-purity analysis to investigate repeated categorical text and target-label structure.
4. Corrected the DBSCAN distance calculation to use a haversine-compatible radius in radians.
5. Added exploratory year-to-year grid-cell hotspot persistence analysis.
6. Added rolling-origin forecast comparisons against seasonal-naive baselines.
7. Connected the notebook models to a Flask API and React dashboard.

The contribution is an applied, evaluation-focused research prototype and deployment workflow. The algorithms used are established methods; this project does not claim a new machine-learning algorithm.

## Limitations and threats to validity

- **Sequential 300,000-row extract:** the subset is not random and may over-represent particular periods. Findings cannot be assumed to describe the full source dataset.
- **Reported incidents:** data reflects reporting and recording practices, not the full incidence of crime.
- **Single city:** no external-city validation has been performed.
- **Class imbalance:** macro-F1 and per-class support are essential; aggregate accuracy can hide poor minority-class performance.
- **Temporal generalisation:** a chronological holdout is a stronger test than a random split, but it does not remove spatial autocorrelation or all forms of temporal dependence.
- **Text target structure:** `Description` is a structured category, not free-form narrative text.
- **Hotspot metric:** the current next-year hit-rate calculation requires auditing before it can be interpreted as a forecasting measure.
- **Forecast evaluation:** only three rolling-origin folds are included; daily count scale and date aggregation need verification.
- **No causal inference:** correlations and predictive scores do not show that location or time causes crime.
- **No prospective or operational validation:** no prospective study or evaluation with public-safety practitioners has been conducted.
- **Risk label:** any low/medium/high label based on distance to a centroid is a heuristic, not a calibrated risk estimate.

## Ethical considerations

Predictive-policing research has documented feedback loops in which models trained on enforcement-influenced records can direct additional enforcement toward the same locations (Lum & Isaac, 2016). CrimeSense is intended for methodological study of public data, not for directing policing. It makes no individual-level predictions and should not be used to assess people, rank individuals, or allocate enforcement resources.

## Future research directions

1. **Spatially blocked evaluation:** hold out geographic regions to test whether models generalise beyond nearby incidents.
2. **Temporal drift analysis:** measure changes in class distribution and model errors across years.
3. **Feature ablation:** compare location-only, time-only, and combined features to identify where predictive signal originates.
4. **Calibration and uncertainty:** assess probability calibration and uncertainty under temporal shift.
5. **Hotspot metric audit:** define a fixed geographic study area, correct the next-period denominator, compare against uniform and historical-frequency baselines, and bootstrap uncertainty.
6. **Forecasting audit:** inspect daily counts, use more rolling origins, include longer test windows, and compare against seasonal-naive baselines over multiple years.
7. **Text validity:** use genuine free-form narratives, if ethically and legally available, rather than structured description codes.
8. **External validation:** repeat the evaluation protocol on another city's open data with careful harmonisation of category definitions.
9. **Fairness and geographic error analysis:** investigate how reporting patterns and data coverage differ across districts without treating recorded incident counts as ground truth risk.

## Reproducibility

1. Open the [Kaggle training notebook](https://www.kaggle.com/code/maqibniazi/urban-crime-intelligence-platform).
2. Attach the Chicago crime dataset and run the original data loading, cleaning, and feature-engineering cells.
3. Run the research-extension cells after the required dataframe and libraries are available.
4. Save the generated `research_figures/` directory and CSV outputs.
5. Record the exact dataset version, row extraction strategy, date range, random seed, package versions, split cut-offs, and test-class coverage for every reported run.

The repository's `assets/research_figures/` directory contains the original exploratory figures and the additional research-extension figures and CSV outputs.

## References

- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*.
- Taylor, S. J., & Letham, B. (2018). Forecasting at scale. *The American Statistician, 72*(1), 37–45.
- Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. *Proceedings of the Second International Conference on Knowledge Discovery and Data Mining*.
- Chainey, S., Tompson, L., & Uhlig, S. (2008). The utility of hotspot mapping for predicting spatial patterns of crime. *Security Journal, 21*, 4–28.
- Lum, K., & Isaac, W. (2016). To predict and serve? *Significance, 13*(5), 14–19.
- City of Chicago. *Crimes – 2001 to Present*. Chicago Data Portal.

## Citation

```bibtex
@software{javed2026crimesense,
  author = {Javed, Muhammad Aqib},
  title  = {CrimeSense: A Leakage-Aware Study of Crime-Type Prediction, Text Label Structure, Hotspot Stability, and Crime-Volume Forecasting},
  year   = {2026},
  url    = {https://github.com/AqibNiazi/urban-crime-intelligence-platform}
}
```

## License

MIT. See [LICENSE](LICENSE). The dataset remains subject to the City of Chicago's terms.

<div align="center">

**Muhammad Aqib Javed** · [GitHub](https://github.com/AqibNiazi)

</div>
