# Technical Notes

Architecture, how to run things, and the reasoning behind the main design choices. Requirements are in [business_requirements.md](business_requirements.md).

## Structure

```
data/                  superstore.csv
notebooks/             01 to 12, one question per notebook
src/
  data_processing.py   load, clean, validate
  analysis.py          metrics, statistics, products, customers, trends
  features.py          history features for models (strictly earlier orders)
  modeling.py          splits, pipelines, thresholds, evaluation, bootstrap
  model_reports.py     run, save, load and describe the model report
  visualisations.py    shared plotting functions
  dashboard_logic.py   everything the dashboard calculates (no Streamlit)
  database.py          optional PostgreSQL source (falls back to the CSV)
scripts/train_models.py  writes outputs/model_report.json
streamlit_app.py       thin display layer
docker-compose.yml     optional local PostgreSQL
tests/                 unit tests
docs/                  requirements, stories, design, data dictionary
```

## Data flow

```
CSV (or PostgreSQL table, if DATABASE_URL is set) -> load_raw -> clean_data -> validate_data
                         |
        +----------------+------------------+
        v                v                  v
   analysis.py     features/modeling     dashboard_logic
        |                |                  |
    notebooks     train_models.py        streamlit_app.py
                         |                  ^
                 model_report.json ---------+  (Models page)
```

Notebooks, the dashboard and the tests all import the same `src/` functions, so a number is calculated in one place only.

## How to run

```
pip install -r requirements-dev.txt
python -m pytest                       # run the tests
python scripts/train_models.py         # writes outputs/model_report.json
streamlit run streamlit_app.py         # start the dashboard

# Optional: read from PostgreSQL instead of the CSV (docs/database.md)
pip install -r requirements-db.txt
python scripts/load_database.py        # needs DATABASE_URL
```

Place the dataset at `data/superstore.csv`. Notebooks run top to bottom from the `notebooks/` folder. Commit `outputs/model_report.json` so the Models page works for anyone who clones the repo.

## Design decisions

| Decision | Reason |
|---|---|
| Margin = sum(profit) / sum(sales) | Averaging line margins gives tiny sales the same weight as large ones and distorts results. |
| Duplicates detected ignoring `row_id` | `row_id` is unique, so including it hides real repeats. One repeat was found this way. |
| Time-based test split (final year held out) | Random splits let the model see the future. A later period shows real-world accuracy. |
| Order-grouped splits | Lines of one order are similar; splitting them across train and test inflates scores. |
| History features use strictly earlier orders | Anything from the same or later orders leaks the answer. Tests check this and were confirmed to fail when a leak is added. |
| Classification threshold chosen on validation or out-of-fold predictions | Choosing it on the test set would make results look better than they are. |
| Bootstrap intervals on margins and model differences | Shows whether a gap is larger than noise. |
| Customer-clustered standard errors, customer resampling | Lines from one customer are not independent; ignoring that makes results look more certain than they are. |
| Spearman as primary correlation | Sales and profit are heavily skewed with outliers. |
| Holm correction | Many comparisons produce false positives otherwise; Holm is valid without independence assumptions. |
| Trend and month effects estimated jointly, block bootstrap | A first version (a line through the seasonally adjusted series) gave intervals that were too narrow on flat data; the joint version covers about 90–95%. |
| Dependable seasonality needs p < 0.05 and consistency ≥ 0.5 | A pattern can be significant overall but not repeat across years. |
| Minimum group sizes before labelling | A 3-line group produced a very narrow interval and was wrongly called "underperforming". |
| `dashboard_logic.py` separate from Streamlit | The logic can be tested without a browser. |
| Database holds the raw CSV rows, cleaning stays in pandas | One cleaning pipeline for both sources, so results cannot differ. A test checks the cleaned data is identical. |
| Database is optional, with a visible fallback to the CSV | The hosted demo and CI never depend on a server. |
| Database logic is tested on SQLite | Same code path, no server needed in CI; only the one `create_engine` call is PostgreSQL-specific. |
| Statistics implemented with numpy/scipy | Avoids heavier dependencies (e.g. statsmodels) for a few functions. |

## Testing

- Tests use small synthetic data frames, so they need no CSV and run in CI.
- Tests fail on any warning, so deprecated calls get fixed.
- A drift test checks the data dictionary against the code.
- Leakage tests were checked by deliberately introducing a leak and confirming they failed.
- Automated runs happen via GitHub Actions (`.github/workflows/tests.yml`).

## Known limitations

- Results quoted during development came from synthetic data. Run the notebooks and `train_models.py` on the real file before stating any findings.
- Library minimum versions in `requirements.txt` were not tested on older releases.
- Streamlit rendering is not covered by automated tests.
- The Superstore dataset's licence and origin should be stated in the README before publishing.
- All findings are associations in historical data, not causal effects or forecasts.

## Extending the project

- **New metric:** add a function to `analysis.py` with a test, then use it in a notebook and in `dashboard_logic.py`.
- **New dashboard page:** add logic and tests in `dashboard_logic.py`, then a page function in `streamlit_app.py` and an entry in `PAGES`.
- **New model feature:** add it in `features.py` and add a leakage test for it.
- **New column:** add it to `docs/data_dictionary.md`; the drift test fails until you do.
