# House Price Prediction System

**Phase 01: ETL + EDA (Streamlit dashboard)  |  Phase 3: PyTorch + MLflow (this version)**

Phase 3 section: see "Project 3: PyTorch + MLflow" at the end of this file.

## 1. Objective
Download housing listings from an API, clean and validate them, store the result as a CSV
file, and explore it with statistics and plots. The clean data prepares for a price model in a later phase.

## 2. Scope
Included: Extract (API), Transform (pandas), Validate (Pydantic), Load (CSV), EDA, Streamlit dashboard.
Not included: machine learning, prediction, deployment.

## 3. Technologies (all of them are used)
| Library | Used for |
|---|---|
| requests | calling the API (headers, query parameters, status codes, retry) |
| pydantic-settings | reading the API key and settings from `.env` (`config.py`) |
| pandas | DataFrame, cleaning, `to_csv` / `read_csv`, groupby |
| numpy | IQR outliers (`np.percentile`), `np.where`, `np.clip` |
| pydantic | `ListingRecord` model with `Field` constraints |
| matplotlib | EDA plots |
| streamlit | dashboard |

## 4. Setup
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```
Open the file **`.env`** and replace `your_api_key_here` with your real API key:
```
API_KEY=your_real_key
```
`.env` is in `.gitignore`, so the key is never uploaded to GitHub.
`.env.example` shows every setting that can be changed (city, state, number of records...).

## 5. Run
```bash
streamlit run app.py     # dashboard, click "Run pipeline"
python main.py           # same pipeline in the terminal (ETL + EDA findings)
python main.py etl       # only ETL
python main.py eda       # only EDA (needs the CSV from the ETL)
```

## 6. Project structure
```
House-Price-Prediction-System/
├── .env                      API key (private)
├── .env.example              template of all settings
├── config.py                 pydantic-settings Settings class + file paths
├── main.py                   runs ETL (and EDA) from the terminal
├── app.py                    Streamlit dashboard
├── utils.py                  NumPy IQR helper
├── etl/   extract.py  transform.py  validate.py  load.py
├── models/schemas.py         Pydantic ListingRecord
├── eda/analysis.py           EDA questions, statistics, plots
├── data/processed/           cleaned_listings.csv, rejected_records.csv   (created by the run)
└── outputs/etl_report.json   numbers shown in the dashboard             (created by the run)
```

## 7. The API request
```
GET {API_BASE_URL}{API_ENDPOINT}?city=Austin&state=TX&status=Active&limit=500&offset=0
Header:  X-Api-Key: <your key>
```
| Query parameter | Meaning |
|---|---|
| city, state | which area to search |
| status | Active listings only |
| limit | rows per request (max 500) |
| offset | how many rows to skip (used to read the next page) |

| Status | What the code does (`etl/extract.py`) |
|---|---|
| 200 | read the JSON |
| 401 / 403 | stop: key wrong or no access |
| 404 | stop: wrong URL |
| 429 | wait (`Retry-After` header or 2, 4, 8 s) and retry |
| 500 / 502 / 503 / 504 | wait and retry, up to `max_retries` (3) times |

The default settings are for the RentCast sale-listings API. Another API can be used by changing
`API_BASE_URL`, `API_ENDPOINT`, `API_KEY_HEADER` in `.env` and the column mapping in `config.py` / `transform.py`.

## 8. ETL steps
1. **Extract**: call the API, page through the results, keep the columns we need.
2. **Transform**: fix types, remove duplicates (identical rows and repeated ids), drop rows without id / price / area / date,
   fill other gaps (median / most common value), add `property_age` and `price_per_sqft`, flag price outliers.
   Every step logs what was done, why, and the row count before and after.
3. **Validate**: each row is checked by `ListingRecord`; rejected rows are saved with the reason.
4. **Load**: `to_csv(index=False)`. The file is replaced on every run, so a re-run adds no duplicates.

## 9. EDA
Each question has a statistic, a plot, and a finding written from the real numbers:
price distribution, size vs price, property type vs price, zip code vs price, bedrooms vs price, outliers.
The **Live query** tab answers a new question with a pandas filter + groupby and shows the code.

## 10. Future phases
Feature selection and model training (scikit-learn), evaluation, prediction page, deployment.

## 8. Own FastAPI server (all 56 CSV files)

`api_server.py` is our own API. It automatically loads every CSV file from `data/raw/`:
the original 6 CSV files plus the 50 added datasets (56 files total). It combines them,
then returns a random sample of 3,000 to 10,000 rows on each new pipeline run.
All source CSVs must have the same 15 columns. The API report records which files contributed
rows to the sample.

```
pip install -r requirements.txt
python generate_key.py                              # creates your own API key in .env
python -m uvicorn api_server:app --port 8000        # terminal 1 (or run_api.bat)
streamlit run app.py   (or python main.py)          # terminal 2 -> Run pipeline
```
Docs: http://127.0.0.1:8000/docs  -  the CSV used in a run is saved in `outputs/etl_report.json` (`extract.source_file`).


### Random data on every ETL run

The local API reads all CSV files from `data/raw/` when the API server starts. At the start of each new ETL extraction (first request with `offset=0`), it shuffles the combined data, keeps one row per unique house `id`, and selects a fresh random sample (3,000–10,000 rows, depending on available unique IDs). The selected sample remains fixed while pagination downloads its pages. A later ETL run selects a different sample. The transform step also removes repeated IDs as a safety check.

**Important:** the 50 added CSVs were created by sampling from the original dataset, so they increase the number of source files and repeated rows, not the number of genuinely unique houses. The available source data contains about 21,436 unique house IDs.

## Dashboard (new look)

`streamlit run app.py` ab 4 pages kholta hai: **Overview**, **Pipeline**, **Insights**, **Explorer**.

| File | Kaam |
|---|---|
| `app.py` | Pages, sidebar buttons (Run pipeline, Reload data, Download CSV / report) |
| `ui.py` | Colours, CSS, KPI cards, pipeline stepper |
| `charts.py` | Interactive Plotly charts (hover, zoom) |
| `.streamlit/config.toml` | Theme (colours, font) |
| `assets/logo.svg` | Sidebar logo |

Naya package: `pip install plotly` (ya `pip install -r requirements.txt`).

Colour theme: sidebar > Appearance > Colour theme (Teal, Ocean, Forest, Sunset, Rose, Violet).
Link se bhi: `http://localhost:8501/?theme=Ocean`


---

# Project 3: PyTorch + MLflow

Train and tune a PyTorch model on the cleaned listings from the ETL pipeline (Project 2) and track every experiment,
parameter, metric and the final model with MLflow. Tuning uses Optuna.

## What was added or changed compared with Project 2

| Part | Change |
|---|---|
| `api_server.py`, `etl/*`, `models/schemas.py`, `config.py` | The API now also sends `floors, waterfront, view, condition, grade, sqftAbove` (they exist in the source CSVs). They flow through extract, transform and the Pydantic `ListingRecord` (optional fields with range checks) into the cleaned CSV. If an API does not send them, the ETL still works. |
| `ml/` (new) | `data.py` (split, preprocessing, Dataset, DataLoader), `model.py` (nn.Module, shape trace), `train.py` (training loop, early stopping, overfitting check), `tune.py` (Optuna + MLflow), `tracking.py` (read runs, load the logged model), `plots.py` |
| `train.py`, `predict.py` (new) | Terminal entry points: train/tune/track, and predict with the model loaded from MLflow |
| `pages_ml.py` (new), `app.py` | 4 new dashboard pages: Model, Train and tune, Experiments, Predict |
| `config.py` | Phase 3 settings: features, split, search space, MLflow location |
| `requirements.txt` | + torch, mlflow, optuna |

## Run order
```bash
pip install -r requirements.txt
python generate_key.py                        # once (creates .env)
python -m uvicorn api_server:app --port 8000  # terminal 1
python main.py etl                            # terminal 2: new cleaned_listings.csv (has the new columns)
python train.py                               # train + tune + track (about 1-3 minutes)
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000    # or run_mlflow.bat
streamlit run app.py                          # pages Model / Train and tune / Experiments / Predict
python predict.py                             # live prediction from the model LOGGED in MLflow
```
`cleaned_listings.csv` is already included, so `python train.py` works immediately. Do not re-run the ETL between
training and your viva: it takes a new random sample, so you would have to train again (the data fingerprint
`data_md5` logged in every run shows which data a model saw).

## Pipeline of the model
1. **Data** (`ml/data.py`): CSV -> random split 70/15/15 (seed 42) -> `Preprocessor` fitted on the train rows only
   (log1p for skewed sizes, standardisation, one-hot zip code) -> `HouseDataset` -> `DataLoader`.
   Target = standardised log(price). `price_per_sqft` and `price_outlier` are NOT inputs (they are calculated from the
   price = leakage); `days_on_market` is a random number made by our API.
2. **Model** (`ml/model.py`): `HousePriceNet`: n x (Linear, ReLU, Dropout), then Linear to 1 output.
3. **Loss / optimiser**: `nn.MSELoss`, `AdamW` (learning rate and weight decay are tuned).
4. **Training loop** (`ml/train.py`): `zero_grad, forward, loss, backward, step`; validation with `model.eval()` and `torch.no_grad()`;
   early stopping on validation loss (best weights restored).
5. **Tuning** (`ml/tune.py`): Optuna TPE, 20 trials (default), 6 hyperparameters (ranges in `config.py`), objective = validation RMSE in dollars.
6. **Tracking** (MLflow experiment `house-price-pytorch`):

| Run | What it is |
|---|---|
| `baseline-overfit` | big network, no dropout / weight decay / early stopping: shows overfitting |
| `tuning-study` | parent run of the Optuna study; each trial `trial-01 ...` is a child run |
| `best-model (trial N)` | best hyperparameters trained again (same seed gives the same validation result as the trial); logs the test metrics, plots, preprocessing, and the model (also registered as `house-price-net`, alias `champion`) |

Logged per run: parameters (hyperparameters, data fingerprint, split sizes, seed ...), metrics (`train_loss`, `val_loss` per epoch;
`val_*`, `test_*` summary), artifacts (`plots/loss_curves.png`, `plots/pred_vs_actual.png`, `history/training_history.csv`,
`preprocessing/preprocessor.json`, `data/data_summary.json`, optuna `trials.csv`) and the model.
Runs and metrics live in `mlflow.db`, files in `mlartifacts/` (both are in `.gitignore`).

Honest evaluation: hyperparameters and the "best run" are chosen with the **validation** set; the **test** set is evaluated once per reported model.
