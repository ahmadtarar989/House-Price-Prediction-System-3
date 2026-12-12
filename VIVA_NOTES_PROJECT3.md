# Viva notes - Project 3: PyTorch + MLflow (simple language)

Open the dashboard pages **Model**, **Experiments** and the **MLflow UI** during the viva. Every number there comes from your own run.

## 1. Data and model (1 mark)
- **Dataset** (`ml/data.py: HouseDataset`): knows how many houses (`__len__`) and returns house *i* (`__getitem__`) as (features, target).
- **DataLoader**: calls the dataset many times, stacks the rows into a batch tensor, reshuffles the training rows every epoch.
- **Splits**: train (learn the weights), validation (choose settings, early stopping), test (final score, used once). Random, seed 42.
  Preprocessing (mean/std, zip codes) is fitted on train only, otherwise information from validation/test leaks in.
- **Shapes** (Model page, "Network and tensor shapes" tab, real batch): `[B, F]` input -> `Linear` -> `[B, hidden]` -> `ReLU`/`Dropout` same shape -> ... -> `Linear` -> `[B, 1]`.
  B = batch size, F = 11 numbers + one-hot zip columns.
- **Loss**: `MSELoss` because it is a regression (distance between numbers). Target is log(price) standardised: relative errors, stable start.
  Not cross-entropy: that is for classes.

## 2. Training loop (1 mark)
`zero_grad` clear old gradients -> forward -> loss -> `backward` (gradients for every weight) -> `step` (update weights).
- Forget `zero_grad()`: gradients add up over batches (the Model page demo shows the gradient doubling), the update is wrong.
- `model.eval()`: turns Dropout off, so predictions use the whole network and are repeatable (demo: same batch twice gives identical output).
- `torch.no_grad()`: no graph for backward is built; we do not learn in validation; saves memory/time; predictions are not changed.
- Training loss is measured with dropout on, so it is a bit higher than validation loss early on. That is normal.

## 3. Hyperparameter tuning (1 mark)
Tuned with Optuna (TPE sampler): `n_layers` 1-3, `hidden_units` 32/64/128/256, `dropout` 0-0.5, `learning_rate` 1e-4 to 1e-2 (log), `weight_decay` 1e-6 to 1e-2 (log),
`batch_size` 32/64/128/256. Number of runs: the trials number (default 20) child runs, plus baseline, study and final = trials + 3.
Reason for each range: see the table on the Train and tune page. Best values: Experiments page, tab "Hyperparameter tuning" (and the MLflow UI).
The best trial is the one with the lowest **validation RMSE**; log scale for learning rate / weight decay because useful values differ by factors of 10.

## 4. MLflow tracking (1 mark)
- UI: `run_mlflow.bat` (http://127.0.0.1:5000), experiment `house-price-pytorch`. Sort by `val_rmse`, tick runs and press Compare.
- Parameters = settings you chose; metrics = numbers measured (curves via `step=epoch`); artifacts = files (plots, CSV, preprocessing JSON, model).
- Artifacts are stored in `mlartifacts/<run id>/artifacts` (the model in `mlartifacts/models/...`); runs and metrics in `mlflow.db`.
- Load the logged model and predict: Predict page, or `python predict.py` (`mlflow.pytorch.load_model("runs:/<run id>/model")` + the logged `preprocessor.json`).
- Best run: the `best-model` run. Its validation RMSE equals that of its Optuna trial (same seed, trained again), and it is the lowest of all runs.

## 5. Results (1 mark)
- Test metric of the best run: test RMSE / MAE / R2 on the Experiments page (RMSE = typical error in dollars, R2 = share of price variation explained).
- Overfitting: in the **baseline** the train loss keeps falling while the validation loss rises after its best epoch (loss-curve chart + the generated finding).
- What was done: dropout, weight decay, a tuned network size, and early stopping with restore of the best epoch. The test score of the best model is compared with the baseline.
- Why validation chooses and test only reports: choosing with the test set would make the final score optimistic.

## Extra: changes made to Project 2 for this project
The API sends 6 more house columns (floors, waterfront, view, condition, grade, area above ground); they pass through the same ETL steps and Pydantic checks.
Leakage is avoided on purpose: `price_per_sqft` and `price_outlier` are not model inputs.
