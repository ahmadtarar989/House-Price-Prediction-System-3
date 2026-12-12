"""
tune.py  -  the whole Phase-3 experiment: train, tune with Optuna, track EVERYTHING with MLflow

    python train.py                 (or  python main.py train)

Three kinds of runs are created in the MLflow experiment:

  1. baseline-overfit   big network, no regularisation, no early stopping -> shows overfitting
  2. tuning-study       the parent run of the Optuna study; every Optuna trial is a CHILD run
  3. best-model         the best hyperparameters trained again; this run also logs the test metric,
                        the plots and the model itself (and registers it in the MLflow model registry)

Rules that keep the result honest
  - hyperparameters are chosen by the VALIDATION set only
  - the TEST set is used once per reported model, never for choosing anything
  - preprocessing is fitted on the train rows only (ml/data.py)
"""
import json
import tempfile
from pathlib import Path

import mlflow
import optuna
import pandas as pd
import torch
from mlflow import MlflowClient
from mlflow.models import infer_signature

from config import (BASE_DIR, BASELINE_PARAMS, MAX_EPOCHS, MLFLOW_ARTIFACT_DIR, MLFLOW_EXPERIMENT,
                    MLFLOW_TRACKING_URI, N_TRIALS, PATIENCE, REGISTERED_MODEL_NAME, SEARCH_SPACE, SEED)
from ml import plots
from ml.data import build_data, make_loader
from ml.train import analyze_overfitting, evaluate, fit


# ---------------------------------------------------------------- MLflow set-up
def setup_mlflow():
    """Runs go to a local SQLite file (mlflow.db), artifacts to the folder mlartifacts/."""
    MLFLOW_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT) is None:
        mlflow.create_experiment(MLFLOW_EXPERIMENT, artifact_location=MLFLOW_ARTIFACT_DIR.as_uri())
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


# ---------------------------------------------------------------- small logging helpers
def _log_epoch(epoch, record):
    """Called after every epoch: one point on the loss curves in the MLflow UI."""
    mlflow.log_metrics({"train_loss": record["train_loss"], "val_loss": record["val_loss"],
                        "val_rmse_epoch": record["val_rmse"]}, step=epoch)


def _common_params(bundle, max_epochs, patience, early_stopping):
    mlflow.log_params({**bundle.info, "seed": SEED, "optimizer": "AdamW", "loss_fn": "MSELoss",
                       "activation": "ReLU", "max_epochs": max_epochs,
                       "early_stopping": early_stopping, "patience": patience if early_stopping else 0,
                       "torch_version": torch.__version__})


def _summary_metrics(prefix, m):
    return {f"{prefix}_rmse": m["rmse"], f"{prefix}_mae": m["mae"], f"{prefix}_r2": m["r2"],
            f"{prefix}_mape": m["mape"], f"{prefix}_loss": m["loss"]}


def _log_history(history):
    """The loss curves as a CSV file (artifact) next to the metrics."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "training_history.csv"
        pd.DataFrame(history).to_csv(path, index=False)
        mlflow.log_artifact(str(path), artifact_path="history")


def _log_overfit(history):
    a = analyze_overfitting(history)
    mlflow.log_metrics({"best_epoch": a["best_epoch"], "epochs_run": a["last_epoch"],
                        "overfit_val_rise_pct": a["val_rise_pct"], "overfit_gap": a["gap_last"],
                        "train_loss_final": a["train_loss_last"]})
    return a


def _suggest(trial):
    """Turn SEARCH_SPACE (config.py) into Optuna suggestions."""
    params = {}
    for name, spec in SEARCH_SPACE.items():
        if spec["type"] == "int":
            params[name] = trial.suggest_int(name, spec["low"], spec["high"])
        elif spec["type"] == "float":
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        else:
            params[name] = trial.suggest_categorical(name, spec["choices"])
    return params


def _notify(progress, **event):
    if progress is not None:
        progress(event)


# ---------------------------------------------------------------- run 1: baseline (overfits on purpose)
def run_baseline(bundle, max_epochs, progress=None):
    _notify(progress, stage="baseline", message="Training the baseline (no regularisation) ...")
    test_loader = make_loader(bundle.test, 1024, shuffle=False)
    with mlflow.start_run(run_name="baseline-overfit") as run:
        mlflow.set_tags({"stage": "baseline",
                         "note": "big network, no dropout, no weight decay, no early stopping"})
        mlflow.log_params(BASELINE_PARAMS)
        _common_params(bundle, max_epochs, PATIENCE, early_stopping=False)

        result = fit(BASELINE_PARAMS, bundle, max_epochs=max_epochs, early_stopping=False, on_epoch=_log_epoch)
        criterion = torch.nn.MSELoss()
        decode = bundle.preprocessor.decode_target
        val, _, _ = evaluate(result.model, make_loader(bundle.val, 1024, False), criterion, decode)
        test, _, _ = evaluate(result.model, test_loader, criterion, decode)   # last-epoch weights
        mlflow.log_metrics({**_summary_metrics("val", val), **_summary_metrics("test", test)})
        analysis = _log_overfit(result.history)
        mlflow.log_figure(plots.loss_curves(result.history, "Baseline: train vs validation loss",
                                            analysis["best_epoch"]), "plots/loss_curves.png")
        _log_history(result.history)
    return {"run_id": run.info.run_id, "val": val, "test": test, "analysis": analysis}


# ---------------------------------------------------------------- run 2: Optuna study (trials = child runs)
def run_study(bundle, n_trials, max_epochs, patience, progress=None):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    values, best_so_far = [], []

    def objective(trial):
        params = _suggest(trial)
        with mlflow.start_run(run_name=f"trial-{trial.number + 1:02d}", nested=True) as child:
            mlflow.set_tag("stage", "trial")
            mlflow.log_params(params)
            _common_params(bundle, max_epochs, patience, early_stopping=True)
            result = fit(params, bundle, max_epochs=max_epochs, patience=patience, on_epoch=_log_epoch)
            best = result.history[result.best_epoch - 1]                 # weights of the best epoch
            mlflow.log_metrics({"val_rmse": best["val_rmse"], "val_mae": best["val_mae"],
                                "val_r2": best["val_r2"], "val_loss": best["val_loss"]})
            _log_overfit(result.history)
            trial.set_user_attr("run_id", child.info.run_id)
        return best["val_rmse"]                                          # Optuna minimises this

    def after_trial(study, trial):
        values.append(trial.value)
        best_so_far.append(min(values))
        _notify(progress, stage="trial", number=len(values), total=n_trials, value=trial.value,
                best=study.best_value, message=f"Trial {len(values)}/{n_trials}: validation RMSE ${trial.value:,.0f}")

    with mlflow.start_run(run_name="tuning-study") as parent:
        mlflow.set_tags({"stage": "study", "tuner": "Optuna TPE"})
        mlflow.log_params({"n_trials": n_trials, "sampler": "TPE", "objective": "minimise val_rmse",
                           "max_epochs": max_epochs, "patience": patience,
                           "search_space": json.dumps(SEARCH_SPACE)})
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=n_trials, callbacks=[after_trial])

        mlflow.log_metrics({"best_val_rmse": study.best_value, "best_trial": study.best_trial.number + 1})
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_figure(plots.trial_history(values, best_so_far), "plots/optuna_history.png")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trials.csv"
            study.trials_dataframe().to_csv(path, index=False)
            mlflow.log_artifact(str(path), artifact_path="optuna")
    return study, parent.info.run_id


# ---------------------------------------------------------------- run 3: best model (test metric, plots, model)
def run_final(bundle, best_params, best_trial, max_epochs, patience, study_run_id, baseline_run_id, progress=None):
    _notify(progress, stage="final", message="Training the best model again and logging it ...")
    criterion = torch.nn.MSELoss()
    decode = bundle.preprocessor.decode_target
    with mlflow.start_run(run_name=f"best-model (trial {best_trial})") as run:
        mlflow.set_tags({"stage": "final", "best_trial": str(best_trial),
                         "study_run_id": study_run_id, "baseline_run_id": baseline_run_id,
                         "note": "best Optuna hyperparameters, trained again with the same seed"})
        mlflow.log_params(best_params)
        _common_params(bundle, max_epochs, patience, early_stopping=True)

        result = fit(best_params, bundle, max_epochs=max_epochs, patience=patience, on_epoch=_log_epoch)
        model = result.model
        val, _, _ = evaluate(model, make_loader(bundle.val, 1024, False), criterion, decode)
        test, z_true, z_pred = evaluate(model, make_loader(bundle.test, 1024, False), criterion, decode)
        mlflow.log_metrics({**_summary_metrics("val", val), **_summary_metrics("test", test)})
        analysis = _log_overfit(result.history)

        # ---- artifacts: plots, history, preprocessing, data summary
        mlflow.log_figure(plots.loss_curves(result.history, "Best model: train vs validation loss",
                                            result.best_epoch), "plots/loss_curves.png")
        mlflow.log_figure(plots.predicted_vs_actual(decode(z_true), decode(z_pred), "Test set: predicted vs actual"),
                          "plots/pred_vs_actual.png")
        _log_history(result.history)
        with tempfile.TemporaryDirectory() as tmp:
            pre_path = Path(tmp) / "preprocessor.json"
            bundle.preprocessor.save(pre_path)
            mlflow.log_artifact(str(pre_path), artifact_path="preprocessing")
        mlflow.log_dict({**bundle.info, "features": bundle.preprocessor.feature_names}, "data/data_summary.json")

        # ---- the model itself (PyTorch flavour) + signature + example, registered in the model registry
        example = bundle.val.x[:5].numpy()
        model.eval()
        with torch.no_grad():
            signature = infer_signature(example, model(torch.as_tensor(example)).numpy())
        log_args = dict(name="model", signature=signature, input_example=example,
                        registered_model_name=REGISTERED_MODEL_NAME, code_paths=[str(BASE_DIR / "ml")])
        try:        # normal nn.Module (pickle) format, so load_model() gives back a model we can call .eval() on
            info = mlflow.pytorch.log_model(model, serialization_format="pickle", **log_args)
        except TypeError:                                    # older MLflow without this argument
            info = mlflow.pytorch.log_model(model, **log_args)
        try:                                                 # alias "champion" -> models:/house-price-net@champion
            version = getattr(info, "registered_model_version", None)
            if version:
                MlflowClient().set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", str(version))
        except Exception:
            pass
    return {"run_id": run.info.run_id, "val": val, "test": test, "analysis": analysis,
            "best_epoch": result.best_epoch, "stopped_epoch": result.stopped_epoch}


# ---------------------------------------------------------------- the whole experiment
def run_experiment(n_trials=N_TRIALS, max_epochs=MAX_EPOCHS, patience=PATIENCE, progress=None):
    """Baseline -> Optuna study -> best model. `progress(event_dict)` is optional (used by the dashboard)."""
    setup_mlflow()
    bundle = build_data()
    _notify(progress, stage="data", message=f"{bundle.info['data_rows']:,} rows: {bundle.info['n_train']:,} train / "
                                            f"{bundle.info['n_val']:,} validation / {bundle.info['n_test']:,} test, "
                                            f"{bundle.info['n_features']} input features")
    baseline = run_baseline(bundle, max_epochs, progress)
    study, study_run_id = run_study(bundle, n_trials, max_epochs, patience, progress)
    final = run_final(bundle, study.best_params, study.best_trial.number + 1, max_epochs, patience,
                      study_run_id, baseline["run_id"], progress)
    summary = {"data": bundle.info, "baseline": baseline, "study_run_id": study_run_id,
               "best_params": study.best_params, "best_trial": study.best_trial.number + 1,
               "best_trial_val_rmse": study.best_value, "final": final, "n_trials": n_trials}
    _notify(progress, stage="done", message="Experiment finished", summary=summary)
    return summary
