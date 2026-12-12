"""
tracking.py  -  read things back from MLflow (used by the dashboard and by predict.py)

    runs_table()        all runs of the experiment as a DataFrame (like the table in the MLflow UI)
    best_final_run()    the best "best-model" run (lowest validation RMSE)
    load_logged_model() load the model that was LOGGED to MLflow (not a file in the project folder)
    predict_price()     raw house -> dollars, with the logged model and the logged preprocessing
"""
import json
import socket
import subprocess
import sys

import mlflow
import pandas as pd
import torch
from mlflow import MlflowClient

from config import (MLFLOW_ARTIFACT_ROOT, MLFLOW_EXPERIMENT, MLFLOW_TRACKING_URI,   # CHANGED (MLFLOW_ARTIFACT_ROOT added)
                    MLFLOW_UI_URL, REGISTERED_MODEL_NAME)
from ml.data import Preprocessor


def connect():
    """Point MLflow at our database. Returns (client, experiment or None)."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    # CHANGED: on the cloud, create the experiment with a writable artifact folder
    if MLFLOW_ARTIFACT_ROOT and mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT) is None:
        mlflow.create_experiment(MLFLOW_EXPERIMENT, artifact_location=MLFLOW_ARTIFACT_ROOT)
    return MlflowClient(), mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT)


def has_runs():
    client, exp = connect()
    return exp is not None and len(client.search_runs([exp.experiment_id], max_results=1)) > 0


def runs_table():
    """All runs, best validation RMSE first. Columns: run_id, name, stage, params.*, metrics.*"""
    client, exp = connect()
    if exp is None:
        return pd.DataFrame()
    df = mlflow.search_runs(experiment_ids=[exp.experiment_id], order_by=["metrics.val_rmse ASC"])
    if df.empty:
        return df
    df["name"] = df["tags.mlflow.runName"]
    df["stage"] = df["tags.stage"]
    df["parent_run_id"] = df.get("tags.mlflow.parentRunId")
    return df


def best_final_run():
    """The 'best-model' run with the lowest validation RMSE (several if the experiment was run more than once)."""
    df = runs_table()
    if df.empty or "stage" not in df:
        return None
    final = df[df["stage"] == "final"].dropna(subset=["metrics.val_rmse"])
    return None if final.empty else final.sort_values("metrics.val_rmse").iloc[0]


def metric_history(run_id, key):
    """One metric over the epochs (what the MLflow UI draws as a curve)."""
    client, _ = connect()
    points = client.get_metric_history(run_id, key)
    return pd.DataFrame({"epoch": [m.step for m in points], key: [m.value for m in points]}).sort_values("epoch")


def curves(run_id):
    """train_loss and val_loss per epoch for one run."""
    train, val = metric_history(run_id, "train_loss"), metric_history(run_id, "val_loss")
    return train.merge(val, on="epoch")


def list_artifacts(run_id, path=None):
    """Flat list of every artifact file of a run: [(path, size_bytes)]."""
    client, _ = connect()
    out = []
    for item in client.list_artifacts(run_id, path):
        if item.is_dir:
            out += list_artifacts(run_id, item.path)
        else:
            out.append((item.path, item.file_size))
    return out


def artifact_location(run_id):
    client, _ = connect()
    return client.get_run(run_id).info.artifact_uri


def search_space_of_study():
    """The ranges that were given to Optuna (logged as a parameter of the latest tuning-study run)."""
    df = runs_table()
    if df.empty or "stage" not in df:
        return {}
    study = df[df["stage"] == "study"]
    if study.empty or "params.search_space" not in study:
        return {}
    return json.loads(study.sort_values("start_time", ascending=False).iloc[0]["params.search_space"])


# ---------------------------------------------------------------- load the LOGGED model and predict
def load_logged_model(run_id):
    """Load model + preprocessing from MLflow (runs:/<run_id>/model). Returns (model, preprocessor)."""
    connect()
    model = mlflow.pytorch.load_model(f"runs:/{run_id}/model")
    if not isinstance(model, torch.nn.Module) and hasattr(model, "module"):
        model = model.module()                     # model saved in "pt2" export format -> plain module
    model.eval()                                   # dropout OFF for predictions
    path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="preprocessing/preprocessor.json")
    return model, Preprocessor.load(path)


def predict_price(model, preprocessor, houses):
    """houses: DataFrame with the raw house columns -> predicted prices in dollars (numpy array)."""
    x = torch.as_tensor(preprocessor.transform(houses), dtype=torch.float32)     # [n, n_features]
    with torch.no_grad():                                                        # prediction, not training
        z = model(x).numpy().ravel()                                             # standardised log price
    return preprocessor.decode_target(z)


def registry_info():
    """Registered model versions and aliases (the 'final model' in the MLflow model registry)."""
    client, _ = connect()
    try:
        model = client.get_registered_model(REGISTERED_MODEL_NAME)
    except Exception:
        return None
    versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    return {"name": model.name, "aliases": dict(model.aliases),
            "versions": [{"version": v.version, "run_id": v.run_id} for v in versions]}


# ---------------------------------------------------------------- MLflow UI
def ui_is_running(port=5000):
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def start_ui(port=5000):
    """Start `mlflow ui` in the background (same as run_mlflow.bat). Returns the URL."""
    if not ui_is_running(port):
        subprocess.Popen([sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", MLFLOW_TRACKING_URI,
                          "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return MLFLOW_UI_URL


def run_by_id(run_id):
    """One row of runs_table() for a run id (or None)."""
    df = runs_table()
    if df.empty:
        return None
    match = df[df["run_id"] == run_id]
    return None if match.empty else match.iloc[0]