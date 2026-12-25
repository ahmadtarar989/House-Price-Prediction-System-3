"""
pages_ml.py  -  dashboard pages of Phase 3 (PyTorch + MLflow)

    Model          Dataset / DataLoader / splits, the network and its tensor shapes, the training loop
    Train and tune run the Optuna experiment (everything is logged to MLflow)
    Experiments    results, overfitting, tuning, MLflow runs / artifacts / registry
    Predict        load the LOGGED model from MLflow and predict a price

Every number on these pages is read from the data or from MLflow, nothing is typed in by hand.
Registered in app.py.
"""
import inspect
import math

import mlflow
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from torch import nn

import ui
from config import (BASELINE_PARAMS, CATEGORICAL_FEATURES, EXCLUDED_COLUMNS, LOG_FEATURES, MAX_EPOCHS,
                    MLFLOW_ARTIFACT_DIR, MLFLOW_EXPERIMENT, MLFLOW_TRACKING_URI, MLFLOW_UI_URL, N_TRIALS,
                    NUMERIC_FEATURES, PATIENCE, PROCESSED_CSV, SEARCH_SPACE, SEED, SPLIT)
from ml import tracking
from ml.data import HouseDataset, build_data, load_dataset, make_loader
from ml.model import HousePriceNet, build_model, count_parameters, trace_shapes
from ml.train import analyze_overfitting, evaluate, train_one_epoch
from ml.tune import run_experiment

DEFAULT_PARAMS = {"n_layers": 2, "hidden_units": 64, "dropout": 0.2, "learning_rate": 1e-3,
                  "weight_decay": 1e-4, "batch_size": 64}

WHY_RANGE = {
    "n_layers": "Depth. The table has about a dozen inputs, so 3 hidden layers are already plenty; 1 is the simplest model.",
    "hidden_units": "Width of each layer. Too small can underfit, too large memorises a few thousand training rows.",
    "dropout": "Share of neurons switched off while training. 0 = off, 0.5 = half; above 0.5 the network learns too slowly.",
    "learning_rate": "Step size of the optimiser. Log scale because useful values differ by factors of 10; "
                     "too small is slow, too large makes the loss jump.",
    "weight_decay": "Penalty that keeps the weights small (fights overfitting). Log scale; the baseline uses 0.",
    "batch_size": "Rows per update. Small = many noisy updates, large = few smooth updates per epoch.",
}


# ---------------------------------------------------------------- shared helpers
@st.cache_resource(show_spinner="Preparing the data ...")
def _bundle(file_stamp):
    """Split + preprocessing + datasets. Rebuilt only when the CSV changes."""
    return build_data()


def _bundle_or_stop():
    if not PROCESSED_CSV.exists():
        ui.page_header("No data yet", "The model needs the cleaned CSV from the ETL pipeline.")
        ui.empty_state("Click Run pipeline in the sidebar (or run python main.py etl) and come back.")
        st.stop()
    try:
        return _bundle(PROCESSED_CSV.stat().st_mtime)
    except ValueError as exc:
        ui.page_header("Data needs an update", "")
        st.error(str(exc))
        st.stop()


def _money(x):
    return f"${float(x):,.0f}"


def _best_or_none():
    return tracking.best_final_run() if tracking.has_runs() else None


def _params_of(run):
    """Hyperparameters of a run row (from the params.* columns of the runs table)."""
    out = {}
    for name in SEARCH_SPACE:
        value = run.get(f"params.{name}")
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return None
        out[name] = float(value) if name in ("dropout", "learning_rate", "weight_decay") else int(float(value))
    return out


def _curve_figure(curves, title, best_epoch=None, height=320):
    p = ui.palette()
    fig = go.Figure()
    fig.add_scatter(x=curves["epoch"], y=curves["train_loss"], name="train loss", line=dict(color=p["brand"], width=2))
    fig.add_scatter(x=curves["epoch"], y=curves["val_loss"], name="validation loss", line=dict(color=p["warm"], width=2))
    if best_epoch:
        fig.add_vline(x=best_epoch, line_dash="dash", line_color=p["bad"],
                      annotation_text=f"best epoch {best_epoch}", annotation_font_color=p["bad"])
    fig.update_layout(title=dict(text=title, font=dict(size=14)))
    fig.update_xaxes(title="epoch")
    fig.update_yaxes(title="loss (MSE)")
    return ui.style(fig, height=height, legend=True)


def _history_from_curves(curves):
    return [{"epoch": int(r.epoch), "train_loss": r.train_loss, "val_loss": r.val_loss} for r in curves.itertuples()]


def _code(obj):
    st.code(inspect.getsource(obj), language="python")


def _network_figure(weights, n_zip):
    """Draw the network: circles = neurons, lines = weights (colour = sign, thickness = size).
    weights: the weight matrices of the Linear layers, each with shape [neurons_out, neurons_in]."""
    p = ui.palette()
    max_shown = 10                                        # big layers are cut so the picture stays readable
    n_num = len(NUMERIC_FEATURES)

    # input layer: every number is one circle, all one-hot zip columns together are one circle
    first = weights[0]
    first = np.hstack([first[:, :n_num], first[:, n_num:].mean(axis=1, keepdims=True)])
    matrices = [first] + list(weights[1:])
    sizes = [first.shape[1]] + [w.shape[0] for w in matrices]
    shown = [sizes[0]] + [min(s, max_shown) for s in sizes[1:]]
    ys = [np.linspace(1, 0, n) if n > 1 else np.array([0.5]) for n in shown]

    fig = go.Figure()
    # lines between neighbouring layers, grouped by sign and strength (much faster than one trace per line)
    groups = {(positive, level): ([], []) for positive in (True, False) for level in range(3)}
    for layer, matrix in enumerate(matrices):
        part = matrix[:shown[layer + 1], :shown[layer]]
        top = float(np.abs(part).max()) or 1.0
        for j in range(part.shape[0]):
            for i in range(part.shape[1]):
                value = float(part[j, i])
                level = min(int(abs(value) / top * 3), 2)
                x, y = groups[(value >= 0, level)]
                x += [layer, layer + 1, None]
                y += [float(ys[layer][i]), float(ys[layer + 1][j]), None]
    for (positive, level), (x, y) in groups.items():
        fig.add_scatter(x=x, y=y, mode="lines", hoverinfo="skip", opacity=(0.18, 0.45, 0.85)[level],
                        line=dict(color=p["brand"] if positive else p["warm"], width=(0.6, 1.4, 2.6)[level]))

    # neurons
    input_names = list(NUMERIC_FEATURES) + [f"zip code ({n_zip} columns)"]
    for layer, n in enumerate(shown):
        if layer == 0:
            hover, color = input_names, p["good"]
        elif layer == len(shown) - 1:
            hover, color = ["predicted price"], p["bad"]
        else:
            hover, color = [f"hidden layer {layer}, neuron {k + 1}" for k in range(n)], p["brand"]
        fig.add_scatter(x=[layer] * n, y=ys[layer], mode="markers", hovertext=hover, hoverinfo="text",
                        marker=dict(size=22, color=color, line=dict(color="#FFFFFF", width=2)))

    for y, name in zip(ys[0], input_names):
        fig.add_annotation(x=-0.09, y=float(y), text=name, showarrow=False, xanchor="right")
    fig.add_annotation(x=len(shown) - 0.91, y=0.5, text="price", showarrow=False, xanchor="left")
    for layer in range(len(shown)):
        if layer == 0:
            title = f"<b>Input</b><br>{n_num + n_zip} features"
        elif layer == len(shown) - 1:
            title = "<b>Output</b><br>1 neuron"
        else:
            more = f"<br>({shown[layer]} shown)" if sizes[layer] > shown[layer] else ""
            title = f"<b>Hidden {layer}</b><br>{sizes[layer]} neurons, ReLU{more}"
        fig.add_annotation(x=layer, y=1.14, text=title, showarrow=False)

    fig = ui.style(fig, height=620)
    fig.update_xaxes(visible=False, range=[-0.9, len(shown) - 0.6])
    fig.update_yaxes(visible=False, range=[-0.06, 1.22])
    return fig


def _diagram_weights(model, pre, best, n_layers, hidden):
    """Trained weights from MLflow if the chosen size matches the best run, otherwise the untrained ones."""
    trained = False
    params = _params_of(best) if best is not None else None
    if params and params["n_layers"] == n_layers and params["hidden_units"] == hidden:
        try:
            model, pre = _load_model(best["run_id"])
            trained = True
        except Exception:                                 # model files missing: keep the untrained network
            pass
    weights = [w.detach().cpu().numpy() for w in model.parameters() if w.dim() == 2]
    return weights, len(pre.zip_codes), trained


# ================================================================= PAGE: Model
def page_model():
    bundle = _bundle_or_stop()
    info, pre = bundle.info, bundle.preprocessor
    ui.page_header("Model", "How the cleaned listings become tensors, what the network looks like, and how it learns.",
                   [("Rows", f"{info['data_rows']:,}", False), ("Input features", str(info["n_features"]), False),
                    ("Target", "log(price)", True)])
    tab_data, tab_net, tab_loop = st.tabs(["Data and splits", "Network and tensor shapes", "Training loop"])

    # ------------------------------------------------------------ data
    with tab_data:
        c1, c2, c3, c4, c5 = st.columns(5)
        ui.kpi(c1, "Houses", f"{info['data_rows']:,}", "rows of cleaned_listings.csv")
        ui.kpi(c2, "Train", f"{info['n_train']:,}", f"{SPLIT[0] * 100:.0f}% - the model learns from these", accent=True)
        ui.kpi(c3, "Validation", f"{info['n_val']:,}", f"{SPLIT[1] * 100:.0f}% - choose settings, stop early")
        ui.kpi(c4, "Test", f"{info['n_test']:,}", f"{SPLIT[2] * 100:.0f}% - final score, used once")
        ui.kpi(c5, "Data fingerprint", info["data_md5"], "md5 of the CSV")
        st.caption("The ETL takes a new random sample every run, so the fingerprint is logged to MLflow with every "
                   "run: it shows which data a model was trained on.")

        ui.section("What the network reads", "Preprocessing is fitted on the TRAIN rows only, then applied to all three sets.")
        rows = []
        for col in NUMERIC_FEATURES:
            rows.append({"input": col, "kind": "number",
                         "step": "log1p, then standardise" if col in LOG_FEATURES else "standardise (mean 0, std 1)"})
        for col in CATEGORICAL_FEATURES:
            rows.append({"input": col, "kind": "label", "step": f"one-hot: {len(pre.zip_codes)} columns of 0/1"})
        rows.append({"input": "price  (TARGET)", "kind": "number", "step": "log, then standardise; predictions are converted back to dollars"})
        ui.table(pd.DataFrame(rows), hide_index=True)

        left, right = st.columns(2)
        with left:
            ui.section("Columns that are NOT used, and why")
            ui.table(pd.DataFrame({"column": list(EXCLUDED_COLUMNS), "reason": list(EXCLUDED_COLUMNS.values())}),
                     hide_index=True)
        with right:
            ui.section("Why three splits?")
            st.markdown(
                "- **Train**: the weights are learned here.\n"
                "- **Validation**: after every epoch the model is scored here. It decides when to stop "
                "(early stopping) and which hyperparameters are best.\n"
                "- **Test**: touched once at the end for the honest final score. If it were used to choose "
                "settings, the score would be too optimistic.\n"
                f"- Split is random with a fixed seed ({SEED}), so the same rows land in the same set every time.")

        ui.section("Dataset and DataLoader, live", "One real batch from the training DataLoader.")
        batch_size = st.select_slider("Batch size", [16, 32, 64, 128, 256], value=64, key="demo_bs")
        loader = make_loader(bundle.train, batch_size, shuffle=True)
        xb, yb = next(iter(loader))
        c1, c2, c3 = st.columns(3)
        ui.kpi(c1, "len(train dataset)", f"{len(bundle.train):,}", "houses")
        ui.kpi(c2, "len(train loader)", f"{len(loader):,}", f"batches of {batch_size} per epoch")
        ui.kpi(c3, "one batch", f"x {list(xb.shape)}", f"y {list(yb.shape)}")
        st.markdown(
            "**Dataset** answers two questions: how many houses (`__len__`) and give me house *i* (`__getitem__`). "
            "**DataLoader** calls `dataset[i]` many times, stacks the answers into a batch tensor and reshuffles the "
            "training rows every epoch. Validation and test loaders do not shuffle.")
        with st.expander("Show the Dataset code (ml/data.py)"):
            _code(HouseDataset)

        ui.section("Loss function")
        st.markdown(
            "**`nn.MSELoss`** (mean squared error) on the standardised log price. It is a regression, so the loss must "
            "measure a distance between two numbers; squaring punishes big mistakes more. The log makes the error "
            "relative (a $50,000 miss on a $200,000 house matters more than on a $2,000,000 house) and standardising "
            "puts the target on the scale the network starts from. Cross-entropy would be wrong here: it is for classes.")

    # ------------------------------------------------------------ network
    with tab_net:
        best = _best_or_none()
        params = (_params_of(best) if best is not None else None) or DEFAULT_PARAMS
        st.caption("Settings start from the best MLflow run when there is one; change them to see the shapes change." if best is not None
                   else "No trained run yet, so these are example settings. Change them to see the shapes change.")
        c1, c2, c3, c4 = st.columns(4)
        n_layers = c1.number_input("Hidden layers", 1, 5, int(params["n_layers"]), key="net_layers")
        hidden = c2.selectbox("Neurons per layer", [16, 32, 64, 128, 256, 512],
                              index=[16, 32, 64, 128, 256, 512].index(int(params["hidden_units"])) if int(params["hidden_units"]) in [16, 32, 64, 128, 256, 512] else 2,
                              key="net_hidden")
        dropout = c3.slider("Dropout", 0.0, 0.8, float(round(params["dropout"], 2)), 0.05, key="net_dropout")
        batch = c4.selectbox("Batch size", [16, 32, 64, 128, 256], index=2, key="net_batch")

        model = build_model({"n_layers": n_layers, "hidden_units": hidden, "dropout": dropout}, pre.n_features)
        xb, _ = next(iter(make_loader(bundle.train, batch, shuffle=True)))
        trace = pd.DataFrame(trace_shapes(model, xb))

        ui.section("Neural network diagram", "Circles are neurons, lines are weights. Change the settings above to redraw it.")
        weights, n_zip, trained = _diagram_weights(model, pre, best, int(n_layers), int(hidden))
        ui.show(_network_figure(weights, n_zip))
        st.caption(("Weights of the trained model from MLflow. " if trained else
                    "Untrained network (random starting weights). ")
                   + "Theme colour = positive weight, second colour = negative weight, thicker line = stronger. "
                     "Hover over a circle to see its name.")

        c1, c2 = st.columns([3, 2])
        with c1:
            ui.section("Trace one batch through the network", "Real tensors, recorded with forward hooks.")
            ui.table(trace.rename(columns={"layer": "layer name", "type": "layer type", "output_shape": "tensor shape after the layer"}),
                     hide_index=True)
        with c2:
            ui.section("Reading the shapes")
            st.markdown(
                f"- **{batch}** = rows in the batch; it never changes.\n"
                f"- **{pre.n_features}** inputs = {len(NUMERIC_FEATURES)} numbers + {len(pre.zip_codes)} one-hot zip columns.\n"
                f"- `Linear` changes the second number to the layer width ({hidden}); `ReLU` and `Dropout` keep the shape.\n"
                "- The last `Linear` gives **1** number per house: the predicted (standardised log) price.\n"
                f"- Learned parameters: **{count_parameters(model):,}** (weights + biases).")
        with st.expander("Show the network code (ml/model.py)"):
            _code(HousePriceNet)

    # ------------------------------------------------------------ training loop
    with tab_loop:
        ui.section("One training step", "These five lines run for every batch (ml/train.py).")
        steps = pd.DataFrame([
            {"#": 1, "code": "optimizer.zero_grad()", "what it does": "Clears the gradients left over from the previous batch.",
             "if you forget": "backward() ADDS to the old gradients, so the update uses a mix of many batches and training goes wrong (see the demo below)."},
            {"#": 2, "code": "prediction = model(x)", "what it does": "Forward pass: the batch goes through all layers.",
             "if you forget": "nothing to compare with the targets."},
            {"#": 3, "code": "loss = criterion(prediction, y)", "what it does": "One number: how wrong the batch is (MSE).",
             "if you forget": "no signal to learn from."},
            {"#": 4, "code": "loss.backward()", "what it does": "Backward pass: autograd computes d(loss)/d(weight) for every weight.",
             "if you forget": "weights have no gradients, step() changes nothing."},
            {"#": 5, "code": "optimizer.step()", "what it does": "AdamW moves every weight a small step against its gradient.",
             "if you forget": "the model never changes."},
        ])
        ui.table(steps, hide_index=True)
        with st.expander("Show the real code of one epoch"):
            _code(train_one_epoch)

        ui.section("Demo 1: what happens without zero_grad()", "Same batch, same model (dropout off for a clean comparison).")
        if st.button("Run demo", key="demo_zero"):
            xb, yb = next(iter(make_loader(bundle.train, 64, shuffle=False)))
            torch.manual_seed(SEED)
            demo = build_model(DEFAULT_PARAMS, pre.n_features).eval()
            crit = nn.MSELoss()

            def grad_norm():
                return float(torch.sqrt(sum((p.grad ** 2).sum() for p in demo.parameters() if p.grad is not None)))

            demo.zero_grad()
            crit(demo(xb), yb).backward()
            g1 = grad_norm()
            crit(demo(xb), yb).backward()                 # second backward WITHOUT zero_grad
            g2 = grad_norm()
            demo.zero_grad()
            crit(demo(xb), yb).backward()                 # with zero_grad again
            g3 = grad_norm()
            c1, c2, c3 = st.columns(3)
            ui.kpi(c1, "Gradient after 1 backward()", f"{g1:.4f}", "starting point")
            ui.kpi(c2, "Second backward(), no zero_grad", f"{g2:.4f}", f"{g2 / g1:.2f} x bigger: gradients were added", accent=True)
            ui.kpi(c3, "After zero_grad() again", f"{g3:.4f}", "back to the correct gradient")

        ui.section("Validation: model.eval() and torch.no_grad()")
        st.markdown(
            "- **`model.eval()`** switches layers that behave differently in training: **Dropout** stops dropping neurons "
            "(predictions must use the whole network and be repeatable).\n"
            "- **`torch.no_grad()`** stops PyTorch from building the graph needed for `backward()`. We never learn "
            "during validation, so this saves memory and time. It does *not* change the predictions.")
        with st.expander("Show the real validation code"):
            _code(evaluate)
        if st.button("Run demo", key="demo_eval"):
            xb, _ = next(iter(make_loader(bundle.train, 64, shuffle=False)))
            torch.manual_seed(SEED)
            demo = build_model({**DEFAULT_PARAMS, "dropout": 0.4}, pre.n_features)
            demo.train()
            with torch.no_grad():
                a, b = demo(xb), demo(xb)
            diff_train = float((a - b).abs().max())
            demo.eval()
            with torch.no_grad():
                a, b = demo(xb), demo(xb)
            diff_eval = float((a - b).abs().max())
            out = demo(xb)
            c1, c2, c3 = st.columns(3)
            ui.kpi(c1, "Same batch twice, train mode", f"{diff_train:.4f}", "largest difference: dropout is random")
            ui.kpi(c2, "Same batch twice, eval mode", f"{diff_eval:.4f}", "identical predictions", accent=True)
            ui.kpi(c3, "Output with grad tracking", "grad_fn set" if out.requires_grad else "no grad_fn",
                   "outside no_grad() PyTorch builds the graph")


# ================================================================= PAGE: Train and tune
def page_tune():
    ui.page_header("Train and tune", "Optuna tries different hyperparameters; MLflow records every run, parameter, metric and artifact.")
    _bundle_or_stop()

    ui.section("Hyperparameters that are tuned", "Optuna (TPE sampler) picks values inside these ranges; the best run has the lowest validation RMSE.")
    rows = []
    for name, spec in SEARCH_SPACE.items():
        rng = (f"{spec['low']} to {spec['high']}" if spec["type"] == "int"
               else f"{spec['low']:g} to {spec['high']:g}" + (" (log scale)" if spec.get("log") else "") if spec["type"] == "float"
               else ", ".join(str(c) for c in spec["choices"]))
        rows.append({"hyperparameter": name, "type": spec["type"], "range": rng, "why this range": WHY_RANGE[name]})
    ui.table(pd.DataFrame(rows), hide_index=True)
    st.caption(f"Fixed (not tuned): AdamW optimiser, MSELoss, ReLU, seed {SEED}, early stopping on validation loss.")

    ui.section("Run the experiment")
    c1, c2, c3 = st.columns(3)
    trials = c1.number_input("Optuna trials", 3, 100, N_TRIALS, key="tune_trials",
                             help="Each trial is one training run with different hyperparameters.")
    epochs = c2.number_input("Max epochs per run", 10, 200, MAX_EPOCHS, key="tune_epochs")
    patience = c3.number_input("Early-stopping patience", 2, 30, PATIENCE, key="tune_patience")
    st.info(f"This creates **{int(trials) + 3} MLflow runs**: 1 baseline + 1 study (parent) + {int(trials)} trials (children) + 1 best model. "
            "It takes about a minute or two. The same thing from the terminal: `python train.py`.")

    if st.button("Run experiment", type="primary", key="btn_experiment"):
        bar = st.progress(0.0)
        status = st.empty()
        total_steps = int(trials) + 3

        def on_progress(event):
            done = {"data": 0, "baseline": 0, "trial": event.get("number", 0) + 1, "final": int(trials) + 1,
                    "done": total_steps}.get(event["stage"], 0)
            bar.progress(min(done / total_steps, 1.0))
            status.markdown(f"**{event['stage'].capitalize()}**: {event.get('message', '')}")

        try:
            summary = run_experiment(int(trials), int(epochs), int(patience), progress=on_progress)
        except Exception as exc:                                  # show the reason instead of a stack trace
            st.error(f"The experiment stopped: {exc}")
            st.stop()
        bar.progress(1.0)
        st.cache_resource.clear()
        f, b = summary["final"], summary["baseline"]
        st.success("Experiment finished. Open the Experiments page for the results.")
        c1, c2, c3, c4 = st.columns(4)
        ui.kpi(c1, "Best model: test RMSE", _money(f["test"]["rmse"]), f"baseline {_money(b['test']['rmse'])}", accent=True)
        ui.kpi(c2, "Best model: test R2", f"{f['test']['r2']:.3f}", f"baseline {b['test']['r2']:.3f}")
        ui.kpi(c3, "Best trial", str(summary["best_trial"]), f"of {summary['n_trials']}")
        ui.kpi(c4, "Stopped at epoch", str(f["stopped_epoch"]), f"best epoch {f['best_epoch']}")
    elif tracking.has_runs():
        st.caption("There are already runs in MLflow. A new experiment adds more runs; the Experiments page always uses the best one.")


# ================================================================= PAGE: Experiments
def page_experiments():
    if not tracking.has_runs():
        ui.page_header("Experiments", "Everything MLflow recorded about training.")
        ui.empty_state("No runs yet. Open Train and tune and click Run experiment (or run python train.py).")
        st.stop()
    runs = tracking.runs_table()
    best = tracking.best_final_run()
    if best is None:
        ui.page_header("Experiments", "Everything MLflow recorded about training.")
        st.warning("There are runs, but no finished best-model run yet. Run the experiment again.")
        st.stop()

    study_id, baseline_id = best.get("tags.study_run_id"), best.get("tags.baseline_run_id")
    baseline = tracking.run_by_id(baseline_id) if isinstance(baseline_id, str) else None
    trials = runs[(runs["stage"] == "trial") & (runs["parent_run_id"] == study_id)].copy()
    ui.page_header("Experiments", "Results, overfitting, tuning and everything stored in MLflow.",
                   [("Experiment", MLFLOW_EXPERIMENT, True), ("Runs", str(len(runs)), False),
                    ("Best run", str(best["name"]), False)])

    c1, c2, c3, c4, c5 = st.columns(5)
    ui.kpi(c1, "Test RMSE", _money(best["metrics.test_rmse"]), "typical error, dollars", accent=True)
    ui.kpi(c2, "Test MAE", _money(best["metrics.test_mae"]), "average absolute error")
    ui.kpi(c3, "Test R2", f"{best['metrics.test_r2']:.3f}", "share of price variation explained")
    ui.kpi(c4, "Validation RMSE", _money(best["metrics.val_rmse"]), "used to choose this run")
    ui.kpi(c5, "Best epoch", f"{int(best['metrics.best_epoch'])}", f"of {int(best['metrics.epochs_run'])} run")

    tab_res, tab_tune, tab_mlflow = st.tabs(["Results and overfitting", "Hyperparameter tuning", "MLflow runs and artifacts"])

    # ------------------------------------------------------------ results
    with tab_res:
        if baseline is not None:
            ui.section("Baseline vs best model", "Same data, same split. Only the regularisation and the settings differ.")
            comp = pd.DataFrame({
                "metric": ["validation RMSE ($)", "test RMSE ($)", "test MAE ($)", "test R2", "test MAPE (%)"],
                "baseline (overfits)": [baseline["metrics.val_rmse"], baseline["metrics.test_rmse"], baseline["metrics.test_mae"],
                                        baseline["metrics.test_r2"], baseline["metrics.test_mape"]],
                "best model": [best["metrics.val_rmse"], best["metrics.test_rmse"], best["metrics.test_mae"],
                               best["metrics.test_r2"], best["metrics.test_mape"]]})
            ui.table(comp.round(3), hide_index=True)

        ui.section("Loss curves", "Train loss vs validation loss after every epoch (logged with mlflow.log_metrics(step=epoch)).")
        left, right = st.columns(2)
        base_curves = tracking.curves(baseline["run_id"]) if baseline is not None else None
        best_curves = tracking.curves(best["run_id"])
        base_a = analyze_overfitting(_history_from_curves(base_curves)) if base_curves is not None and len(base_curves) else None
        best_a = analyze_overfitting(_history_from_curves(best_curves))
        with left:
            if base_curves is not None and len(base_curves):
                ui.show(_curve_figure(base_curves, "Baseline: no regularisation", base_a["best_epoch"]))
        with right:
            ui.show(_curve_figure(best_curves, "Best model: regularised, early stopping", int(best["metrics.best_epoch"])))

        if base_a is not None:
            if base_a["overfit"]:
                ui.finding(
                    f"The baseline overfits. Its validation loss was lowest at epoch {base_a['best_epoch']} "
                    f"({base_a['best_val_loss']:.3f}) but training went on to epoch {base_a['last_epoch']}: the train loss kept "
                    f"falling to {base_a['train_loss_last']:.3f} while the validation loss rose to {base_a['last_val_loss']:.3f} "
                    f"(+{base_a['val_rise_pct']:.0f}%). The model memorises the training houses instead of learning prices.")
            else:
                ui.finding(f"The baseline shows no clear overfitting in this run (best epoch {base_a['best_epoch']} of {base_a['last_epoch']}).")
        bp = _params_of(best)
        if bp is not None:
            ui.finding(
                f"What was done about it: dropout {bp['dropout']:.2f}, weight decay {bp['weight_decay']:.1e}, a network of "
                f"{bp['n_layers']} x {bp['hidden_units']} neurons, and early stopping (patience {int(float(best['params.patience']))}): "
                f"training stopped after epoch {int(best['metrics.epochs_run'])} and the weights of epoch {int(best['metrics.best_epoch'])} were restored. "
                + (f"Test RMSE improved from {_money(baseline['metrics.test_rmse'])} to {_money(best['metrics.test_rmse'])}." if baseline is not None else ""))

        ui.section("Predicted vs actual price (test set)")
        try:
            png = mlflow.artifacts.download_artifacts(run_id=best["run_id"], artifact_path="plots/pred_vs_actual.png")
            st.image(png, width=460)
        except Exception:
            st.caption("The plot artifact could not be read.")

    # ------------------------------------------------------------ tuning
    with tab_tune:
        space = tracking.search_space_of_study()
        n_trials = len(trials)
        c1, c2, c3 = st.columns(3)
        ui.kpi(c1, "Hyperparameters tuned", str(len(SEARCH_SPACE)), ", ".join(SEARCH_SPACE))
        ui.kpi(c2, "Runs made by Optuna", str(n_trials), "trials = child runs of the tuning-study run")
        ui.kpi(c3, "Best trial", str(best.get("tags.best_trial", "-")), f"validation RMSE {_money(best['metrics.val_rmse'])}", accent=True)

        ui.section("Ranges and best values")
        rows = []
        for name, spec in (space or SEARCH_SPACE).items():
            rng = (f"{spec['low']} to {spec['high']}" if spec["type"] == "int"
                   else f"{spec['low']:g} to {spec['high']:g}" + (" (log)" if spec.get("log") else "") if spec["type"] == "float"
                   else ", ".join(str(c) for c in spec["choices"]))
            value = best.get(f"params.{name}")
            rows.append({"hyperparameter": name, "range": rng, "best value": f"{float(value):.4g}" if value is not None else "-",
                         "why this range": WHY_RANGE.get(name, "")})
        ui.table(pd.DataFrame(rows), hide_index=True)

        if n_trials:
            for col in ["metrics.val_rmse", "metrics.val_r2", "metrics.best_epoch"] + [f"params.{n}" for n in SEARCH_SPACE]:
                trials[col] = pd.to_numeric(trials[col], errors="coerce")
            trials = trials.sort_values("start_time")
            trials["trial"] = np.arange(1, len(trials) + 1)
            p = ui.palette()
            left, right = st.columns(2)
            with left:
                ui.section("Validation RMSE per trial")
                fig = go.Figure()
                fig.add_scatter(x=trials["trial"], y=trials["metrics.val_rmse"], mode="markers", name="trial",
                                marker=dict(color=p["brand"], size=9))
                fig.add_scatter(x=trials["trial"], y=trials["metrics.val_rmse"].cummin(), mode="lines", name="best so far",
                                line=dict(color=p["warm"], width=2))
                fig.update_xaxes(title="trial")
                fig.update_yaxes(title="validation RMSE ($)")
                ui.show(ui.style(fig, legend=True))
            with right:
                ui.section("Learning rate vs validation RMSE")
                fig = px.scatter(trials, x="params.learning_rate", y="metrics.val_rmse", color="params.dropout",
                                 log_x=True, labels={"params.learning_rate": "learning rate", "metrics.val_rmse": "validation RMSE ($)",
                                                     "params.dropout": "dropout"})
                ui.show(ui.style(fig))
            ui.section("All trials, best first")
            show = trials.sort_values("metrics.val_rmse")[["name"] + [f"params.{n}" for n in SEARCH_SPACE] +
                                                          ["metrics.val_rmse", "metrics.val_r2", "metrics.best_epoch"]]
            show.columns = ["run"] + list(SEARCH_SPACE) + ["val RMSE ($)", "val R2", "best epoch"]
            ui.table(show.round(5), hide_index=True)

    # ------------------------------------------------------------ MLflow
    with tab_mlflow:
        ui.section("Open the MLflow UI", "The UI shows the same runs with MLflow's own tools: sorting, comparing, artifacts, model registry.")
        c1, c2 = st.columns([1, 3])
        with c1:
            if st.button("Start MLflow UI", key="btn_ui"):
                tracking.start_ui()
                st.toast("MLflow UI is starting ...", icon="🚀")
        with c2:
            if tracking.ui_is_running():
                st.markdown(f"MLflow UI is running: [{MLFLOW_UI_URL}]({MLFLOW_UI_URL})")
            else:
                st.caption("Not running. Click the button, or double-click run_mlflow.bat, or in a terminal: "
                           "`python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000`")

        ui.section("Where things are stored")
        st.markdown(f"- **Runs, parameters, metrics**: SQLite database `mlflow.db` (tracking URI `{MLFLOW_TRACKING_URI.split('///')[0]}///.../mlflow.db`)\n"
                    f"- **Artifacts** (plots, CSV, JSON, model): folder `mlartifacts/`, for this run `{tracking.artifact_location(best['run_id'])}`\n"
                    f"- **Model**: logged with `mlflow.pytorch.log_model` and registered as `{tracking.registry_info()['name'] if tracking.registry_info() else '-'}`")

        ui.section("All runs", "Same table as the MLflow UI. Best validation RMSE first.")
        stages = st.multiselect("Show", ["final", "trial", "baseline", "study"], default=["final", "baseline", "study", "trial"], key="runs_stage")
        cols = ["name", "stage", "metrics.val_rmse", "metrics.test_rmse", "metrics.val_r2", "metrics.test_r2", "metrics.best_epoch", "run_id"]
        table = runs[runs["stage"].isin(stages)][cols].copy()
        table.columns = ["run", "stage", "val RMSE ($)", "test RMSE ($)", "val R2", "test R2", "best epoch", "run id"]
        ui.table(table.round(4), hide_index=True)

        ui.section("Compare runs", "Validation loss per epoch for several runs on one chart.")
        options = {f"{r['name']}  ({r['run_id'][:6]})": r["run_id"] for _, r in runs[runs["stage"].isin(["trial", "baseline", "final"])].iterrows()}
        default = [k for k, v in options.items() if v in (best["run_id"], baseline_id)]
        picked = st.multiselect("Runs", list(options), default=default, key="cmp_runs")
        if picked:
            fig = go.Figure()
            for label in picked:
                c = tracking.metric_history(options[label], "val_loss")
                fig.add_scatter(x=c["epoch"], y=c["val_loss"], mode="lines", name=label)
            fig.update_xaxes(title="epoch")
            fig.update_yaxes(title="validation loss")
            ui.show(ui.style(fig, legend=True, height=360))

        ui.section("Inspect one run", "Parameters, metrics and artifacts that were logged.")
        run_label = st.selectbox("Run", list(options), index=list(options.values()).index(best["run_id"]) if best["run_id"] in options.values() else 0,
                                 key="inspect_run")
        run_id = options[run_label]
        client, _ = tracking.connect()
        data = client.get_run(run_id).data
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Parameters**")
            ui.table(pd.DataFrame({"parameter": list(data.params), "value": list(data.params.values())}).sort_values("parameter"), hide_index=True)
        with c2:
            st.markdown("**Final metrics**")
            ui.table(pd.DataFrame({"metric": list(data.metrics), "value": [round(v, 4) for v in data.metrics.values()]}).sort_values("metric"), hide_index=True)
        st.markdown("**Artifacts**  (stored under " + f"`{tracking.artifact_location(run_id)}`)")
        arts = tracking.list_artifacts(run_id)
        if arts:
            ui.table(pd.DataFrame(arts, columns=["artifact path", "size (bytes)"]), hide_index=True)
        else:
            st.caption("This run has no file artifacts (trials only log parameters and metrics).")
        if run_id == best["run_id"]:
            st.caption("The model itself is in MLflow's logged-models store (`mlartifacts/models/...`): open the run in the MLflow UI and use the Models tab.")

        reg = tracking.registry_info()
        if reg:
            ui.section("Model registry")
            ui.table(pd.DataFrame(reg["versions"]).assign(aliases=", ".join(f"{k} -> v{v}" for k, v in reg["aliases"].items())), hide_index=True)


# ================================================================= PAGE: Predict
@st.cache_resource(show_spinner="Loading the model from MLflow ...")
def _load_model(run_id):
    return tracking.load_logged_model(run_id)


def page_predict():
    ui.page_header("Predict", "Load the model that was logged to MLflow and price a house live.")
    best = _best_or_none()
    if best is None:
        ui.empty_state("No trained model in MLflow yet. Open Train and tune first.")
        st.stop()
    model, pre = _load_model(best["run_id"])
    df = load_dataset()
    med = df.median(numeric_only=True)
    latest_year = int(pd.to_datetime(df["listed_date"]).dt.year.max())

    st.markdown(f'<span class="chip ok">Model <b>{best["name"]}</b></span> <span class="chip">URI <b>runs:/{best["run_id"][:8]}.../model</b></span>',
                unsafe_allow_html=True)
    with st.form("predict_form"):
        c1, c2, c3, c4 = st.columns(4)
        bedrooms = c1.number_input("Bedrooms", 0, 15, int(med["bedrooms"]))
        bathrooms = c2.number_input("Bathrooms", 0.0, 10.0, float(med["bathrooms"]), 0.25)
        sqft = c3.number_input("Living area (sq ft)", 200, 20000, int(med["square_footage"]), 50)
        lot = c4.number_input("Lot size (sq ft)", 0, 1_000_000, int(med["lot_size"]), 100)
        c1, c2, c3, c4 = st.columns(4)
        floors = c1.number_input("Floors", 1.0, 4.0, float(med["floors"]), 0.5)
        above = c2.number_input("Area above ground (sq ft)", 200, 20000, min(int(med["sqft_above"]), sqft), 50)
        year_built = c3.number_input("Year built", 1850, latest_year, int(latest_year - med["property_age"]))
        zip_code = c4.selectbox("Zip code", pre.zip_codes, index=pre.zip_codes.index(str(df["zip_code"].mode()[0])))
        c1, c2, c3, c4 = st.columns(4)
        grade = c1.slider("Build grade", 1, 13, int(med["grade"]), help="1 = poor ... 13 = luxury")
        condition = c2.slider("Condition", 1, 5, int(med["condition"]), help="1 = poor ... 5 = very good")
        view = c3.slider("View", 0, 4, int(med["view"]), help="0 = none ... 4 = best")
        waterfront = c4.selectbox("Waterfront", [0, 1], format_func=lambda v: "Yes" if v else "No")
        go_predict = st.form_submit_button("Predict price", type="primary")

    if True:                                   # predict on page load and after every form submit
        house = pd.DataFrame([{"bedrooms": bedrooms, "bathrooms": bathrooms, "square_footage": sqft, "lot_size": lot,
                               "floors": floors, "sqft_above": above, "property_age": max(latest_year - year_built, 0),
                               "waterfront": waterfront, "view": view, "condition": condition, "grade": grade,
                               "zip_code": str(zip_code)}])
        price = float(tracking.predict_price(model, pre, house)[0])
        mae = float(best["metrics.test_mae"])
        c1, c2, c3 = st.columns(3)
        ui.kpi(c1, "Predicted price", _money(price), "from the logged PyTorch model", accent=True)
        ui.kpi(c2, "Typical error", f"about {_money(mae)}", "test MAE of this model")
        ui.kpi(c3, "Likely range", f"{ui.money(max(price - mae, 0))} to {ui.money(price + mae)}", "price +/- typical error")
        st.caption(f"Property age is calculated as {latest_year} (latest listing year in the data) minus the year built. "
                   f"The house becomes a tensor of shape {list(torch.as_tensor(pre.transform(house)).shape)} "
                   "(1 house x input features) before it enters the model.")
