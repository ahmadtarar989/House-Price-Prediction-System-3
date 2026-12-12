"""
plots.py  -  matplotlib figures that are saved as MLflow artifacts (PNG files).
(The dashboard draws its own interactive Plotly versions from the logged metrics.)
"""
import numpy as np
from matplotlib.figure import Figure

BLUE, ORANGE, RED = "#1d4f7a", "#e08a1e", "#d64545"


def loss_curves(history, title, best_epoch=None):
    """Train loss vs validation loss per epoch. A growing gap = overfitting."""
    epochs = [h["epoch"] for h in history]
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    ax.plot(epochs, [h["train_loss"] for h in history], color=BLUE, label="train loss")
    ax.plot(epochs, [h["val_loss"] for h in history], color=ORANGE, label="validation loss")
    if best_epoch:
        ax.axvline(best_epoch, color=RED, linestyle="--", label=f"best epoch ({best_epoch})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss (MSE of standardised log price)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


def predicted_vs_actual(actual, predicted, title):
    """Test houses: every dot is one house. Dots on the dashed line = perfect prediction."""
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    top = float(max(actual.max(), predicted.max()))
    fig = Figure(figsize=(5.5, 5))
    ax = fig.subplots()
    ax.scatter(actual, predicted, s=8, alpha=0.4, color=BLUE)
    ax.plot([0, top], [0, top], color=RED, linestyle="--", label="perfect prediction")
    ax.set_xlabel("actual price ($)")
    ax.set_ylabel("predicted price ($)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


def trial_history(values, best_so_far):
    """Validation RMSE of every Optuna trial and the best value so far."""
    fig = Figure(figsize=(7, 3.6))
    ax = fig.subplots()
    ax.scatter(range(len(values)), values, color=BLUE, label="trial")
    ax.plot(range(len(values)), best_so_far, color=ORANGE, label="best so far")
    ax.set_xlabel("trial")
    ax.set_ylabel("validation RMSE ($)")
    ax.set_title("Optuna: validation RMSE per trial")
    ax.legend()
    fig.tight_layout()
    return fig
