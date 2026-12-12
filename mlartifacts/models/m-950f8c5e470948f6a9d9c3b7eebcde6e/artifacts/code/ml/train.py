"""
train.py  -  the PyTorch training loop (no MLflow in this file, so the loop stays easy to read)

One epoch = the model sees every training house once, in batches:

    for x, y in train_loader:
        optimizer.zero_grad()      # 1. throw away the gradients of the previous batch
        prediction = model(x)      # 2. forward pass
        loss = criterion(prediction, y)   # 3. how wrong is the model? (one number)
        loss.backward()            # 4. backward pass: gradient of the loss for every weight
        optimizer.step()           # 5. move every weight a small step against its gradient

After each epoch the model is checked on the VALIDATION rows (model.eval() + torch.no_grad()).
"""
import random
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from config import MAX_EPOCHS, PATIENCE, SEED
from ml.data import DataBundle, make_loader
from ml.model import build_model


def set_seed(seed=SEED):
    """Same seed -> same random numbers -> the same run can be repeated exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- metrics
def regression_metrics(z_true, z_pred, decode):
    """Metrics in DOLLARS (the network works in standardised log price, people think in dollars).
    decode = Preprocessor.decode_target"""
    true, pred = decode(z_true), decode(z_pred)
    error = pred - true
    ss_res = float(np.sum(error ** 2))
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    return {"rmse": float(np.sqrt(np.mean(error ** 2))),
            "mae": float(np.mean(np.abs(error))),
            "r2": 1.0 - ss_res / ss_tot,
            "mape": float(np.mean(np.abs(error) / true) * 100)}


# ---------------------------------------------------------------- one epoch of training
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()                              # dropout ON
    total_loss, n_rows = 0.0, 0
    for x, y in loader:                        # x: [batch, n_features]   y: [batch, 1]
        optimizer.zero_grad()                  # 1. clear old gradients (they ADD UP otherwise)
        prediction = model(x)                  # 2. forward pass
        loss = criterion(prediction, y)        # 3. loss (MSE of standardised log price)
        loss.backward()                        # 4. backward pass (autograd fills .grad of every weight)
        optimizer.step()                       # 5. update the weights
        total_loss += loss.item() * len(x)
        n_rows += len(x)
    return total_loss / n_rows


# ---------------------------------------------------------------- validation / test
def evaluate(model, loader, criterion, decode):
    """Loss and dollar metrics on validation or test rows. No learning happens here."""
    model.eval()                               # dropout OFF: predictions must be stable and use the whole network
    total_loss, n_rows, preds, truths = 0.0, 0, [], []
    with torch.no_grad():                      # no gradients needed: saves memory and time
        for x, y in loader:
            prediction = model(x)
            total_loss += criterion(prediction, y).item() * len(x)
            n_rows += len(x)
            preds.append(prediction)
            truths.append(y)
    z_pred = torch.cat(preds).numpy().ravel()
    z_true = torch.cat(truths).numpy().ravel()
    out = regression_metrics(z_true, z_pred, decode)
    out["loss"] = total_loss / n_rows
    return out, z_true, z_pred


# ---------------------------------------------------------------- full training run
@dataclass
class FitResult:
    model: nn.Module
    history: list = field(default_factory=list)   # one dict per epoch
    best_epoch: int = 0
    stopped_epoch: int = 0
    early_stopped: bool = False


def fit(params, bundle: DataBundle, max_epochs=MAX_EPOCHS, patience=PATIENCE, early_stopping=True,
        on_epoch=None, seed=SEED):
    """Train one model with the given hyperparameters.

    early_stopping=True : stop when the validation loss has not improved for `patience` epochs and
                          go back to the weights of the best epoch (this fights overfitting).
    early_stopping=False: always train max_epochs epochs and keep the LAST weights (used by the baseline).
    on_epoch(epoch, record): optional function called after every epoch (used for MLflow logging).
    """
    set_seed(seed)
    train_loader = make_loader(bundle.train, params["batch_size"], shuffle=True, seed=seed)
    val_loader = make_loader(bundle.val, 1024, shuffle=False)

    model = build_model(params, bundle.preprocessor.n_features)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"],
                                  weight_decay=params["weight_decay"])

    result = FitResult(model=model)
    best_val, best_state, wait = float("inf"), None, 0

    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
        val, _, _ = evaluate(model, val_loader, criterion, bundle.preprocessor.decode_target)
        record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val["loss"],
                  "val_rmse": val["rmse"], "val_mae": val["mae"], "val_r2": val["r2"]}
        result.history.append(record)
        if on_epoch is not None:
            on_epoch(epoch, record)

        if val["loss"] < best_val - 1e-6:                   # improvement
            best_val, wait, result.best_epoch = val["loss"], 0, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if early_stopping and wait >= patience:
            result.early_stopped = True
            break

    result.stopped_epoch = len(result.history)
    if early_stopping and best_state is not None:
        model.load_state_dict(best_state)                   # back to the best epoch
    else:
        result.best_epoch = result.stopped_epoch            # baseline keeps the last epoch
    return result


# ---------------------------------------------------------------- overfitting check (from the loss curves)
def analyze_overfitting(history):
    """Reads the loss curves and describes overfitting with real numbers.

    Overfitting = the training loss keeps falling while the validation loss stops falling and rises.
    """
    train = np.array([h["train_loss"] for h in history])
    val = np.array([h["val_loss"] for h in history])
    best_i = int(np.argmin(val))
    last_i = len(history) - 1
    rise_pct = float((val[last_i] / val[best_i] - 1) * 100)
    after_best = last_i - best_i
    overfit = bool(after_best >= 3 and rise_pct >= 5 and train[last_i] < train[best_i])
    return {"best_epoch": best_i + 1, "last_epoch": last_i + 1,
            "best_val_loss": float(val[best_i]), "last_val_loss": float(val[last_i]),
            "train_loss_at_best": float(train[best_i]), "train_loss_last": float(train[last_i]),
            "val_rise_pct": rise_pct, "gap_last": float(val[last_i] - train[last_i]),
            "epochs_after_best": int(after_best), "overfit": overfit}
