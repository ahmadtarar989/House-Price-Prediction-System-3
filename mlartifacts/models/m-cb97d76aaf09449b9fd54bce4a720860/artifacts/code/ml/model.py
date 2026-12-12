"""
model.py  -  the neural network (torch.nn.Module)

    input  [batch, n_features]      11 scaled numbers + one-hot zip code
      Linear(n_features -> hidden)  -> ReLU -> Dropout      (repeated n_layers times)
      Linear(hidden -> 1)
    output [batch, 1]               predicted log(price)

Why this design
    Linear + ReLU   a stack of these can learn curved relationships (a plain linear model cannot).
    Dropout         randomly switches off a share of the neurons during TRAINING, so the network
                    cannot lean on single neurons = less overfitting. It is switched off by model.eval().
    last layer      one number, no activation: this is a regression, the output may be any real number.
"""
import torch
from torch import nn


class HousePriceNet(nn.Module):
    def __init__(self, n_features, hidden_units=64, n_layers=2, dropout=0.1):
        super().__init__()
        layers, size_in = [], n_features
        for _ in range(int(n_layers)):
            layers += [nn.Linear(size_in, int(hidden_units)), nn.ReLU(), nn.Dropout(float(dropout))]
            size_in = int(hidden_units)
        self.hidden = nn.Sequential(*layers)
        self.out = nn.Linear(size_in, 1)

    def forward(self, x):                 # x: [batch, n_features]
        return self.out(self.hidden(x))   # -> [batch, 1]


def build_model(params, n_features):
    """Create a network from a hyperparameter dict (the same dict that is logged to MLflow)."""
    return HousePriceNet(n_features, params["hidden_units"], params["n_layers"], params["dropout"])


def count_parameters(model):
    """Number of weights and biases that are learned."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def trace_shapes(model, batch):
    """Send ONE real batch through the model and record the tensor shape after every layer.
    (forward hooks are small functions PyTorch calls after a layer has run)

    Returns a list of dicts: layer, shape, and what the layer does.
    """
    rows, hooks = [], []

    def make_hook(name):
        def hook(module, inputs, output):
            rows.append({"layer": name, "type": module.__class__.__name__,
                         "output_shape": str(list(output.shape))})
        return hook

    for name, module in model.named_modules():
        if len(list(module.children())) == 0:                     # leaf layers only
            hooks.append(module.register_forward_hook(make_hook(name)))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(batch)
    model.train(was_training)
    for h in hooks:
        h.remove()

    return [{"layer": "input batch", "type": "tensor", "output_shape": str(list(batch.shape))}] + rows
