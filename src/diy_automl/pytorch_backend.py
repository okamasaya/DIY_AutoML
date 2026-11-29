"""CPU PyTorch adapter for the reference dense MLP."""

import numpy as np
import pandas as pd

from .dl_contract import HIDDEN_LAYERS, HISTORY_COLUMNS, TrainingFailure, integer
from .supervised import metrics

LEARNING_RATE = .001
BETAS = (.9, .999)
EPSILON = 1e-7
DISTRIBUTIONS = ("torch",)
MODEL_CONFIG = {
    "layers": list(HIDDEN_LAYERS), "activation": "relu", "output_activation": "softmax",
    "optimizer": "Adam", "learning_rate": LEARNING_RATE,
    "beta_1": BETAS[0], "beta_2": BETAS[1], "epsilon": EPSILON,
    "loss": "sparse_categorical_crossentropy", "device": "cpu", "dtype": "float32",
    "initialization": "NumPy Glorot uniform kernels and zero bias",
    "shuffle": "NumPy training-seeded permutation each epoch",
    "history": "Post-epoch training and validation evaluation",
}


def initial_weights(dimensions, rng):
    weights = []
    for inputs, outputs in zip(dimensions, dimensions[1:]):
        bound = np.sqrt(6 / (inputs + outputs))
        weights.extend([rng.uniform(-bound, bound, (inputs, outputs)).astype("float32"),
                        np.zeros(outputs, dtype="float32")])
    return weights


def pytorch_model(weights):
    import torch
    from torch.nn import functional as F

    # Allocate directly from the supplied weights, which leaves PyTorch's random state alone.
    parameters = [torch.nn.Parameter(torch.tensor(value, dtype=torch.float32, device="cpu"))
                  for kernel, bias in zip(weights[::2], weights[1::2])
                  for value in (kernel.T.copy(), bias)]
    layers = list(zip(parameters[::2], parameters[1::2]))
    optimizer = torch.optim.Adam(parameters, lr=LEARNING_RATE, betas=BETAS, eps=EPSILON,
                                 foreach=False, fused=False)

    def logits(features):
        values = torch.from_numpy(features)
        for weights, bias in layers[:-1]:
            values = F.relu(F.linear(values, weights, bias))
        return F.linear(values, *layers[-1])

    def step(features, target):
        optimizer.zero_grad()
        loss = F.cross_entropy(logits(features), torch.from_numpy(target))
        loss.backward()
        optimizer.step()

    def forward(features):
        with torch.inference_mode():
            values = logits(features)
            return values.numpy(), values.softmax(dim=1).numpy()

    def get_weights():
        return [value.copy() for weights, bias in layers
                for value in (weights.detach().numpy().T, bias.detach().numpy())]

    return step, forward, get_weights


def snapshot(forward, features, target):
    logits, _ = forward(features)
    shifted = logits - logits.max(axis=1, keepdims=True)
    losses = np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(target)), target]
    return np.mean(losses), np.mean(logits.argmax(axis=1) == target)


def fit_seed(prepared, training_seed=42, epochs=100, batch_size=16):
    training_seed = integer(training_seed, "training_seed", maximum=2**32 - 1)
    epochs = integer(epochs, "epochs", minimum=1)
    batch_size = integer(batch_size, "batch_size", minimum=1)
    classes = np.unique(prepared.target)
    features = prepared.scaled.astype("float32")
    if not np.isfinite(features).all():
        raise ValueError("Non-finite Float32 inputs to the PyTorch backend")
    target = prepared.target.astype("int64", copy=False)
    rng = np.random.default_rng(training_seed)
    dimensions = (features.shape[1], *HIDDEN_LAYERS, len(classes))
    step, forward, get_weights = pytorch_model(initial_weights(dimensions, rng))

    history = []
    try:
        for epoch in range(1, epochs + 1):
            order = rng.permutation(prepared.train)
            for start in range(0, len(order), batch_size):
                batch = order[start:start + batch_size]
                step(features[batch], target[batch])
            loss, accuracy = snapshot(forward, features[prepared.train], target[prepared.train])
            val_loss, val_accuracy = snapshot(forward, features[prepared.validation], target[prepared.validation])
            if not np.isfinite([loss, accuracy, val_loss, val_accuracy]).all():
                raise FloatingPointError("Non-finite training history")
            history.append((accuracy, loss, val_accuracy, val_loss, epoch))
        predictions = forward(features[prepared.test])[0].argmax(axis=1)
    except Exception as error:
        raise TrainingFailure(error, pd.DataFrame(history, columns=HISTORY_COLUMNS), get_weights()) from error

    row = {"Model": "MLP", "Layers": "32-16-8",
           **metrics(target[prepared.test], predictions, classes),
           "Epoch": epochs, "Batch Size": batch_size,
           "Split Seed": prepared.split_seed, "Training Seed": training_seed}
    arrays = {**prepared.arrays(), "predictions": predictions,
              **{f"weight_{i}": weight for i, weight in enumerate(get_weights())}}
    return pd.DataFrame([row]), pd.DataFrame(history, columns=HISTORY_COLUMNS), arrays
