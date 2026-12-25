"""
A small neural network in PyTorch.

The task: look at an 8x8 image of a handwritten digit and say which digit it is (10 classes).

This is the first project here that does not write the model by hand. PyTorch keeps track of every
operation so it can compute the gradients automatically, which is why a network with two hidden
layers is only a few lines instead of a page of calculus.

Install what it needs first:
    pip install torch scikit-learn matplotlib

Run:
    python pytorch_neural_network.py
"""

from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    raise SystemExit(
        "PyTorch is not installed.\n"
        "Open a terminal and run:  pip install torch\n"
        "then run this file again."
    )

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

# save the figures next to this file, wherever it is run from, so they never end up in a
# random folder when the script is started from another working directory
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------------------
class DigitNet(nn.Module):
    """64 inputs -> 64 hidden -> 32 hidden -> 10 outputs.

    Each hidden layer is a linear map followed by ReLU, which is what lets the network learn
    curves instead of only straight lines. Dropout switches off a random 20% of the neurons
    during training so the network cannot rely on any single one of them.
    """

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 10),
        )

    def forward(self, x):
        return self.network(x)


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def load_data(batch_size=64):
    data = load_digits()
    x = data.data.astype(np.float32) / 16.0      # pixels are 0-16, so this puts them in 0-1
    y = data.target.astype(np.int64)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    test_ds = TensorDataset(torch.from_numpy(x_test), torch.from_numpy(y_test))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)
    return train_loader, test_loader, x_train, x_test, y_train, y_test


# --------------------------------------------------------------------------------------
# Training and evaluation
# --------------------------------------------------------------------------------------
def evaluate(model, loader):
    """Accuracy over a whole loader, with the model in evaluation mode."""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            predictions = model(xb).argmax(dim=1)
            correct += (predictions == yb).sum().item()
            total += yb.size(0)
    return correct / total


def train(model, train_loader, test_loader, epochs=60, learning_rate=1e-3):
    criterion = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = {"loss": [], "train_acc": [], "test_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)

            optimiser.zero_grad()          # clear the previous gradients
            outputs = model(xb)            # forward pass
            loss = criterion(outputs, yb)  # how wrong were we
            loss.backward()                # backward pass: PyTorch computes every gradient
            optimiser.step()               # nudge every weight

            running_loss += loss.item() * yb.size(0)
            seen += yb.size(0)

        epoch_loss = running_loss / seen
        train_acc = evaluate(model, train_loader)
        test_acc = evaluate(model, test_loader)

        history["loss"].append(epoch_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)

        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}   loss {epoch_loss:.4f}   "
                  f"train {train_acc:.4f}   test {test_acc:.4f}")

    return history


def main():
    print("device:", DEVICE)
    print("torch:", torch.__version__)
    print()

    train_loader, test_loader, x_train, x_test, y_train, y_test = load_data()
    print(f"training samples: {x_train.shape[0]}   test samples: {x_test.shape[0]}")
    print(f"each image: 8x8 pixels = {x_train.shape[1]} features, 10 classes")
    print()

    model = DigitNet().to(DEVICE)
    n_parameters = sum(p.numel() for p in model.parameters())
    print(f"the network has {n_parameters} learnable parameters")
    print()

    history = train(model, train_loader, test_loader)

    final_train = evaluate(model, train_loader)
    final_test = evaluate(model, test_loader)
    print()
    print(f"final train accuracy: {final_train:.4f}")
    print(f"final test  accuracy: {final_test:.4f}")

    # per-class report and confusion matrix, computed with numpy
    model.eval()
    all_predictions = []
    with torch.no_grad():
        for xb, _ in test_loader:
            all_predictions.append(model(xb.to(DEVICE)).argmax(dim=1).cpu().numpy())
    y_pred = np.concatenate(all_predictions)

    matrix = np.zeros((10, 10), dtype=int)
    for truth, pred in zip(y_test, y_pred):
        matrix[truth, pred] += 1

    print()
    print(f"{'digit':>6}{'precision':>11}{'recall':>9}{'support':>9}")
    print("-" * 35)
    for digit in range(10):
        tp = matrix[digit, digit]
        precision = tp / matrix[:, digit].sum() if matrix[:, digit].sum() else 0.0
        recall = tp / matrix[digit, :].sum() if matrix[digit, :].sum() else 0.0
        print(f"{digit:>6}{precision:>11.3f}{recall:>9.3f}{matrix[digit, :].sum():>9d}")

    # ---- figures ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(history["loss"], color="#2f4b8b", lw=1.5)
        axes[0].set_xlabel("epoch")
        axes[0].set_ylabel("cross-entropy loss")
        axes[0].set_title("Training loss")
        axes[0].grid(alpha=0.3)

        axes[1].plot(history["train_acc"], color="#2f6f4e", lw=1.5, label="train")
        axes[1].plot(history["test_acc"], color="#8b2f4b", lw=1.5, label="test")
        axes[1].set_xlabel("epoch")
        axes[1].set_ylabel("accuracy")
        axes[1].set_title("Accuracy per epoch")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(FIG_DIR / "01_training_curves.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.6, 4.8))
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"Confusion matrix, test set ({final_test:.3f} accuracy)")
        for i in range(10):
            for j in range(10):
                if matrix[i, j]:
                    ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=8,
                            color="white" if matrix[i, j] > matrix.max() / 2 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "02_confusion_matrix.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

        print()
        print(f"figures saved in {FIG_DIR.resolve()}")
    except ImportError:
        print()
        print("matplotlib is not installed, so the figures were skipped.")


if __name__ == "__main__":
    main()
