
from pathlib import Path
import argparse
import csv
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


class ActionCNN(nn.Module):
    """
    Temporal 1D-CNN. Input (B, T=30, 99) -> channels = 99 joint coords, length = time.
    The same 5-frame filters slide over time (weight sharing), then global average
    pooling over time makes the prediction independent of where in the window the
    motion happens.
    """
    def __init__(self, in_channels=99, num_classes=3, hidden=64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, x):                      # x: (B, T, 99)
        h = self.features(x.transpose(1, 2))   # (B, hidden, 1)
        return self.classifier(h.squeeze(-1))


def build_model(name, seq_len, n_feat, num_classes):
    if name == "mlp":
        return ActionMLP(input_size=seq_len * n_feat, num_classes=num_classes)
    if name == "cnn":
        return ActionCNN(in_channels=n_feat, num_classes=num_classes)
    raise ValueError(name)


def load_model(exp, seed, seq_len, n_feat, num_classes):
    """Rebuild the right architecture for an experiment and load its checkpoint."""
    cfg_path = MODEL_DIR / f"{exp}_config.json"
    name = json.load(open(cfg_path))["model"] if cfg_path.exists() else "mlp"
    model = build_model(name, seq_len, n_feat, num_classes)
    model.load_state_dict(torch.load(MODEL_DIR / f"{exp}_seed{seed}.pth", weights_only=True))
    model.eval()
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Train the baseline MLP.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp", default="exp0_baseline",
                        help="experiment name (used for result file names)")
    parser.add_argument("--model", choices=["mlp", "cnn"], default="mlp")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    num_classes = len(labels)
    input_size = X_train.shape[1] * X_train.shape[2]
    print(f"X_train {X_train.shape}  X_val {X_val.shape}  classes {labels}")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create MLP model
    model = build_model(args.model, X_train.shape[1], X_train.shape[2],
                        num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.model}  parameters: {n_params:,}")
    with open(MODEL_DIR / f"{args.exp}_config.json", "w") as f:
        json.dump({"model": args.model, "n_params": n_params,
                   "batch_size": BATCH_SIZE, "epochs": EPOCHS, "lr": LEARNING_RATE}, f)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0
    best_epoch = 0
    history = []
    ckpt_path = MODEL_DIR / f"{args.exp}_seed{args.seed}.pth"

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)
        history.append([epoch + 1, train_loss, train_acc, val_loss, val_acc])

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), ckpt_path)

    # per-epoch learning curve
    with open(RESULT_DIR / f"{args.exp}_seed{args.seed}_history.csv",
              "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        w.writerows(history)

    # one summary row per run (all experiments / seeds collected here)
    summary_path = RESULT_DIR / "runs.csv"
    new_file = not summary_path.exists()
    with open(summary_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["exp", "seed", "best_epoch", "best_val_acc",
                        "final_train_acc", "final_val_acc",
                        "n_train", "n_val"])
        w.writerow([args.exp, args.seed, best_epoch, f"{best_val_acc:.4f}",
                    f"{history[-1][2]:.4f}", f"{history[-1][4]:.4f}",
                    len(train_dataset), len(val_dataset)])

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f} (epoch {best_epoch})")
    print(f"Saved: {ckpt_path}")


if __name__ == "__main__":
    main()
