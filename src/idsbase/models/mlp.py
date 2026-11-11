"""MLP baseline (CPU, class-weighted loss, early stopping on validation loss)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from idsbase.models.preprocess import LogStandardiser
from idsbase.models.weights import balanced_class_weights

PREDICT_BATCH = 65_536
WEIGHTS_NAME = "mlp.pt"
META_NAME = "mlp.json"


def build_network(d: int, hidden: list[int], dropout: float, out: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = d
    for h in hidden:
        layers += [nn.Linear(prev, int(h)), nn.ReLU(), nn.Dropout(dropout)]
        prev = int(h)
    layers.append(nn.Linear(prev, out))
    return nn.Sequential(*layers)


class MLPModel:
    def __init__(self) -> None:
        self.network: nn.Module | None = None
        self.transformer: LogStandardiser = LogStandardiser()
        self.params: dict = {}
        self.n_classes: int = 2
        self.n_features: int = 0
        self.fitted_params: dict = {}

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.transformer.transform(X)

    def fit(self, X_train, y_train, X_val, y_val, params, n_classes, seed) -> None:
        prev_det = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            self._fit(X_train, y_train, X_val, y_val, params, n_classes, seed)
        finally:
            torch.use_deterministic_algorithms(prev_det)

    def _fit(self, X_train, y_train, X_val, y_val, params, n_classes, seed) -> None:
        torch.manual_seed(seed)
        self.params = dict(params)
        self.n_classes = n_classes
        binary = n_classes == 2
        y_train = np.asarray(y_train)
        y_val = np.asarray(y_val)

        self.transformer = LogStandardiser().fit(X_train)  # train rows only
        Xt = torch.from_numpy(self.transform(X_train))
        Xv = torch.from_numpy(self.transform(X_val))
        clipped_val = self.transformer.clipped_last
        self.n_features = int(Xt.shape[1])

        self.network = build_network(
            self.n_features, params["hidden"], params["dropout"], 1 if binary else n_classes
        )
        if binary:
            n_pos = float((y_train == 1).sum())
            if n_pos == 0 or n_pos == len(y_train):
                raise ValueError("binary MLP needs both classes present in y_train")
            pos_weight = torch.tensor([(len(y_train) - n_pos) / n_pos], dtype=torch.float32)
            yt = torch.from_numpy(y_train.astype(np.float32))
            yv = torch.from_numpy(y_val.astype(np.float32))
            train_crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            val_crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="sum")
            val_denominator = float(len(y_val))
        else:
            w = balanced_class_weights(y_train, n_classes)
            weight = torch.tensor(w, dtype=torch.float32)
            yt = torch.from_numpy(y_train.astype(np.int64))
            yv = torch.from_numpy(y_val.astype(np.int64))
            train_crit = nn.CrossEntropyLoss(weight=weight)
            val_crit = nn.CrossEntropyLoss(weight=weight, reduction="sum")
            val_denominator = float(w[y_val.astype(np.int64)].sum())
            if val_denominator <= 0:
                raise ValueError(
                    "no validation row belongs to a class present in y_train; "
                    "validation loss is undefined"
                )

        def logits_of(x: torch.Tensor) -> torch.Tensor:
            out = self.network(x)
            return out.squeeze(1) if binary else out

        gen = torch.Generator().manual_seed(seed)
        bs = int(params["batch_size"])
        n = len(Xt)
        opt = torch.optim.Adam(self.network.parameters(), lr=params["lr"])

        best_loss = float("inf")
        best_state = copy.deepcopy(self.network.state_dict())
        bad = 0
        epochs = 0
        for _ in range(int(params["max_epochs"])):
            epochs += 1
            self.network.train()
            perm = torch.randperm(n, generator=gen)
            for i in range(0, n, bs):
                idx = perm[i : i + bs]
                xb, yb = Xt[idx], yt[idx]
                opt.zero_grad()
                train_crit(logits_of(xb), yb).backward()
                opt.step()

            self.network.eval()
            total = 0.0
            with torch.no_grad():
                for i in range(0, len(Xv), PREDICT_BATCH):
                    sl = slice(i, i + PREDICT_BATCH)
                    total += float(val_crit(logits_of(Xv[sl]), yv[sl]))
            val_loss = total / val_denominator
            if not np.isfinite(val_loss):
                raise RuntimeError(f"MLP validation loss became non-finite at epoch {epochs}")
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(self.network.state_dict())
                bad = 0
            else:
                bad += 1
                if bad >= int(params["patience"]):
                    break

        self.network.load_state_dict(best_state)
        self.network.eval()
        self.fitted_params = {
            **self.params,
            "epochs_trained": epochs,
            "best_val_loss": best_loss,
            "clipped_val": int(clipped_val),
        }

    def predict_scores(self, X) -> np.ndarray:
        Xt = torch.from_numpy(self.transform(X))
        self.network.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(Xt), PREDICT_BATCH):
                logits = self.network(Xt[i : i + PREDICT_BATCH])
                if self.n_classes == 2:
                    outs.append(torch.sigmoid(logits.squeeze(1)))
                else:
                    outs.append(torch.softmax(logits, dim=1))
        if not outs:
            shape = (0,) if self.n_classes == 2 else (0, self.n_classes)
            return np.zeros(shape, dtype=np.float64)
        return torch.cat(outs).numpy().astype(np.float64)

    def save(self, dir: Path) -> None:
        dir = Path(dir)
        dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.network.state_dict(), dir / WEIGHTS_NAME)
        meta = {
            "params": self.params,
            "n_classes": self.n_classes,
            "n_features": self.n_features,
            "transformer": self.transformer.to_dict(),
            "fitted_params": self.fitted_params,
        }
        (dir / META_NAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, dir: Path) -> MLPModel:
        dir = Path(dir)
        meta = json.loads((dir / META_NAME).read_text(encoding="utf-8"))
        obj = cls()
        obj.params = meta["params"]
        obj.n_classes = meta["n_classes"]
        obj.n_features = meta["n_features"]
        obj.transformer = LogStandardiser.from_dict(meta["transformer"])
        obj.fitted_params = meta["fitted_params"]
        p = obj.params
        obj.network = build_network(
            obj.n_features, p["hidden"], p["dropout"], 1 if obj.n_classes == 2 else obj.n_classes
        )
        obj.network.load_state_dict(torch.load(dir / WEIGHTS_NAME, weights_only=True))
        obj.network.eval()
        return obj
