"""Model implementations. Models are imported lazily (torch only loads for "mlp")."""

from __future__ import annotations

from typing import Literal

from idsbase.models.base import Model


def build_model(name: Literal["xgb", "rf", "mlp"]) -> Model:
    if name == "xgb":
        from idsbase.models.xgb import XGBModel

        return XGBModel()
    if name == "rf":
        from idsbase.models.rf import RFModel

        return RFModel()
    if name == "mlp":
        from idsbase.models.mlp import MLPModel

        return MLPModel()
    raise ValueError(f"unknown model: {name!r}")
