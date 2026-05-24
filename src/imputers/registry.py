from __future__ import annotations

from typing import Type

from src.imputers.base import BaseImputer


IMPUTER_REGISTRY: dict[str, Type[BaseImputer]] = {}


def register_imputer(name: str, cls: Type[BaseImputer]) -> None:
    """Register an imputer class by name."""
    name = name.lower()
    if name in IMPUTER_REGISTRY:
        raise ValueError(f"Duplicate imputer name: {name}")
    IMPUTER_REGISTRY[name] = cls
    cls.name = name


def build_imputer(name: str, **kwargs) -> BaseImputer:
    """Instantiate a registered imputer."""
    import src.baselines  # noqa: F401

    name = name.lower()
    if name not in IMPUTER_REGISTRY:
        available = ", ".join(sorted(IMPUTER_REGISTRY))
        raise ValueError(f"Unknown imputer: {name}. Available: {available}")
    return IMPUTER_REGISTRY[name](**kwargs)
