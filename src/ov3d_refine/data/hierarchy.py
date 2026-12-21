"""Lexical class hierarchy of a vocabulary, derived from its class names alone (decision priors of the semantics).

A subordinate class is one whose name ends in the name of another class in the vocabulary ("office chair" -> "chair",
"shower wall" -> "wall"; hyphens count as spaces, the longest proper word suffix is the parent). Neither annotations
nor external lexical tables are used.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def parent_classes(class_names: Sequence[str]) -> list[int]:
    """Per class the index of the class named by the longest proper word suffix of its name, else -1."""
    index = {name.replace("-", " "): i for i, name in enumerate(class_names)}
    parents = []
    for name in class_names:
        words = name.replace("-", " ").split()
        parents.append(next((index[" ".join(words[k:])] for k in range(1, len(words))
                             if " ".join(words[k:]) in index), -1))
    return parents


def subordinate_prior(class_names: Sequence[str], rho: float) -> np.ndarray:
    """[C] decision-prior multipliers (``semantics.subordinate_prior``): ``rho`` for every subordinate class,
    1 for all others."""
    prior = np.ones(len(class_names), np.float64)
    for c, b in enumerate(parent_classes(class_names)):
        if b >= 0:
            prior[c] = rho
    return prior
