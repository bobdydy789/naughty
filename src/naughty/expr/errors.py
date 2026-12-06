"""Base exception hierarchy for the naughty DSL and compiler."""

from __future__ import annotations


class NaughtyError(Exception):
    """Base exception for all naughty DSL and compilation errors."""


class InvalidExprError(NaughtyError):
    """Raised when an expression violates DSL typing, causality, or scoping invariants."""


class CompilationError(NaughtyError):
    """Raised when strategy compilation or instrument binding fails."""


__all__ = [
    "CompilationError",
    "InvalidExprError",
    "NaughtyError",
]
