"""Parameterized sweep domains (``Range``, ``Choice``) and ``@strategy`` template decorator."""

from dataclasses import dataclass, replace
from typing import (
    Annotated,
    Any,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    overload,
)
lazy import importlib
lazy import inspect
lazy import itertools
lazy import sys
lazy from collections.abc import Callable
lazy from decimal import Decimal
lazy from types import SimpleNamespace

from naughty.expr import InvalidExprError
from naughty.expr.validation import require_finite_number
from naughty.strategy.builder import Strategy
from naughty.strategy.specs import _validate_strategy_name


@dataclass(frozen=True, slots=True)
class Range:
    """Inclusive numeric sweep range ``[start, stop]`` stepped by ``step``."""

    start: int | float
    stop: int | float
    step: int | float = 1

    def __post_init__(self) -> None:
        start = require_finite_number(self.start, "Range.start")
        stop = require_finite_number(self.stop, "Range.stop")
        step = require_finite_number(self.step, "Range.step")
        if step == 0:
            raise InvalidExprError("Range.step must be non-zero.")
        if step > 0 and stop < start:
            raise InvalidExprError(
                f"Range with positive step ({step}) requires stop ({stop}) >= start ({start})."
            )
        if step < 0 and stop > start:
            raise InvalidExprError(
                f"Range with negative step ({step}) requires stop ({stop}) <= start ({start})."
            )

    def values(self) -> tuple[int | float, ...]:
        """Materialize all grid points from ``start`` through ``stop`` inclusive."""
        if (
            isinstance(self.start, int)
            and isinstance(self.stop, int)
            and isinstance(self.step, int)
        ):
            return tuple(range(self.start, self.stop + (1 if self.step > 0 else -1), self.step))

        d_start = Decimal(str(self.start))
        d_stop = Decimal(str(self.stop))
        d_step = Decimal(str(self.step))
        floats: list[float] = []
        idx = 0
        while True:
            cur_d = d_start + idx * d_step
            if (cur_d > d_stop) if d_step > 0 else (cur_d < d_stop):
                break
            floats.append(0.0 if cur_d == 0 else float(cur_d))
            idx += 1
        return tuple(floats)


@dataclass(frozen=True, slots=True, init=False)
class Choice[T]:
    """Discrete sweep domain over explicit candidate options."""

    options: tuple[T, ...]

    def __init__(self, *options: T) -> None:
        if not options:
            raise InvalidExprError("Choice() requires at least one option.")
        object.__setattr__(self, "options", tuple(options))

    def values(self) -> tuple[T, ...]:
        """Return candidate options in declaration order."""
        return self.options


@dataclass(frozen=True, slots=True)
class ParamSpec:
    """Extracted parameter metadata from a ``@strategy`` function signature."""

    name: str
    annotation: Any
    default: Any = None
    has_default: bool = False
    domain: Range | Choice[Any] | None = None

    def values(self) -> tuple[Any, ...]:
        """Return sweep candidate values (from ``domain`` or singleton ``default``)."""
        if self.domain is not None:
            return self.domain.values()
        if self.has_default:
            return (self.default,)
        raise InvalidExprError(
            f"Parameter {self.name!r} has neither a Range/Choice sweep domain nor a default value."
        )


def _resolve_template_attr(module_name: str, qualname: str) -> Any:
    obj: Any = importlib.import_module(module_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def _find_decorated_template_ref(
    fn: Callable[..., Any],
    wrapper: object,
) -> tuple[str, str] | None:
    mod_name = getattr(fn, "__module__", None)
    qualname = getattr(fn, "__qualname__", None)
    if (
        not isinstance(mod_name, str)
        or not mod_name
        or not isinstance(qualname, str)
        or not qualname
        or "<locals>" in qualname
    ):
        return None
    obj: Any = sys.modules.get(mod_name)
    if obj is None:
        return None
    for part in qualname.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            return None
    if obj is wrapper:
        return (mod_name, qualname)
    return None


@dataclass(frozen=True, slots=True)
class StrategyTemplate[**P]:
    """Immutable parameterized strategy template produced by ``@strategy``."""

    name: str
    fn: Callable[P, Strategy]
    params: tuple[ParamSpec, ...]

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> Strategy:
        """Instantiate an immutable ``Strategy`` with the given scalar arguments."""
        return self.build(*args, **kwargs)

    def build(self, *args: P.args, **kwargs: P.kwargs) -> Strategy:
        """Bind concrete parameters and return an immutable ``Strategy``."""
        strat = self.fn(*args, **kwargs)
        if not isinstance(strat, Strategy):
            raise InvalidExprError(
                f"@strategy function {self.name!r} must return a Strategy instance, "
                f"got {type(strat).__name__!r}."
            )
        if strat.name == "unnamed":
            return replace(strat, name=self.name)
        return strat

    def expand_grid(
        self,
        where: Callable[[SimpleNamespace], bool] | None = None,
    ) -> list[tuple[dict[str, Any], Strategy]]:
        """Expand cartesian parameter grid and evaluate ``where`` in the parent process."""
        call_fn = cast("Callable[..., Strategy]", self.build)
        names = [p.name for p in self.params]
        domains = [p.values() for p in self.params]
        expanded: list[tuple[dict[str, Any], Strategy]] = []
        for combo in itertools.product(*domains):
            param_dict = dict(zip(names, combo, strict=True))
            if where is not None and not bool(where(SimpleNamespace(**param_dict))):
                continue
            expanded.append((param_dict, call_fn(**param_dict)))
        return expanded

    def __reduce__(self) -> tuple[Any, ...]:
        ref = _find_decorated_template_ref(self.fn, self)
        if ref is not None:
            return (_resolve_template_attr, ref)
        return (StrategyTemplate, (self.name, self.fn, self.params))


def _callable_name(fn: object) -> str:
    raw = getattr(fn, "__name__", None)
    return raw if isinstance(raw, str) and raw else type(fn).__name__


def _resolve_param_hint(
    param_name: str,
    raw_annotation: Any,
    hints: dict[str, Any],
    fallback_ns: dict[str, Any],
    fn_name: str,
) -> Any:
    if param_name in hints:
        return hints[param_name]
    if not isinstance(raw_annotation, str):
        return raw_annotation
    try:
        return eval(raw_annotation, fallback_ns, fallback_ns)
    except (NameError, SyntaxError, TypeError, AttributeError) as exc:
        if any(tok in raw_annotation for tok in ("Annotated", "Range(", "Choice(")):
            raise InvalidExprError(
                f"Failed to resolve sweep annotation {raw_annotation!r} for parameter "
                f"{param_name!r} in @strategy {fn_name!r}: {exc}"
            ) from exc
        return raw_annotation


def _extract_param_specs(fn: Callable[..., Any]) -> tuple[ParamSpec, ...]:
    fn_name = _callable_name(fn)
    sig = inspect.signature(fn)
    fallback_ns: dict[str, Any] = {
        "Annotated": Annotated,
        "Choice": Choice,
        "Range": Range,
        "Strategy": Strategy,
    }
    fn_globals = getattr(fn, "__globals__", None)
    if isinstance(fn_globals, dict):
        fallback_ns.update(fn_globals)
    try:
        hints = get_type_hints(fn, globalns=fallback_ns, localns=fallback_ns, include_extras=True)
    except NameError, TypeError, AttributeError:
        hints = {}

    specs: list[ParamSpec] = []
    for param_name, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise InvalidExprError(
                f"@strategy function {fn_name!r} cannot use variadic parameter {param_name!r}; "
                "declare explicit scalar parameters."
            )
        raw_hint = _resolve_param_hint(param_name, param.annotation, hints, fallback_ns, fn_name)
        base_ann: Any = raw_hint
        domain: Range | Choice[Any] | None = None
        if get_origin(raw_hint) is Annotated:
            ann_args = get_args(raw_hint)
            base_ann = ann_args[0]
            for extra in ann_args[1:]:
                if isinstance(extra, Range | Choice):
                    if domain is not None:
                        raise InvalidExprError(
                            f"Parameter {param_name!r} in {fn_name!r} has multiple "
                            "Range/Choice sweep annotations."
                        )
                    domain = extra

        has_default = param.default is not inspect.Parameter.empty
        default_val = param.default if has_default else None
        specs.append(
            ParamSpec(
                name=param_name,
                annotation=base_ann,
                default=default_val,
                has_default=has_default,
                domain=domain,
            )
        )
    return tuple(specs)


@overload
def strategy[**P](fn: Callable[P, Strategy], /) -> StrategyTemplate[P]: ...
@overload
def strategy[**P](
    fn: None = None,
    /,
    *,
    name: str | None = None,
) -> Callable[[Callable[P, Strategy]], StrategyTemplate[P]]: ...
def strategy[**P](
    fn: Callable[P, Strategy] | None = None,
    /,
    *,
    name: str | None = None,
) -> StrategyTemplate[P] | Callable[[Callable[P, Strategy]], StrategyTemplate[P]]:
    """Decorate a typed strategy builder function into a ``StrategyTemplate``."""

    def _wrap(target: Callable[P, Strategy]) -> StrategyTemplate[P]:
        if not callable(target):
            raise InvalidExprError(f"@strategy expected a callable, got {target!r}.")
        resolved_name = _validate_strategy_name(
            name if name is not None else _callable_name(target)
        )
        params = _extract_param_specs(target)
        return StrategyTemplate(name=resolved_name, fn=target, params=params)

    if fn is not None:
        return _wrap(fn)
    return _wrap


__all__ = [
    "Choice",
    "ParamSpec",
    "Range",
    "StrategyTemplate",
    "strategy",
]
