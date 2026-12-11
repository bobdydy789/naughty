# Strategy Authoring

<details>
<summary>Relevant source files</summary>

- [src/naughty/strategy/__init__.py](../src/naughty/strategy/__init__.py)
- [src/naughty/strategy/builder.py](../src/naughty/strategy/builder.py)
- [src/naughty/strategy/specs.py](../src/naughty/strategy/specs.py)
- [tests/test_live_venues_dynamic_mode_b.py](../tests/test_live_venues_dynamic_mode_b.py)

</details>

A `naughty` strategy is a value, not a subclass. Users compose an immutable `Strategy` dataclass with fluent, `replace`-based methods, then lower it to a validated `StrategyPlan` via `.inspect()` and finally to a Nautilus strategy via `.compile()`.

`Strategy` is declared as `@dataclass(frozen=True, slots=True)` with every authoring decision stored as an explicit field (`universe_spec`, `long_rule`/`short_rule`, `size_spec`, `weights_spec`, risk specs, `adapters`, `watched`) [src/naughty/strategy/builder.py#L90-L117](../src/naughty/strategy/builder.py#L90-L117). `__post_init__` type-checks every spec field and rejects illegal combinations such as a shared `stop_loss` together with directional `long_stop_loss`/`short_stop_loss` [src/naughty/strategy/builder.py#L118-L168](../src/naughty/strategy/builder.py#L118-L168). All public exports of the authoring layer live in [src/naughty/strategy/__init__.py#L1-L101](../src/naughty/strategy/__init__.py#L1-L101)

Sources: [src/naughty/strategy/builder.py#L90-L168](../src/naughty/strategy/builder.py#L90-L168), [src/naughty/strategy/__init__.py#L1-L101](../src/naughty/strategy/__init__.py#L1-L101)

## Authoring pipeline

Every builder method returns a new `Strategy` (e.g. `named` is a one-line `replace` [src/naughty/strategy/builder.py#L170-L172](../src/naughty/strategy/builder.py#L170-L172)), so strategies are safely shareable across sweeps and processes. Authoring terminates in `inspect()` → `StrategyPlan` [src/naughty/strategy/builder.py#L710-L718](../src/naughty/strategy/builder.py#L710-L718) and `compile()` → `NaughtyStrategy` via `compile_strategy` [src/naughty/strategy/builder.py#L1228-L1263](../src/naughty/strategy/builder.py#L1228-L1263)

Sources: [src/naughty/strategy/builder.py#L170-L191](../src/naughty/strategy/builder.py#L170-L191), [src/naughty/strategy/builder.py#L710-L830](../src/naughty/strategy/builder.py#L710-L830), [src/naughty/strategy/builder.py#L1228-L1263](../src/naughty/strategy/builder.py#L1228-L1263), [src/naughty/strategy/plan.py#L226-L275](../src/naughty/strategy/plan.py#L226-L275), [src/naughty/strategy/template.py#L108-L146](../src/naughty/strategy/template.py#L108-L146)

## Mode A vs Mode B

A strategy must pick exactly one execution mode. `_validate_mode_and_specs` raises if `.long`/`.short` (Mode A) is combined with `.weights` (Mode B), and also if neither is declared [src/naughty/strategy/builder.py#L918-L943](../src/naughty/strategy/builder.py#L918-L943) Mode A then requires an explicit `.size(...)` policy [src/naughty/strategy/builder.py#L1070-L1074](../src/naughty/strategy/builder.py#L1070-L1074) while Mode B rejects Mode-A-only features (`.size`, `.take_profit`, `.trailing_stop`, `.max_hold`, `.scale_out`, directional stops, `.entry_conflict`) [src/naughty/strategy/builder.py#L1150-L1199](../src/naughty/strategy/builder.py#L1150-L1199)

| Mode | Entry point | Key specs | Mode constant |
| --- | --- | --- | --- |
| Mode A (discrete signals) | `.long(enter=, exit=)` / `.short(...)` [src/naughty/strategy/builder.py#L280-L322](../src/naughty/strategy/builder.py#L280-L322) | `SideRule`, `OrderSpec`, `SizeSpec`, `ScaleOutSpec`, `DurationSpec` | `StrategyMode.MODE_A` [src/naughty/strategy/specs.py#L778-L782](../src/naughty/strategy/specs.py#L778-L782) |
| Mode B (target weights) | `.weights(expr \| {sym: expr}, model=...)` [src/naughty/strategy/builder.py#L412-L476](../src/naughty/strategy/builder.py#L412-L476) | `WeightsSpec`, `DriftMode`, `PortfolioModel` | `StrategyMode.MODE_B` [src/naughty/strategy/specs.py#L778-L782](../src/naughty/strategy/specs.py#L778-L782) |

Mode B dict legs additionally forbid unbound leaf bar fields and `.cs` operators per leg [src/naughty/strategy/builder.py#L1211-L1226](../src/naughty/strategy/builder.py#L1211-L1226); the default drift metric is `BASKET_MAX` for dict legs and `PER_LEG` otherwise [src/naughty/strategy/builder.py#L435-L463](../src/naughty/strategy/builder.py#L435-L463)

Sources: [src/naughty/strategy/builder.py#L280-L322](../src/naughty/strategy/builder.py#L280-L322), [src/naughty/strategy/builder.py#L412-L476](../src/naughty/strategy/builder.py#L412-L476), [src/naughty/strategy/builder.py#L918-L943](../src/naughty/strategy/builder.py#L918-L943), [src/naughty/strategy/builder.py#L1070-L1226](../src/naughty/strategy/builder.py#L1070-L1226), [src/naughty/strategy/specs.py#L770-L782](../src/naughty/strategy/specs.py#L770-L782)

## Builder methods and spec value objects

Signal and execution semantics are captured by small frozen value objects in `naughty/strategy/specs.py`: `DurationSpec`/`parse_duration` for `'3b'`/`'4h'` literals [src/naughty/strategy/specs.py#L141-L198](../src/naughty/strategy/specs.py#L141-L198). `ScaleOutSpec` for 2-leg partial exits with breakeven and runner legs [src/naughty/strategy/specs.py#L700-L743](../src/naughty/strategy/specs.py#L700-L743) plus the policy enums `ReenterMode`, `OppositePolicy`, `EntryConflictPolicy`, `DriftMode` [src/naughty/strategy/specs.py#L749-L782](../src/naughty/strategy/specs.py#L749-L782) Builder methods are thin: they coerce scalars to `Expr` via `_coerce_float_expr`/`_coerce_bool_expr`, parse string literals into enums via `_parse_enum`, and `replace` the corresponding field — e.g. `.stop_loss(...)` [src/naughty/strategy/builder.py#L478-L546](../src/naughty/strategy/builder.py#L478-L546). `.take_profit(...)` [src/naughty/strategy/builder.py#L548-L586](../src/naughty/strategy/builder.py#L548-L586). `.trailing_stop(...)` [src/naughty/strategy/builder.py#L588-L602](../src/naughty/strategy/builder.py#L588-L602). `.max_hold(...)` [src/naughty/strategy/builder.py#L604-L626](../src/naughty/strategy/builder.py#L604-L626). `.session_flatten(...)` [src/naughty/strategy/builder.py#L628-L630](../src/naughty/strategy/builder.py#L628-L630). `.scale_out(...)` [src/naughty/strategy/builder.py#L632-L697](../src/naughty/strategy/builder.py#L632-L697) and `.watch(**exprs)` for telemetry [src/naughty/strategy/builder.py#L699-L708](../src/naughty/strategy/builder.py#L699-L708)

`.size(...)` enforces exactly one of `pct_equity=`, `risk_pct=`, `equal_weight=True`, `qty=` and at most one of `max_gross`/`max_leverage` [src/naughty/strategy/builder.py#L334-L380](../src/naughty/strategy/builder.py#L334-L380). For full argument-by-argument detail, see [Strategy Builder and Specs](./3.1-strategy-builder-and-specs.md).

Sources: [src/naughty/strategy/builder.py#L334-L708](../src/naughty/strategy/builder.py#L334-L708), [src/naughty/strategy/specs.py#L141-L198](../src/naughty/strategy/specs.py#L141-L198), [src/naughty/strategy/specs.py#L700-L782](../src/naughty/strategy/specs.py#L700-L782)

## Universe and portfolio models

`.universe(...)` configures the Stage-1 point-in-time tradable universe, accepting either a positional `Universe` instance or keyword form (`where`, `by`, `top`, `bottom`, `every`, `anchor`, `buffer`, `min_age`, `min_size`, `max_stale`, `on_drop`, `exclude`) — the two forms cannot be mixed [src/naughty/strategy/builder.py#L193-L260](../src/naughty/strategy/builder.py#L193-L260). `Universe` validates that `top=`/`bottom=` are mutually exclusive and require `by=`, that `buffer>0` requires a ranked universe, and defaults ranked reconstitution to `every="1d"` [src/naughty/strategy/specs.py#L882-L957](../src/naughty/strategy/specs.py#L882-L957)

Mode B can delegate weight production to a `PortfolioModel` passed as `weights(model=...)` [src/naughty/strategy/builder.py#L397-L476](../src/naughty/strategy/builder.py#L397-L476) Model metadata feeds inspection through `model_exclude_symbols`, `model_required_streams` and `model_warmup_bars` [src/naughty/strategy/builder.py#L725-L824](../src/naughty/strategy/builder.py#L725-L824); related building blocks (`CompositePortfolioModel`, `SleeveSpec`, `EwmaVolTargetAllocator`, `CausalBarRollup`) are exported from [src/naughty/portfolio.py#L1813-L1829](../src/naughty/portfolio.py#L1813-L1829) For details, see [Point-in-Time Universe and Portfolio Models](./3.2-pit-universe-and-portfolio-models.md).

Sources: [src/naughty/strategy/builder.py#L193-L260](../src/naughty/strategy/builder.py#L193-L260), [src/naughty/strategy/builder.py#L397-L476](../src/naughty/strategy/builder.py#L397-L476), [src/naughty/strategy/builder.py#L725-L824](../src/naughty/strategy/builder.py#L725-L824), [src/naughty/strategy/specs.py#L882-L957](../src/naughty/strategy/specs.py#L882-L957), [src/naughty/portfolio.py#L1813-L1829](../src/naughty/portfolio.py#L1813-L1829)

## Static inspection: `StrategyPlan`

`inspect()` validates mode/spec invariants, resolves the universe for the timeframe, then walks every root expression through `_SlotBuilder` to produce a deduplicated topological slot tape, interning the Stage-1 universe mask *before* Stage-2 cross-sectional weights/signals [src/naughty/strategy/builder.py#L719-L819](../src/naughty/strategy/builder.py#L719-L819). It also collects referenced symbols and required auxiliary streams, picks `min_resolution` (`tick` when post-only limit entries are used) [src/naughty/strategy/builder.py#L945-L952](../src/naughty/strategy/builder.py#L945-L952) and checks attached adapter capabilities — raising `CompilationError` for missing streams or insufficient resolution, and emitting warnings when aux streams are used without `.use(...)` adapters [src/naughty/strategy/builder.py#L954-L1016](../src/naughty/strategy/builder.py#L954-L1016)

The resulting `StrategyPlan` carries the slot tape, timeframes, per-timeframe warmup, instrument map, traded vs reference symbols, required streams and every root slot index [src/naughty/strategy/plan.py#L226-L285](../src/naughty/strategy/plan.py#L226-L285) Instrument aliases are resolved by `resolve_instrument_map` [src/naughty/strategy/plan.py#L48-L89](../src/naughty/strategy/plan.py#L48-L89)

For details, see [Strategy Plan and Static Inspection](./3.3-strategy-plan-and-static-inspection.md).

Sources: [src/naughty/strategy/builder.py#L710-L830](../src/naughty/strategy/builder.py#L710-L830), [src/naughty/strategy/builder.py#L945-L1068](../src/naughty/strategy/builder.py#L945-L1068), [src/naughty/strategy/plan.py#L48-L89](../src/naughty/strategy/plan.py#L48-L89), [src/naughty/strategy/plan.py#L210-L285](../src/naughty/strategy/plan.py#L210-L285), [src/naughty/strategy/plan.py#L352-L460](../src/naughty/strategy/plan.py#L352-L460)

## Parameterized templates

`@nt.strategy` wraps a function returning a `Strategy` into a `StrategyTemplate`, which binds concrete arguments via `build()` (defaulting the strategy name to the template name when still `"unnamed"`) and materializes the cartesian grid via `expand_grid(where=...)` [src/naughty/strategy/template.py#L108-L146](../src/naughty/strategy/template.py#L108-L146) Sweep domains are declared with `Range(start, stop, step)` [src/naughty/strategy/template.py#L25-L68](../src/naughty/strategy/template.py#L25-L68) and `Choice(*options)` [src/naughty/strategy/template.py#L71-L84](../src/naughty/strategy/template.py#L71-L84) attached as `Annotated[...]` parameter metadata and extracted into `ParamSpec` records by `_extract_param_specs` [src/naughty/strategy/template.py#L87-L105](../src/naughty/strategy/template.py#L87-L105), [src/naughty/strategy/template.py#L176-L200](../src/naughty/strategy/template.py#L176-L200). For details, see [Parameterized Templates (`@nt.strategy`)](./3.4-parameterized-templates.md).

Sources: [src/naughty/strategy/template.py#L25-L146](../src/naughty/strategy/template.py#L25-L146), [src/naughty/strategy/template.py#L176-L200](../src/naughty/strategy/template.py#L176-L200)

## Adapters and resolution

`.use(adapter, ...)` merges adapter instances onto the strategy, rejecting anything that is not an `AdapterProtocol` and de-duplicating repeats [src/naughty/strategy/builder.py#L174-L187](../src/naughty/strategy/builder.py#L174-L187); `.resolution("auto"|"bar"|"tick")` overrides the inferred execution/data resolution [src/naughty/strategy/builder.py#L189-L191](../src/naughty/strategy/builder.py#L189-L191) which `inspect()` otherwise derives automatically [src/naughty/strategy/builder.py#L945-L952](../src/naughty/strategy/builder.py#L945-L952) Adapter details are covered in the Data Adapters section.

Sources: [src/naughty/strategy/builder.py#L174-L191](../src/naughty/strategy/builder.py#L174-L191), [src/naughty/strategy/builder.py#L945-L952](../src/naughty/strategy/builder.py#L945-L952)
