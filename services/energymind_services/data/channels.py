"""Dataset columns -> the contract's channel names (TEAM_CONTRACTS §4: v i p q s pf e, per phase v_l1 ... p_l3).

The map is data: `configs/dataset.yaml` `channels` (another source declares its own in its own config). `v` and `i` have
no single register in a three-phase house: `v` is the mean phase voltage and `i` the sum of phase currents, both DERIVED
(so a relation that uses them cannot fail by itself; report 4.1).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

import energymind_contracts as c


@dataclass(frozen=True)
class ChannelSpec:
    name: str            # the frame column: v_l1, p, soc
    column: str          # the dataset's own column
    channel: str         # the contract's channel: v, p, soc
    phase: str
    unit: str
    kind: str = "mean"
    scale: float = 1.0   # dataset unit -> contract unit
    net_of_pv: bool = False
    declared: bool = True   # False: in the frame for the checks, but not declared in contexts nor served over the API


def parse_entry(name: str, entry, net_of_pv: set[str], undeclared: frozenset[str] = frozenset()) -> ChannelSpec:
    """One `channels.map` / `boundary.map` entry: a 4-item list or a mapping. A bad unit, phase or kind is refused."""
    if isinstance(entry, (list, tuple)):
        entry = dict(zip(("column", "channel", "phase", "unit"), entry))
    try:
        spec = ChannelSpec(name=name, column=str(entry["column"]), channel=str(entry["channel"]),
                           phase=str(entry["phase"]), unit=str(entry["unit"]), kind=str(entry.get("kind", "mean")),
                           scale=float(entry.get("scale", 1.0)), net_of_pv=str(entry["channel"]) in net_of_pv,
                           declared=name not in undeclared)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"channel {name}: incomplete entry ({exc})") from None
    for field, allowed in (("phase", c.Phase), ("unit", c.Unit), ("kind", c.ChannelKind)):
        if getattr(spec, field) not in {m.value for m in allowed}:
            raise ValueError(f"channel {name}: {field} {getattr(spec, field)!r} is not one of "
                             f"{sorted(m.value for m in allowed)}")
    return spec


class ChannelRegistry:
    def __init__(self, specs: dict[str, ChannelSpec], derived: dict[str, tuple[str, ...]],
                 derived_specs: dict[str, ChannelSpec], how: dict[str, str], unused: frozenset[str],
                 unused_prefixes: tuple[str, ...]):
        self.specs, self.derived, self._derived_specs, self._how = specs, derived, derived_specs, how
        self._unused, self._unused_prefixes = unused, unused_prefixes

    @classmethod
    def from_config(cls, cfg: dict) -> "ChannelRegistry":
        block = cfg["channels"]
        npv = set(block.get("net_of_pv") or [])
        und = frozenset(block.get("undeclared") or ())
        specs = {name: parse_entry(name, e, npv, und) for name, e in (block.get("map") or {}).items()}
        derived, dspecs, how = {}, {}, {}
        for name, d in (block.get("derived") or {}).items():
            derived[name] = tuple(d["from"])
            how[name] = d["how"]
            dspecs[name] = parse_entry(name, {"column": name, "channel": name, "phase": "total", "unit": d["unit"]}, npv,
                                       und)
        return cls(specs, derived, dspecs, how, frozenset(block.get("unused") or ()),
                   tuple(block.get("unused_prefixes") or ()))

    def columns(self) -> set[str]:
        return {s.column for s in self.specs.values()}

    def spec_of(self, name: str) -> ChannelSpec | None:
        return self.specs.get(name) or self._derived_specs.get(name)

    def is_unused(self, column: str) -> bool:
        return column in self._unused or column.startswith(self._unused_prefixes)

    def frame(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Rename to contract channels, apply each scale, add the derived columns; everything unmapped is dropped."""
        out = pd.DataFrame(index=raw.index)
        for name, spec in self.specs.items():
            if spec.column in raw.columns:
                col = raw[spec.column].astype(float)
                out[name] = col * spec.scale if spec.scale != 1.0 else col
        for name, parts in self.derived.items():
            if all(p in out.columns for p in parts):
                out[name] = out[list(parts)].mean(axis=1) if self._how[name] == "mean" else out[list(parts)].sum(axis=1)
        return out


@lru_cache(maxsize=1)
def default_registry() -> ChannelRegistry:
    from ..settings import load_dataset_config
    return ChannelRegistry.from_config(load_dataset_config())


_default = default_registry()
CANONICAL = {name: s.column for name, s in _default.specs.items()}
DERIVED = dict(_default.derived)
# per-appliance columns reveal occupants' habits (report Table 17): never used by a check
UNUSED_PREFIXES = _default._unused_prefixes
UNUSED = tuple(sorted(_default._unused))


def is_unused(column: str) -> bool:
    return _default.is_unused(column)


def canonical_frame(raw: pd.DataFrame) -> pd.DataFrame:
    return _default.frame(raw)


__all__ = ["CANONICAL", "DERIVED", "UNUSED", "ChannelRegistry", "ChannelSpec", "canonical_frame", "default_registry",
           "is_unused", "parse_entry"]
