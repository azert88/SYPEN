"""Serve less than the full node context (benchmark / test bench only). Levels live in configs/context_levels.yaml."""
from __future__ import annotations

import energymind_contracts as c


class ContextLevels:
    def __init__(self, cfg: dict):
        self.version = cfg["version"]
        self.default = cfg["default"]
        self.levels = cfg["levels"]
        if self.default not in self.levels:
            raise ValueError(f"default context level {self.default!r} is not defined")

    def check(self, level: str) -> str:
        if level not in self.levels:
            raise ValueError(f"unknown context level {level!r}; defined: {sorted(self.levels)}")
        return level

    def apply(self, level: str, ctx: c.NodeContext) -> c.NodeContext | None:
        spec = self.levels[self.check(level)]
        if spec.get("serve", True) is False:
            return None
        if spec.get("keep") == "all":
            return ctx
        raw = ctx.model_dump(mode="json")
        keep = set(spec["keep"]) | {"asset"}                  # identity is the one required part
        out = {k: v for k, v in raw.items() if k in keep}
        for path in spec.get("clear", []):
            head, field = path.split(".", 1)
            part = out.get(head)
            for item in part if isinstance(part, list) else [part] if isinstance(part, dict) else []:
                if field in item:
                    item[field] = None
        return c.NodeContext.model_validate(out)


__all__ = ["ContextLevels"]
