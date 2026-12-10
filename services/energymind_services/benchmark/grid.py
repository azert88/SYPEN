"""The published SimBench low-voltage grid, re-solved with pandapower for the steps an incident touches.

Same network and the same load/PV mapping as the Phase 1 dataset builder (baseline_dataset/grid.py): one SimBench
load per house, PV as a static generator on the house's bus. A real event is applied to the GRID (slack voltage,
loads, PV, lines, transformer) and every meter then follows the new state (report 4.3: "a real event changes the
state of the grid consistently, so relations hold").
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class GridState:
    converged: bool
    vm_pu: dict[str, float] = field(default_factory=dict)      # per house bus
    trafo_p_w: float = 0.0                                       # LV side, positive = supplied to the houses
    trafo_q_var: float = 0.0
    trafo_vm_pu: float = 0.0
    energised: dict[str, bool] = field(default_factory=dict)    # False = house disconnected


class GridModel:
    def __init__(self, simbench_code: str, inventory: pd.DataFrame):
        import simbench as sb
        warnings.filterwarnings("ignore")
        self.code = simbench_code
        self.net = sb.get_simbench_net(simbench_code)
        self.net.sgen["p_mw"] = 0.0
        self.net.load["scaling"] = 1.0
        self.net.sgen["scaling"] = 1.0
        self.inventory = inventory.set_index("house_id")
        names = self.net.load.reset_index().set_index("name")["index"]
        self.load_idx = {h: int(names[r["name"]]) for h, r in self.inventory.iterrows()}
        self.bus_of = {h: int(r["bus"]) for h, r in self.inventory.iterrows()}
        pv = self.net.sgen.reset_index().drop_duplicates("bus").set_index("bus")["index"]
        self.sgen_idx = {h: int(pv[self.bus_of[h]]) for h in self.inventory.index
                         if bool(self.inventory.loc[h, "has_pv"]) and self.bus_of[h] in pv.index}
        self.trafo_lv_bus = int(self.net.trafo.lv_bus.iloc[0])
        self.base_ext_vm = float(self.net.ext_grid.vm_pu.iloc[0])

    @property
    def houses(self) -> list[str]:
        return list(self.inventory.index)

    def lines_downstream(self, house: str) -> list[int]:
        """Lines whose opening disconnects this house (its path to the transformer)."""
        import networkx as nx
        g = nx.Graph()
        for i, l in self.net.line.iterrows():          # the full network, whatever the last solve switched
            g.add_edge(int(l.from_bus), int(l.to_bus), idx=int(i))
        path = nx.shortest_path(g, self.trafo_lv_bus, self.bus_of[house])
        return [g[a][b]["idx"] for a, b in zip(path[:-1], path[1:])]

    def houses_behind(self, line_idx: int) -> list[str]:
        """Houses disconnected when this line opens."""
        import networkx as nx
        g = nx.Graph()
        for i, l in self.net.line.iterrows():          # the full network, whatever the last solve switched
            if int(i) != line_idx:
                g.add_edge(int(l.from_bus), int(l.to_bus))
        g.add_node(self.trafo_lv_bus)
        reach = nx.node_connected_component(g, self.trafo_lv_bus)
        return [h for h in self.houses if self.bus_of[h] not in reach]

    def solve(self, p_load_w: dict[str, float], q_load_var: dict[str, float], pv_w: dict[str, float], *,
              ext_vm_pu: float | None = None, open_lines=(), trafo_in_service: bool = True) -> GridState:
        import pandapower as pp
        net = self.net
        for h, li in self.load_idx.items():
            net.load.at[li, "p_mw"] = p_load_w.get(h, 0.0) / 1e6
            net.load.at[li, "q_mvar"] = q_load_var.get(h, 0.0) / 1e6
        for h, si in self.sgen_idx.items():
            net.sgen.at[si, "p_mw"] = pv_w.get(h, 0.0) / 1e6
        net.ext_grid.at[net.ext_grid.index[0], "vm_pu"] = self.base_ext_vm if ext_vm_pu is None else ext_vm_pu
        net.line["in_service"] = True
        for li in open_lines:
            net.line.at[li, "in_service"] = False
        net.trafo["in_service"] = trafo_in_service
        try:
            pp.runpp(net, init="auto", check_connectivity=True)
        except Exception:  # noqa: BLE001 - non-convergence is a system condition, reported, never a label
            return GridState(converged=False)
        vm = net.res_bus.vm_pu
        state = GridState(converged=True, trafo_vm_pu=float(np.nan_to_num(vm.at[self.trafo_lv_bus])))
        for h in self.houses:
            v = vm.at[self.bus_of[h]]
            state.energised[h] = bool(np.isfinite(v) and v > 0)
            state.vm_pu[h] = float(v) if np.isfinite(v) else 0.0
        if trafo_in_service:
            state.trafo_p_w = float(net.res_trafo.p_lv_mw.iloc[0]) * -1e6
            state.trafo_q_var = float(net.res_trafo.q_lv_mvar.iloc[0]) * -1e6
        return state
