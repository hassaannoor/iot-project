"""
la_fns.py -- Implementation of LA-FNS (Latency-Aware Fog Node Selection)
=======================================================================
(Assignment-2 code, reused unchanged by Assignment-3 for the INITIAL node selection.)
Application: IoT-based smart sprinkler irrigation for potato and mustard
crops. Soil-moisture / weather / pressure / flow sensors and field cameras
produce requests (valve-pump emergency control, zone irrigation decisions,
crop-health analytics) that are executed on farm / village / tehsil fog
nodes selected by the LA-FNS technique proposed in Assignment-1:
  * end-to-end delay model T_ij = loc + acc + up + q + exe + ret (Eq. 6)
  * EWMA load prediction, backlog based queue estimate, local reservation
  * feasibility filter (deadline, load cap, memory)              (Eq. 9)
  * priority-adaptive weighted score                              (Eq. 10)
  * group selection (replication) for critical tasks, cloud fallback
and compares it with baselines: Nearest, Random, Round-robin,
Least-loaded and Cloud-only inside a discrete-event fog simulation.

All times are in seconds, data in bits, computation in CPU cycles.
"""
import random
from dataclasses import dataclass
from typing import List, Optional

# ----------------------------------------------------------------------------
# 1. Data structures
# ----------------------------------------------------------------------------
V_SIGNAL = 2e8      # signal speed in fibre (m/s)
T_HOP = 0.001       # per-hop forwarding delay (s)
R_ACC = 20e6        # field-gateway uplink rate (bit/s), assumed Wi-Fi/4G backhaul
T_CONT = 0.002      # mean contention delay on access link (s)
RHO_MAX = 0.95      # load cap
ALPHA = 0.5         # EWMA factor
BEACON = 0.050      # beacon interval Delta (s)
K_CAND = 6          # K nearest candidates after pruning
C_MEAN = 0.3e9      # mean cycles per task (used for rho estimate)


@dataclass
class Task:
    tid: int
    t: float        # generation time
    d: float        # input size (bits)
    c: float        # cycles
    r: float        # result size (bits)
    D: float        # deadline (s)
    prio: str       # critical / normal / best-effort
    m: float        # memory needed (MB)
    gw: int = 0     # entry gateway: 0 potato field, 1 mustard field, 2 pump house
    kind: str = ""  # irrigation task type (for traces)


class FogNode:
    def __init__(self, name, f, mem, bw, dist, hops, cost, rel):
        self.name, self.f, self.mem = name, f, mem
        self.bw, self.dist, self.hops = bw, dist, hops
        self.cost, self.rel = cost, rel     # cost per Mbit, reliability
        self.profiles = None                # per-gateway (distance, hops)
        self.reset()

    def reset(self):
        self.busy_until = 0.0   # true time when queue becomes empty
        self.busy_time = 0.0    # total busy time (utilisation)
        self.arrivals = []      # arrival times at node (for lambda obs.)
        # controller-side (estimated) state
        self.q_hat = 0.0        # estimated backlog (cycles)
        self.t_hat = 0.0        # time of the estimate
        self.lam_hat = 0.0      # EWMA arrival rate (tasks/s)
        self.last_beacon = -1.0

    # network delay pieces -------------------------------------------------
    def _path(self, gw):
        return self.profiles[gw] if self.profiles else (self.dist, self.hops)

    def up(self, d, gw=0):      # Eq. (2)
        dist, hops = self._path(gw)
        return d / self.bw + dist / V_SIGNAL + hops * T_HOP

    def ret(self, r, gw=0):     # Eq. (5)
        dist, hops = self._path(gw)
        return r / self.bw + dist / V_SIGNAL + hops * T_HOP

    def true_backlog_time(self, now):
        return max(0.0, self.busy_until - now)


def build_nodes(include_cloud=True) -> List[FogNode]:
    """8 heterogeneous fog nodes (+ cloud): F1-F2 farm-level boards (e.g. Raspberry Pi
    at the pump house / field gateway), F3-F5 village or farm-cooperative edge
    servers, F6-F8 tehsil/district agri-extension micro data centres."""
    # name  GHz  MB  bw  dist(m)  hops  cost  rel
    spec = [("F1", 2e9, 512, 100e6, 1_000, 1, 0.9, 0.97),
            ("F2", 2e9, 512, 100e6, 2_000, 1, 0.9, 0.96),
            ("F3", 3e9, 1024, 80e6, 5_000, 2, 0.8, 0.97),
            ("F4", 4e9, 1024, 50e6, 10_000, 3, 0.7, 0.98),
            ("F5", 4e9, 2048, 50e6, 15_000, 3, 0.7, 0.98),
            ("F6", 6e9, 2048, 200e6, 30_000, 4, 0.5, 0.99),
            ("F7", 8e9, 4096, 500e6, 50_000, 5, 0.4, 0.99),
            ("F8", 10e9, 4096, 1e9, 80_000, 6, 0.3, 0.99)]
    nodes = [FogNode(*s) for s in spec]
    if include_cloud:
        nodes.append(FogNode("Cloud", 60e9, 10**6, 1e9, 5_000_000, 15, 0.1, 0.999))
    # three gateways: each sees the fog nodes in a rotated distance order,
    # so the "nearest" node differs per gateway
    P = [(n.dist, n.hops) for n in nodes[:8]]
    for i, n in enumerate(nodes[:8]):
        n.profiles = [P[(i + 3 * g) % 8] for g in range(3)]
    if include_cloud:
        nodes[8].profiles = [(nodes[8].dist, nodes[8].hops)] * 3
    return nodes


