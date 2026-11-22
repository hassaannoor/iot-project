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


# ----------------------------------------------------------------------------
# 2. Workload generator (Poisson arrivals, three priority classes)
# ----------------------------------------------------------------------------
def generate_tasks(rate, duration, rng) -> List[Task]:
    tasks, t, tid = [], 0.0, 0
    while True:
        t += rng.expovariate(rate)
        if t > duration:
            break
        u = rng.random()
        if u < 0.2:     # critical: pump/valve emergency stop -- small data, tight deadline
            d, c, r, D, p = rng.uniform(0.05e6, 0.2e6), rng.uniform(0.05e9, 0.2e9), 0.01e6, 0.100, "critical"
            kind = "valve-emergency"
        elif u < 0.7:   # normal: zone irrigation decision
            kind = "irrigation-zone"
            d, c, r, D, p = rng.uniform(0.4e6, 1.2e6), rng.uniform(0.2e9, 0.5e9), 0.08e6, 0.250, "normal"
        else:           # best effort: leaf-disease image analysis, logging, reports
            kind = "crop-health"
            d, c, r, D, p = rng.uniform(0.2e6, 0.6e6), rng.uniform(0.1e9, 0.4e9), 0.04e6, 0.500, "best-effort"
        tasks.append(Task(tid, t, d, c, r, D, p, rng.uniform(16, 128), rng.randrange(3), kind))
        tid += 1
    return tasks


# ----------------------------------------------------------------------------
# 3. Execution engine (ground truth FIFO queues at each node)
# ----------------------------------------------------------------------------
def execute(task: Task, node: FogNode):
    """Run task on node, return (response time T_ij, breakdown dict)."""
    loc = 0.0
    acc = task.d / R_ACC + T_CONT
    up = node.up(task.d, task.gw)
    arrive = task.t + loc + acc + up
    start = max(arrive, node.busy_until)
    q = start - arrive
    exe = task.c / node.f
    node.busy_until = start + exe
    node.busy_time += exe
    node.arrivals.append(arrive)
    ret = node.ret(task.r, task.gw)
    T = loc + acc + up + q + exe + ret
    return T, dict(loc=loc, acc=acc, up=up, q=q, exe=exe, ret=ret)


# ----------------------------------------------------------------------------
# 4. Selection strategies
# ----------------------------------------------------------------------------
WEIGHTS = {"critical": (0.60, 0.10, 0.05, 0.25),
           "normal": (0.50, 0.25, 0.15, 0.10),
           "best-effort": (0.25, 0.35, 0.35, 0.05)}


class Selector:
    name = "base"

    def __init__(self, nodes):
        self.nodes = nodes
        self.fog = [n for n in nodes if n.name != "Cloud"]
        self.cloud = [n for n in nodes if n.name == "Cloud"][0]

    def select(self, task, now) -> List[FogNode]:
        raise NotImplementedError


class Nearest(Selector):
    name = "Nearest-node"

    def select(self, task, now):
        return [min(self.fog, key=lambda n: n.up(task.d, task.gw) + n.ret(task.r, task.gw))]


class RandomSel(Selector):
    name = "Random"

    def __init__(self, nodes, rng):
        super().__init__(nodes)
        self.rng = rng

    def select(self, task, now):
        return [self.rng.choice(self.fog)]


class RoundRobin(Selector):
    name = "Round-robin"

    def __init__(self, nodes):
        super().__init__(nodes)
        self.i = 0

    def select(self, task, now):
        n = self.fog[self.i % len(self.fog)]
        self.i += 1
        return [n]


class LeastLoaded(Selector):
    name = "Least-loaded"

    def select(self, task, now):
        # minimum current backlog (in seconds) = lowest utilisation
        return [min(self.fog, key=lambda n: n.true_backlog_time(now))]


class CloudOnly(Selector):
    name = "Cloud-only"

    def select(self, task, now):
        return [self.cloud]


class LAFNS(Selector):
    """Latency-Aware Fog Node Selection (Algorithm 1 of Assignment-1)."""
    name = "LA-FNS"

    def __init__(self, nodes, K=K_CAND, alpha=ALPHA, beacon=BEACON,
                 use_ewma=True, use_reserve=True, use_filter=True, replicate=True):
        super().__init__(nodes)
        self.K, self.alpha, self.beacon = K, alpha, beacon
        self.use_ewma, self.use_reserve = use_ewma, use_reserve
        self.use_filter, self.replicate = use_filter, replicate
        self.fallbacks = 0

    # ---- node state dissemination (beacons) -----------------------------
    def _beacons(self, now):
        for n in self.nodes:
            if now - n.last_beacon >= self.beacon:
                recent = [a for a in n.arrivals if now - self.beacon < a <= now]
                lam_obs = len(recent) / self.beacon
                n.lam_hat = (self.alpha * lam_obs + (1 - self.alpha) * n.lam_hat
                             if self.use_ewma else lam_obs)                 # Eq. (8)
                n.q_hat = n.true_backlog_time(now) * n.f    # backlog report
                n.t_hat = now
                n.last_beacon = now

    def _est_backlog_cycles(self, n, now):
        """Backlog estimate drained since last update (controller view)."""
        return max(0.0, n.q_hat - n.f * (now - n.t_hat))

    def _estimate(self, task, n, now):
        up, ret = n.up(task.d, task.gw), n.ret(task.r, task.gw)
        acc = task.d / R_ACC + T_CONT
        qb = self._est_backlog_cycles(n, now)
        tq = qb / n.f                                   # backlog based (fresh state)
        exe = task.c / n.f
        rho_hat = min(0.999, n.lam_hat * C_MEAN / n.f)  # predicted utilisation
        return acc + up + tq + exe + ret, rho_hat

    def select(self, task, now):
        self._beacons(now)
        w1, w2, w3, w4 = WEIGHTS[task.prio]
        # Stage 1: prune to K nodes with smallest network delay
        cand = sorted(self.fog, key=lambda n: n.up(task.d, task.gw) + n.ret(task.r, task.gw))[:self.K]
        feasible = []
        # Stage 2/3: estimate, filter, score
        for n in cand:
            T_hat, rho_hat = self._estimate(task, n, now)
            ok = (T_hat <= task.D and rho_hat < RHO_MAX and task.m <= n.mem) \
                if self.use_filter else True
            if ok:
                cost = (task.d + task.r) / 1e6 * n.cost * (1 + 0.1 * n.hops)
                cmax = 3.0
                S = (w1 * T_hat / task.D + w2 * rho_hat +
                     w3 * min(1.0, cost / cmax) + w4 * (1 - n.rel))       # Eq. (10)
                feasible.append((S, T_hat, n))
        if not feasible:                                # fallback: best fog vs cloud
            self.fallbacks += 1
            best = min(((self._estimate(task, n, now)[0], n) for n in cand),
                       key=lambda x: x[0])
            cl = self._estimate(task, self.cloud, now)[0]
            chosen = [self.cloud] if cl < best[0] else [best[1]]
        else:
            feasible.sort(key=lambda x: x[0])
            chosen = [feasible[0][2]]
            if self.replicate and task.prio == "critical" and len(feasible) > 1:
                chosen.append(feasible[1][2])           # group selection
        if self.use_reserve:                            # local reservation
            for n in chosen:
                n.q_hat = self._est_backlog_cycles(n, now) + task.c
                n.t_hat = now
        return chosen


# ----------------------------------------------------------------------------
# 5. Simulation driver
# ----------------------------------------------------------------------------
def simulate(selector_factory, tasks, nodes=None, verbose=False):
    nodes = nodes or build_nodes()
    for n in nodes:
        n.reset()
    sel = selector_factory(nodes)
    lat, met, cost, per_prio, log = [], [], 0.0, {}, []
    for tk in tasks:
        now = tk.t + tk.d / R_ACC + T_CONT                  # request reaches the controller
        chosen = sel.select(tk, now)
        results = [(execute(tk, n), n) for n in chosen]
        (T, parts), n_best = min(results, key=lambda x: x[0][0])    # first result wins
        lat.append(T)
        met.append(T <= tk.D)
        cost += (tk.d + tk.r) / 1e6 * n_best.cost * (1 + 0.1 * n_best.hops)
        per_prio.setdefault(tk.prio, []).append(T <= tk.D)
        if verbose:
            log.append((tk.tid, tk.prio, [n.name for n in chosen], T, parts))
    horizon = max(t.t for t in tasks) if tasks else 1.0
    util = [n.busy_time / horizon for n in nodes if n.name != "Cloud"]
    mu = sum(util) / len(util)
    sigma = (sum((u - mu) ** 2 for u in util) / len(util)) ** 0.5
    return dict(lat=lat, met=met, cost=cost / len(tasks), util=util,
                sigma=sigma, per_prio=per_prio, log=log, sel=sel,
                counts={n.name: len(n.arrivals) for n in nodes})


def percentile(xs, p):
    xs = sorted(xs)
    k = min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))
    return xs[k]


STRATEGIES = {
    "Nearest-node": lambda nodes: Nearest(nodes),
    "Random": None,                      # needs rng -> set in runner
    "Round-robin": lambda nodes: RoundRobin(nodes),
    "Least-loaded": lambda nodes: LeastLoaded(nodes),
    "Cloud-only": lambda nodes: CloudOnly(nodes),
    "LA-FNS": lambda nodes: LAFNS(nodes),
}


def factory_for(name, seed):
    if name == "Random":
        return lambda nodes: RandomSel(nodes, random.Random(seed + 999))
    return STRATEGIES[name]
