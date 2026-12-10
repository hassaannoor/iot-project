"""
migration.py -- Assignment-3: Latency-aware task migration among fog nodes
==========================================================================
Extends the Assignment-2 code (la_fns.py).  The INITIAL node choice is still made
by LA-FNS; this module adds
  1. dynamic (time-varying) background load on the fog nodes,
  2. periodic node monitoring and overload detection,
  3. a migration decision + next-best-node selection (cost function that includes
     state-transfer time, remaining work, queue, capacity, network and a stability
     penalty),
  4. a time-stepped execution engine in which tasks can really be moved.

Three policies are compared:
  "none"      Assignment-2 technique, task stays on the selected node
  "basic"     simple threshold migration: utilisation > 0.8 -> least-loaded node
  "proposed"  latency-aware migration (this assignment)

All times are in seconds, data in bits, computation in CPU cycles.
"""
import random
import statistics as st
from collections import deque
from dataclasses import dataclass

from la_fns import (Task, LAFNS, build_nodes, R_ACC, T_CONT, V_SIGNAL, T_HOP)

# ----------------------------------------------------------------------------
# 0. Parameters
# ----------------------------------------------------------------------------
DT = 0.01            # simulation step (s)
MON = 0.10           # monitoring period  Delta-t (s)  (every 10 steps)
N_SLOTS = 4          # nominal number of concurrent tasks a node can host (CPU-util model)
T_OVH = 0.020        # fixed migration overhead: checkpoint + handshake + restore (s)
NOISE = 0.02         # std-dev of the measurement noise on the processing rate

P = dict(
    eps_low=0.60,        # overload if actual rate < 60 % of the rated capacity
    eps_trend=0.12,      # ... or rate dropped by >= 0.12 over the last 3 observations ...
    eps_trend_max=0.85,  # ... while it is below 85 % of rated capacity
    util_hi=0.90,        # ... or CPU utilisation >= 0.90 together with backlog > bl_hi
    bl_hi=1.0,           # backlog (s)
    horizon=5,           # trend extrapolation horizon (monitoring periods)
    gamma=1.0,           # weight of the stability penalty
    gain_frac=0.20,      # migrate only if the estimated gain >= 20 % of T_stay ...
    gain_min=0.05,       # ... and at least 50 ms
    min_remaining=0.15,  # do not move tasks that have < 150 ms of work left (at current rate)
    max_mig=2,           # at most 2 migrations per task
    cooldown=1.0,        # s before the same task may move again (avoids ping-pong)
    basic_util=0.80,     # basic approach: utilisation threshold
)


# ----------------------------------------------------------------------------
# 1. Workload: long-running analytics requests that can be overloaded mid-execution
# ----------------------------------------------------------------------------
@dataclass
class HeavyTask(Task):
    s: float = 0.0      # size of the execution state / checkpoint to transfer (bits)


def generate_heavy_tasks(rate, duration, rng, state_scale=1.0):
    """Long-running analytics jobs of the sprinkler system (seconds of work):
       - schedule-optimisation : multi-zone irrigation schedule optimisation (ET + forecast)
       - canopy-batch-analytics: blight detection over a batch of canopy images"""
    tasks, t, tid = [], 0.0, 0
    while True:
        t += rng.expovariate(rate)
        if t > duration:
            break
        if rng.random() < 0.6:
            kind = "schedule-optimisation"
            d, c, s = rng.uniform(1e6, 2e6), rng.uniform(1e9, 3e9), rng.uniform(2e6, 6e6)
        else:
            kind = "canopy-batch-analytics"
            d, c, s = rng.uniform(2e6, 3e6), rng.uniform(2e9, 4e9), rng.uniform(4e6, 10e6)
        tasks.append(HeavyTask(tid, t, d, c, 0.2e6, 2.0, "normal", rng.uniform(16, 128),
                               rng.randrange(3), kind, s * state_scale))
        tid += 1
    return tasks


# ----------------------------------------------------------------------------
# 2. Dynamic load simulation (background load b_j(t), processing speed f_j*(1-b_j(t)))
# ----------------------------------------------------------------------------
class LoadProfile:
    """events[j] = list of (t0, ramp, hold, decay, peak); b_j(t) in [0,0.95]."""

    def __init__(self, n_nodes):
        self.ev = [[] for _ in range(n_nodes)]

    def add(self, j, t0, ramp, hold, decay, peak):
        self.ev[j].append((t0, ramp, hold, decay, peak))

    def b(self, j, t):
        best = 0.0
        for t0, ramp, hold, decay, peak in self.ev[j]:
            if t < t0:
                continue
            x = t - t0
            if x < ramp:
                v = peak * x / ramp
            elif x < ramp + hold:
                v = peak
            elif x < ramp + hold + decay:
                v = peak * (1 - (x - ramp - hold) / decay)
            else:
                v = 0.0
            best = max(best, v)
        return best


SCENARIOS = ["Gradual overload", "Sudden overload", "Random bursts"]


def make_load(scenario, rng, n_fog=8, duration=20.0):
    L = LoadProfile(n_fog + 1)           # last entry = cloud (never loaded)
    # popular (powerful) nodes F6-F8 attract background jobs, so two overload events hit
    # them and two hit random other nodes -> a selected node really can overload mid-task
    targets = rng.sample(range(5, 8), 2) + rng.sample([j for j in range(8)], 2)
    if scenario == "Gradual overload":   # load ramps up slowly, stays, then fades
        for j in targets:
            L.add(j, rng.uniform(1, 10), rng.uniform(2, 4), rng.uniform(4, 8), 1.0, rng.uniform(0.80, 0.95))
    elif scenario == "Sudden overload":  # step increase (e.g. a heavy background job starts)
        for j in targets:
            L.add(j, rng.uniform(1, 12), 0.05, rng.uniform(3, 7), 0.2, rng.uniform(0.80, 0.95))
    else:                                # random bursts on every node (Poisson, 0.12 /s)
        for j in range(n_fog):
            t = 0.0
            while True:
                t += rng.expovariate(0.12)
                if t > duration:
                    break
                L.add(j, t, rng.uniform(0.1, 1.0), rng.uniform(1, 4), 0.5, rng.uniform(0.5, 0.9))
    return L


# ----------------------------------------------------------------------------
# 3. LA-FNS (Assignment-2) with the dynamic-load view of the node state
# ----------------------------------------------------------------------------
class LAFNSDyn(LAFNS):
    """Assignment-2 LA-FNS, unchanged logic.  Only two adaptations for long jobs:
       the beacon also reports the current processing-rate fraction (eps) and the
       mean job size used for rho_hat is that of the heavy workload."""
    c_mean = 2.5e9

    def __init__(self, nodes, sim, **kw):
        super().__init__(nodes, **kw)
        self.sim = sim

    def _beacons(self, now):
        before = [n.last_beacon for n in self.nodes]
        super()._beacons(now)
        for n, b in zip(self.nodes, before):
            if n.last_beacon != b:
                n.eps_rep = self.sim.eps(n, now)

    def _estimate(self, task, n, now):
        f = n.f * getattr(n, "eps_rep", 1.0)
        up, ret = n.up(task.d, task.gw), n.ret(task.r, task.gw)
        acc = task.d / R_ACC + T_CONT
        tq = self._est_backlog_cycles(n, now) / n.f
        exe = task.c / f
        rho_hat = min(0.999, n.lam_hat * self.c_mean / f)
        return acc + up + tq + exe + ret, rho_hat


# ----------------------------------------------------------------------------
# 4. Runtime structures
# ----------------------------------------------------------------------------
class RT:
    """Runtime state of one request."""
    __slots__ = ("tk", "rem", "started", "node", "mig", "mig_delay", "next_ok", "lat", "first")

    def __init__(self, tk):
        self.tk, self.rem, self.started = tk, tk.c, False
        self.node, self.mig, self.mig_delay, self.next_ok = None, 0, 0.0, 0.0
        self.lat, self.first = None, None


def xfer_time(a, b, bits):
    """State/data transfer time between two fog nodes a -> b (inter-node path model)."""
    dist = abs(a.dist - b.dist) + 500.0
    hops = abs(a.hops - b.hops) + 1
    return bits / min(a.bw, b.bw) + dist / V_SIGNAL + hops * T_HOP + T_OVH


# ----------------------------------------------------------------------------
# 5. The simulator (time-stepped; tasks can be moved between node queues)
# ----------------------------------------------------------------------------
class FogSim:
    def __init__(self, tasks, load, policy="none", seed=0, params=None, log_events=False):
        self.nodes = build_nodes()
        self.fog = self.nodes[:8]
        for n in self.nodes:
            n.reset()
        self.idx = {n.name: i for i, n in enumerate(self.nodes)}
        self.tasks, self.load, self.policy = tasks, load, policy
        self.p = dict(P, **(params or {}))
        self.rng = random.Random(seed + 777)
        self.queue = [[] for _ in self.nodes]      # resident (waiting/running) tasks, FIFO
        self.inbox = [[] for _ in self.nodes]      # (arrival time, RT) in flight to the node
        self.hist = [deque(maxlen=3) for _ in self.nodes]
        self.m = [None] * len(self.nodes)          # latest monitoring record
        self.sel = LAFNSDyn(self.nodes, self, beacon=0.25)
        self.done, self.results = 0, []
        self.n_mig, self.mig_delay_sum, self.events = 0, 0.0, []
        self.log_events = log_events
        self.timeline = []                         # (t, [eps_j]) for plots

    # ---- ground truth ------------------------------------------------------
    def eps(self, n, t):
        j = self.idx[n.name]
        return 1.0 if j >= 8 else max(0.05, 1.0 - self.load.b(j, t))

    def backlog_cycles(self, j):
        return sum(r.rem for r in self.queue[j]) + sum(r.rem for _, r in self.inbox[j])

    # ---- main loop -----------------------------------------------------------
    def run(self):
        order = sorted(self.tasks, key=lambda k: k.t + k.d / R_ACC + T_CONT)
        ctrl = [k.t + k.d / R_ACC + T_CONT for k in order]
        ti, N, step, t = 0, len(order), 0, 0.0
        while self.done < N and t < 300:
            while ti < N and ctrl[ti] <= t:
                self._dispatch(order[ti], t)
                ti += 1
            for j, n in enumerate(self.nodes):
                if self.inbox[j]:
                    keep = []
                    for at, r in self.inbox[j]:
                        (self.queue[j].append(r) if at <= t else keep.append((at, r)))
                    self.inbox[j] = keep
                if self.queue[j]:
                    self._process(j, t)
            step += 1
            t += DT
            if step % int(round(MON / DT)) == 0:
                self._monitor(t)
        return self._summary()

    def _dispatch(self, tk, t):
        for j, n in enumerate(self.nodes):
            n.busy_until = t + self.backlog_cycles(j) / (n.f * self.eps(n, t))
        node = self.sel.select(tk, t)[0]
        j = self.idx[node.name]
        rt = RT(tk)
        rt.node = j
        arrive = t + node.up(tk.d, tk.gw)
        node.arrivals.append(arrive)
        rt.first = node.name
        self.inbox[j].append((arrive, rt))

    def _process(self, j, t):
        n = self.nodes[j]
        budget = n.f * self.eps(n, t) * DT
        total, q = budget, self.queue[j]
        while q and budget > 0:
            r = q[0]
            r.started = True
            use = min(budget, r.rem)
            r.rem -= use
            budget -= use
            if r.rem <= 1e-3:
                fin = t + DT * (total - budget) / total
                r.lat = fin + n.ret(r.tk.r, r.tk.gw) - r.tk.t
                q.pop(0)
                self.done += 1
                self.results.append(r)
        n.busy_time += DT * (1 - budget / total)

    # ---- monitoring ----------------------------------------------------------
    def _monitor(self, t):
        for j in range(8):
            n = self.nodes[j]
            e = min(1.0, max(0.05, self.eps(n, t) + self.rng.gauss(0, NOISE)))   # measured rate fraction
            self.hist[j].append(e)
        for j in range(8):
            self.m[j] = self._measure(j)
        if self.log_events and int(round(t / MON)) % 5 == 0:
            self.timeline.append((t, [self.load.b(j, t) for j in range(8)]))
        if self.policy == "none":
            return
        for j in range(8):
            if self.policy == "basic":
                if self._util(j) >= self.p["basic_util"]:
                    self._basic_migrate(j, t)
            else:
                if self._overloaded(j):
                    self._proposed_migrate(j, t)

    def _util(self, j):
        e = self.hist[j][-1]
        n_j = len(self.queue[j]) + len(self.inbox[j])
        return (1 - e) + e * min(1.0, n_j / N_SLOTS)                 # CPU-utilisation model

    def _measure(self, j):
        n, h = self.nodes[j], self.hist[j]
        e = h[-1]
        slope = (h[-1] - h[0]) / (len(h) - 1) if len(h) == 3 else 0.0
        return dict(eps=e, u=self._util(j), nq=len(self.queue[j]) + len(self.inbox[j]),
                    bl=self.backlog_cycles(j) / (n.f * e),
                    decline=max(0.0, h[0] - h[-1]) if len(h) == 3 else 0.0,
                    pred=max(0.05, min(1.0, e + min(0.0, slope) * self.p["horizon"])))

    # ---- overload detection (proposed) ----------------------------------------
    def _overloaded(self, j):
        m, p = self.m[j], self.p
        return (m["eps"] < p["eps_low"]
                or (m["decline"] >= p["eps_trend"] and m["eps"] < p["eps_trend_max"])
                or (m["u"] >= p["util_hi"] and m["bl"] > p["bl_hi"]))

    # ---- migration mechanics -----------------------------------------------------
    def _move(self, r, j, i, t, tx):
        self.queue[j].remove(r)
        r.mig += 1
        r.mig_delay += tx
        r.next_ok = t + self.p["cooldown"]
        r.node = i
        self.inbox[i].append((t + tx, r))
        self.n_mig += 1
        self.mig_delay_sum += tx

    # ---- basic migration: threshold -> least-loaded node, no cost model ----------------
    def _basic_migrate(self, j, t):
        for r in list(self.queue[j]):
            if r.mig >= 1:
                continue
            cand = [i for i in range(8) if i != j and self._util(i) < self.p["basic_util"]]
            if not cand:
                return
            i = min(cand, key=lambda k: (self._util(k), self.m[k]["bl"]))
            bits = r.tk.s if r.started else r.tk.d
            self._move(r, j, i, t, xfer_time(self.nodes[j], self.nodes[i], bits))

    # ---- proposed migration -------------------------------------------------------------
    def _risk(self, i):
        m = self.m[i]
        return (0.4 * min(1.0, max(0.0, (m["u"] - 0.5) / 0.4)) +
                0.3 * min(1.0, m["decline"] / 0.2) +
                0.3 * min(1.0, m["nq"] / 6.0))

    def _proposed_migrate(self, j, t):
        p, nj = self.p, self.nodes[j]
        ahead = 0.0                                   # cycles queued ahead of the task being examined
        for r in list(self.queue[j]):
            tk = r.tk
            rate_j = nj.f * self.m[j]["pred"]
            t_stay = (ahead + r.rem) / rate_j + nj.ret(tk.r, tk.gw)
            if (r.mig >= p["max_mig"] or t >= 1e9 or t < r.next_ok
                    or r.rem / rate_j < p["min_remaining"]):
                ahead += r.rem
                continue
            bits = tk.s if r.started else tk.d          # state of a running task / input of a waiting one
            best = None
            for i in range(8):
                if i == j or self._overloaded(i) or self.nodes[i].mem < tk.m:
                    continue
                ni, mi = self.nodes[i], self.m[i]
                tx = xfer_time(nj, ni, bits)
                rate_i = ni.f * mi["pred"]
                q_i = max(0.0, self.backlog_cycles(i) / rate_i - tx)     # queue left when the task arrives
                e_i = r.rem / rate_i
                risk = self._risk(i)
                total = tx + (q_i + e_i) * (1 + p["gamma"] * risk) + ni.ret(tk.r, tk.gw)
                if best is None or total < best[0]:
                    best = (total, i, tx, q_i, e_i, risk)
            if best and t_stay - best[0] > max(p["gain_frac"] * t_stay, p["gain_min"]):
                if self.log_events:
                    self.events.append(dict(t=t, tid=tk.tid, src=nj.name, dst=self.nodes[best[1]].name,
                                            started=r.started, bits=bits, rem=r.rem, t_stay=t_stay,
                                            eps=self.m[j]["eps"], best=best,
                                            cands=self._cands(r, j, bits)))
                self._move(r, j, best[1], t, best[2])
            else:
                ahead += r.rem

    def _cands(self, r, j, bits):
        out, p, tk, nj = [], self.p, r.tk, self.nodes[j]
        for i in range(8):
            if i == j:
                continue
            ni, mi = self.nodes[i], self.m[i]
            tx = xfer_time(nj, ni, bits)
            rate_i = ni.f * mi["pred"]
            q_i = max(0.0, self.backlog_cycles(i) / rate_i - tx)
            e_i = r.rem / rate_i
            risk = self._risk(i)
            out.append((ni.name, tx, q_i, e_i, risk, self._overloaded(i),
                        tx + (q_i + e_i) * (1 + p["gamma"] * risk) + ni.ret(tk.r, tk.gw)))
        return out

    def _summary(self):
        lat = [r.lat for r in self.tasks_rt()]
        return dict(lat=lat, met=[r.lat <= r.tk.D for r in self.tasks_rt()],
                    n_mig=self.n_mig, mig_tasks=sum(1 for r in self.tasks_rt() if r.mig),
                    mig_delay=self.mig_delay_sum, n=len(lat), events=self.events,
                    timeline=self.timeline)

    def tasks_rt(self):
        return self.results


def percentile(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def run_one(policy, scenario, seed, rate=5.0, duration=20.0, state_scale=1.0,
            params=None, log_events=False):
    """One reproducible run: same seed -> same tasks and same load for every policy."""
    tasks = generate_heavy_tasks(rate, duration, random.Random(seed), state_scale)
    load = make_load(scenario, random.Random(seed + 5000), duration=duration)
    sim = FogSim(tasks, load, policy, seed, params, log_events)
    return sim.run()
