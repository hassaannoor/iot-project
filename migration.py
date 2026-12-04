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


