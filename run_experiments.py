"""
run_experiments.py -- demo, evaluation and plots for LA-FNS.
LA-FNS for an IoT sprinkler irrigation system (potato and mustard crops).
Usage: python run_experiments.py
"""
import random
import statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from la_fns import *

DURATION = 20.0
SEEDS = list(range(30))
LOADS = {"Low (20 req/s)": 20, "Medium (40 req/s)": 40, "High (60 req/s)": 60}
NAMES = ["Nearest-node", "Random", "Round-robin", "Least-loaded", "Cloud-only", "LA-FNS"]


# ---------------------------------------------------------------------------
# Part A: single-request walk-through (Section 9 of Assignment-1)
# ---------------------------------------------------------------------------
def demo_single_request():
    print("=" * 78)
    print("PART A: Illustrative example (single request, Assignment-1 Sec. 9)")
    print("=" * 78)
    nodes = [FogNode("FA", 2e9, 512, 100e6, 200e3, 1, 0.9, 0.97),
             FogNode("FB", 4e9, 512, 50e6, 600e3, 2, 0.7, 0.98),
             FogNode("FC", 8e9, 512, 1e9, 2000e3, 4, 0.4, 0.99)]
    backlog = {"FA": 0.2e9, "FB": 0.2e9, "FC": 1.6e9}
    d, c, r, D = 0.8e6, 2e8, 0.08e6, 0.200
    acc = d / 20e6
    print("Zone irrigation decision for potato block A (soil-moisture/ET/weather batch)")
    print(f"Task: d={d/1e6} Mbit, c={c:.0e} cycles, r={r/1e6} Mbit, D={D*1e3:.0f} ms, acc={acc*1e3:.0f} ms\n")
    print(f"{'Node':5}{'up':>9}{'q':>9}{'exe':>9}{'ret':>9}{'T_ij':>10} feasible")
    res = {}
    for n in nodes:
        up, ret = n.up(d), n.ret(r)
        q, exe = backlog[n.name] / n.f, c / n.f
        T = acc + up + q + exe + ret
        res[n.name] = T
        print(f"{n.name:5}{up*1e3:9.1f}{q*1e3:9.1f}{exe*1e3:9.1f}{ret*1e3:9.1f}{T*1e3:10.1f} {'yes' if T<=D else 'no'}")
    feas = {k: v for k, v in res.items() if v <= D}
    best = min(feas, key=feas.get)
    print(f"\nNearest-node picks FA -> {res['FA']*1e3:.1f} ms (deadline missed)")
    print(f"LA-FNS picks {best} -> {res[best]*1e3:.1f} ms")
    print(f"Latency reduction eta = {(res['FA']-res[best])/res['FA']*100:.1f} %\n")


# ---------------------------------------------------------------------------
# Part B: trace of individual requests inside the simulator
# ---------------------------------------------------------------------------
def demo_trace():
    print("=" * 78)
    print("PART B: Request-by-request trace of LA-FNS (first 12 tasks, medium load)")
    print("=" * 78)
    rng = random.Random(1)
    tasks = generate_tasks(80, 2.0, rng)
    out = simulate(lambda nodes: LAFNS(nodes), tasks, verbose=True)
    print(f"{'ID':>3} {'task type':16}{'prio':12}{'chosen':10}{'acc':>7}{'up':>7}{'q':>7}{'exe':>7}{'ret':>7}{'T(ms)':>8}{'D(ms)':>7} met")
    for (tid, prio, ch, T, p), tk in zip(out["log"][:12], tasks[:12]):
        print(f"{tid:>3} {tk.kind:16}{prio:12}{'+'.join(ch):10}{p['acc']*1e3:7.1f}{p['up']*1e3:7.1f}"
              f"{p['q']*1e3:7.1f}{p['exe']*1e3:7.1f}{p['ret']*1e3:7.1f}{T*1e3:8.1f}{tk.D*1e3:7.0f} "
              f"{'Y' if T<=tk.D else 'N'}")
    print()


# ---------------------------------------------------------------------------
# Part C: full comparison, 30 random seeds
# ---------------------------------------------------------------------------
def ci95(xs):
    return 1.96 * st.stdev(xs) / len(xs) ** 0.5


def run_comparison():
    print("=" * 78)
    print(f"PART C: Performance comparison ({len(SEEDS)} seeds, {DURATION:.0f}s per run)")
    print("=" * 78)
    results = {}
    cdf_data = {}
    for lname, rate in LOADS.items():
        print(f"\n--- Load: {lname} ---")
        print(f"{'Strategy':14}{'Mean(ms)':>10}{'+-CI':>7}{'P95':>8}{'P99':>8}{'DSR%':>8}{'sigma_rho':>10}{'Cost':>7}")
        for name in NAMES:
            means, p95s, p99s, dsrs, sigs, costs, alls = [], [], [], [], [], [], []
            for s in SEEDS:
                tasks = generate_tasks(rate, DURATION, random.Random(s))
                o = simulate(factory_for(name, s), tasks)
                means.append(st.mean(o["lat"]) * 1e3)
                p95s.append(percentile(o["lat"], 95) * 1e3)
                p99s.append(percentile(o["lat"], 99) * 1e3)
                dsrs.append(100 * sum(o["met"]) / len(o["met"]))
                sigs.append(o["sigma"])
                costs.append(o["cost"])
                if s == 0:
                    alls = [x * 1e3 for x in o["lat"]]
            results[(lname, name)] = dict(mean=st.mean(means), ci=ci95(means),
                                          p95=st.mean(p95s), p99=st.mean(p99s),
                                          dsr=st.mean(dsrs), sig=st.mean(sigs), cost=st.mean(costs))
            cdf_data[(lname, name)] = alls
            r = results[(lname, name)]
            print(f"{name:14}{r['mean']:10.1f}{r['ci']:7.1f}{r['p95']:8.1f}{r['p99']:8.1f}"
                  f"{r['dsr']:8.1f}{r['sig']:10.3f}{r['cost']:7.3f}")
        base = results[(lname, "Nearest-node")]["mean"]
        la = results[(lname, "LA-FNS")]["mean"]
        print(f"=> LA-FNS reduction vs Nearest-node: eta = {(base-la)/base*100:.1f} %")
    return results, cdf_data


# ---------------------------------------------------------------------------
# Part D: per-priority DSR and ablation
# ---------------------------------------------------------------------------
def run_priority_and_ablation():
    print("\n" + "=" * 78)
    print("PART D1: Deadline satisfaction per priority class (High load)")
    print("=" * 78)
    rate = 60
    print(f"{'Strategy':14}{'critical%':>11}{'normal%':>10}{'best-eff%':>11}")
    for name in ["Nearest-node", "Least-loaded", "LA-FNS"]:
        acc = {"critical": [], "normal": [], "best-effort": []}
        for s in SEEDS:
            tasks = generate_tasks(rate, DURATION, random.Random(s))
            o = simulate(factory_for(name, s), tasks)
            for k, v in o["per_prio"].items():
                acc[k].append(100 * sum(v) / len(v))
        print(f"{name:14}{st.mean(acc['critical']):11.1f}{st.mean(acc['normal']):10.1f}{st.mean(acc['best-effort']):11.1f}")

    print("\n" + "=" * 78)
    print("PART D2: Ablation study (High load)")
    print("=" * 78)
    variants = {
        "LA-FNS (full)": lambda n: LAFNS(n),
        "- no reservation": lambda n: LAFNS(n, use_reserve=False),
        "- no EWMA": lambda n: LAFNS(n, use_ewma=False),
        "- no feasibility filter": lambda n: LAFNS(n, use_filter=False),
        "- no replication": lambda n: LAFNS(n, replicate=False),
    }
    print(f"{'Variant':26}{'Mean(ms)':>10}{'P99':>8}{'DSR%':>8}")
    abl = {}
    for vn, f in variants.items():
        m, p, d = [], [], []
        for s in SEEDS:
            tasks = generate_tasks(rate, DURATION, random.Random(s))
            o = simulate(f, tasks)
            m.append(st.mean(o["lat"]) * 1e3)
            p.append(percentile(o["lat"], 99) * 1e3)
            d.append(100 * sum(o["met"]) / len(o["met"]))
        abl[vn] = (st.mean(m), st.mean(p), st.mean(d))
        print(f"{vn:26}{abl[vn][0]:10.1f}{abl[vn][1]:8.1f}{abl[vn][2]:8.1f}")
    return abl


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def make_plots(results, cdf):
    loads = list(LOADS)
    x = range(len(loads))
    w = 0.13
    for metric, ylabel, fname in [("mean", "Mean end-to-end latency (ms)", "fig_latency.png"),
                                  ("dsr", "Deadline satisfaction ratio (%)", "fig_dsr.png"),
                                  ("p99", "99th-percentile latency (ms)", "fig_p99.png")]:
        plt.figure(figsize=(7.5, 4))
        for i, name in enumerate(NAMES):
            vals = [results[(l, name)][metric] for l in loads]
            plt.bar([k + (i - 2.5) * w for k in x], vals, w, label=name)
        plt.xticks(list(x), loads)
        plt.ylabel(ylabel)
        if metric != "dsr":
            plt.yscale("log")
        plt.legend(fontsize=7, ncol=3)
        plt.grid(axis="y", alpha=.3)
        plt.tight_layout()
        plt.savefig(fname, dpi=160)
        plt.close()
    plt.figure(figsize=(7, 4))
    for name in ["Nearest-node", "Least-loaded", "Round-robin", "LA-FNS"]:
        xs = sorted(cdf[("High (60 req/s)", name)])
        plt.plot(xs, [i / len(xs) for i in range(len(xs))], label=name)
    plt.xscale("log")
    plt.xlabel("End-to-end latency (ms)")
    plt.ylabel("CDF")
    plt.axvline(250, ls="--", c="gray")
    plt.legend()
    plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig("fig_cdf.png", dpi=160)
    plt.close()


if __name__ == "__main__":
    demo_single_request()
    demo_trace()
    res, cdf = run_comparison()
    run_priority_and_ablation()
    make_plots(res, cdf)
    print("\nFigures saved: fig_latency.png fig_dsr.png fig_p99.png fig_cdf.png")
