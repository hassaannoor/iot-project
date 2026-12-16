"""
run_migration_experiments.py -- Assignment-3 evaluation: no migration vs basic vs proposed.
Usage: python run_migration_experiments.py      (fixed seeds 0..29 -> reproducible)
"""
import random
import statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from migration import *

SEEDS = list(range(30))
POL = [("none", "No migration (A2)"), ("basic", "Basic migration"), ("proposed", "Proposed migration")]


def ci95(xs):
    return 1.96 * st.stdev(xs) / len(xs) ** 0.5


def stats(policy, scenario, params=None, state_scale=1.0):
    means, p95, dsr, mig, migd, frac, alll = [], [], [], [], [], [], []
    for s in SEEDS:
        o = run_one(policy, scenario, s, state_scale=state_scale, params=params)
        means.append(st.mean(o["lat"]) * 1e3)
        p95.append(percentile(o["lat"], 95) * 1e3)
        dsr.append(100 * sum(o["met"]) / o["n"])
        mig.append(o["n_mig"])
        migd.append(1e3 * o["mig_delay"] / o["n_mig"] if o["n_mig"] else 0.0)
        frac.append(100 * o["mig_tasks"] / o["n"])
        if s == 0:
            alll = [x * 1e3 for x in o["lat"]]
    return dict(mean=st.mean(means), ci=ci95(means), p95=st.mean(p95), dsr=st.mean(dsr),
                mig=st.mean(mig), migd=st.mean(migd), frac=st.mean(frac), cdf=alll, raw=means)


def part_a():
    # pick the first seed whose first RUNNING-task migration was triggered by a rate drop (eps < 0.6)
    for seed in range(30):
        o = run_one("proposed", "Sudden overload", seed, log_events=True)
        cand = [e for e in o["events"] if e["started"] and e["eps"] < 0.6]
        if cand:
            break
    ev = cand[0]
    print("=" * 84)
    print(f"PART A: Walk-through of one migration decision (Sudden overload, seed {seed}, proposed)")
    print("=" * 84)
    print(f"t = {ev['t']:.2f} s : node {ev['src']} measured processing rate = {ev['eps']*100:.0f}% of rated capacity "
          f"(< 60 %) -> OVERLOADED")
    print(f"Task {ev['tid']} is RUNNING on {ev['src']}: execution state to transfer = {ev['bits']/1e6:.1f} Mbit, "
          f"remaining work = {ev['rem']/1e9:.2f} Gcycles")
    print(f"Estimated time to finish if it STAYS on {ev['src']}: {ev['t_stay']*1e3:.0f} ms\n")
    print(f"{'cand':5}{'transfer':>10}{'queue':>9}{'exec':>9}{'risk':>7}{'overl.':>8}{'T_mig':>9}   (ms)")
    for nm, tx, q, e, risk, ov, tot in ev["cands"]:
        print(f"{nm:5}{tx*1e3:10.0f}{q*1e3:9.0f}{e*1e3:9.0f}{risk:7.2f}{'yes' if ov else 'no':>8}{tot*1e3:9.0f}")
    b = ev["best"]
    nm = ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8"][b[1]]
    print(f"\n=> Migrate to {nm}: T_mig = {b[0]*1e3:.0f} ms vs T_stay = {ev['t_stay']*1e3:.0f} ms "
          f"(gain {100*(ev['t_stay']-b[0])/ev['t_stay']:.0f} %, threshold 20 %)\n")
    return o


def part_b():
    print("=" * 84)
    print(f"PART B: Performance comparison ({len(SEEDS)} seeds, 5 req/s analytics jobs, deadline 2 s)")
    print("=" * 84)
    R = {}
    for sc in SCENARIOS:
        print(f"\n--- Scenario: {sc} ---")
        print(f"{'Approach':22}{'Mean(ms)':>10}{'+-CI':>7}{'P95':>8}{'DSR%':>7}{'#mig':>7}{'mig.delay(ms)':>15}{'%tasks moved':>14}")
        for p, nm in POL:
            R[(sc, p)] = r = stats(p, sc)
            print(f"{nm:22}{r['mean']:10.1f}{r['ci']:7.1f}{r['p95']:8.1f}{r['dsr']:7.1f}{r['mig']:7.1f}{r['migd']:15.1f}{r['frac']:14.1f}")
        a, b, c = (R[(sc, k)]["mean"] for k in ("none", "basic", "proposed"))
        print(f"=> proposed vs no migration : {100*(a-c)/a:5.1f} % lower mean latency")
        print(f"=> proposed vs basic        : {100*(b-c)/b:5.1f} % lower mean latency")
        print(f"=> basic    vs no migration : {100*(a-b)/a:5.1f} % lower mean latency")
    return R


def part_c():
    print("\n" + "=" * 84)
    print("PART C: Sensitivity to the size of the state to be transferred (Sudden overload)")
    print("=" * 84)
    print(f"{'state x':>8}{'none(ms)':>10}{'basic(ms)':>11}{'prop.(ms)':>11}{'prop.#mig':>11}{'basic#mig':>11}{'prop vs none%':>15}{'prop vs basic%':>16}")
    out = []
    for k in [0.5, 1, 4, 16, 64, 128]:
        n = stats("none", "Sudden overload", state_scale=k)
        b = stats("basic", "Sudden overload", state_scale=k)
        p = stats("proposed", "Sudden overload", state_scale=k)
        out.append((k, n, b, p))
        print(f"{k:8}{n['mean']:10.1f}{b['mean']:11.1f}{p['mean']:11.1f}{p['mig']:11.1f}{b['mig']:11.1f}"
              f"{100*(n['mean']-p['mean'])/n['mean']:15.1f}{100*(b['mean']-p['mean'])/b['mean']:16.1f}")
    return out


def part_d():
    print("\n" + "=" * 84)
    print("PART D: Ablation of the proposed technique (mean latency, ms)")
    print("=" * 84)
    var = [("Proposed (full)", {}),
           ("- no stability penalty", dict(gamma=0.0)),
           ("- no trend prediction", dict(horizon=0)),
           ("- no gain threshold", dict(gain_frac=0.0, gain_min=0.0, min_remaining=0.0)),
           ("- single detector (eps<0.6)", dict(eps_trend=9.0, util_hi=9.0))]
    print(f"{'Variant':30}" + "".join(f"{s[:16]:>18}" for s in SCENARIOS))
    out = {}
    for nm, prm in var:
        row = []
        for sc in SCENARIOS:
            r = stats("proposed", sc, params=prm)
            row.append(r["mean"])
        out[nm] = row
        print(f"{nm:30}" + "".join(f"{v:18.1f}" for v in row))
    return out


def make_plots(R, sens, demo):
    cols = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    # 1 mean latency
    plt.figure(figsize=(7.2, 3.8)); w = 0.26
    for i, (p, nm) in enumerate(POL):
        plt.bar([k + (i - 1) * w for k in range(3)], [R[(s, p)]["mean"] for s in SCENARIOS], w,
                yerr=[R[(s, p)]["ci"] for s in SCENARIOS], capsize=3, label=nm, color=cols[i])
    plt.xticks(range(3), SCENARIOS); plt.ylabel("Mean end-to-end latency (ms)")
    plt.legend(fontsize=8); plt.grid(axis="y", alpha=.3); plt.tight_layout()
    plt.savefig("fig_mig_latency.png", dpi=160); plt.close()
    # 2 P95 + DSR
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for i, (p, nm) in enumerate(POL):
        ax[0].bar([k + (i - 1) * w for k in range(3)], [R[(s, p)]["p95"] for s in SCENARIOS], w, label=nm, color=cols[i])
        ax[1].bar([k + (i - 1) * w for k in range(3)], [R[(s, p)]["dsr"] for s in SCENARIOS], w, label=nm, color=cols[i])
    for a, yl in zip(ax, ["95th-percentile latency (ms)", "Deadline satisfaction ratio (%)"]):
        a.set_xticks(range(3)); a.set_xticklabels(["Gradual", "Sudden", "Bursts"]); a.set_ylabel(yl); a.grid(axis="y", alpha=.3)
    ax[1].set_ylim(90, 100.5); ax[0].legend(fontsize=7); plt.tight_layout()
    plt.savefig("fig_mig_p95_dsr.png", dpi=160); plt.close()
    # 3 CDF (sudden, seed 0)
    plt.figure(figsize=(6.5, 3.8))
    for i, (p, nm) in enumerate(POL):
        xs = sorted(R[("Sudden overload", p)]["cdf"])
        plt.plot(xs, [k / len(xs) for k in range(len(xs))], label=nm, color=cols[i])
    plt.axvline(2000, ls="--", c="gray"); plt.xscale("log"); plt.xlabel("End-to-end latency (ms)"); plt.ylabel("CDF")
    plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig("fig_mig_cdf.png", dpi=160); plt.close()
    # 4 state-size sensitivity
    plt.figure(figsize=(6.5, 3.8)); ks = [s[0] for s in sens]
    for i, key in enumerate([1, 2, 3]):
        plt.plot(ks, [s[key]["mean"] for s in sens], "o-", label=POL[i][1], color=cols[i])
    plt.xscale("log", base=2); plt.xlabel("State-size multiplier (1 = 2-10 Mbit)"); plt.ylabel("Mean latency (ms)")
    plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig("fig_mig_state.png", dpi=160); plt.close()
    # 5 timeline (load + migrations), sudden seed 0
    tl = demo["timeline"]; ev = demo["events"]
    plt.figure(figsize=(7.2, 3.8))
    for j in range(8):
        ys = [x[1][j] for x in tl]
        if max(ys) > 0:
            plt.plot([x[0] for x in tl], ys, label=f"F{j+1} background load")
    for e in ev:
        plt.axvline(e["t"], color="k", alpha=.25, lw=1)
    plt.xlabel("Time (s)  (vertical lines = migrations)"); plt.ylabel("Background CPU load b(t)")
    plt.ylim(0, 1.25); plt.legend(fontsize=7, ncol=4, loc="upper center"); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig("fig_mig_timeline.png", dpi=160); plt.close()


if __name__ == "__main__":
    demo = part_a()
    R = part_b()
    sens = part_c()
    part_d()
    make_plots(R, sens, demo)
    print("\nFigures saved: fig_mig_latency.png fig_mig_p95_dsr.png fig_mig_cdf.png fig_mig_state.png fig_mig_timeline.png")
