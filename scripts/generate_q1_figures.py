import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelsize": 9.5, "legend.fontsize": 8.0, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 300, "savefig.dpi": 300})

res = json.load(open("results/stage3_q1_results.json", "r", encoding="utf-8"))
os.makedirs("results/figures", exist_ok=True)

PAL = {"Oracle Bayes + VOI": "#0072B2", "Logistic + VOI": "#009E73", "Fuzzy + VOI (Isotonic)": "#D55E00", "Fuzzy + VOI (Platt)": "#CC79A7", "Crisp rules": "#56B4E9", "Fuzzy rules": "#E69F00", "Logistic regression": "#7F7F7F", "Neural network": "#4D4D4D", "Random": "#999999", "No MCG": "#BBBBBB"}

# --- FIGURE 2: Primary Monte Carlo Benchmark (B = 15%) ---
std_p = res["module1_main"]["standard"]["policies"]
rio_p = res["module1_main"]["rule_in_only"]["policies"]
order = ["Oracle Bayes + VOI", "Logistic + VOI", "Fuzzy + VOI (Isotonic)", "Fuzzy + VOI (Platt)", "Random", "Crisp rules", "Fuzzy rules", "Logistic regression", "Neural network", "No MCG"]
labels = ["Oracle Bayes + VOI", "Logistic + VOI", "Fuzzy + VOI (Iso)", "Fuzzy + VOI (Platt)", "Random (15%)", "Crisp rules", "Fuzzy rules", "Logistic reg.", "Neural network", "No MCG"]
fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))

y = np.arange(len(order))[::-1]
nb_m = [std_p[k]["netben"][0] for k in order]
nb_lo = [std_p[k]["netben"][0] - std_p[k]["netben"][2] for k in order]
nb_hi = [std_p[k]["netben"][3] - std_p[k]["netben"][0] for k in order]
axes[0,0].barh(y, nb_m, xerr=[nb_lo, nb_hi], color=[PAL[k] for k in order], height=0.65, capsize=2.5, error_kw={"lw": 1.0, "ecolor": "#222222"})
axes[0,0].axvline(std_p["No MCG"]["netben"][0], color="#444444", ls="--", lw=1.0, label="No MCG baseline (88.23)")
axes[0,0].set_yticks(y); axes[0,0].set_yticklabels(labels); axes[0,0].set_xlim(80, 100.5)
axes[0,0].set_xlabel("Clinical Net Benefit (per 1,000 patients)"); axes[0,0].set_title("(A) Clinical Net Benefit at 15% Scanner Budget")
for yi, v in zip(y, nb_m): axes[0,0].text(v + 0.3, yi, f"{v:.2f}", va="center", fontsize=8)
axes[0,0].legend(loc="lower right", frameon=False)

ms_std = [std_p[k]["missed"][0]*100 for k in order]
ms_rio = [rio_p[k]["missed"][0]*100 for k in order]
axes[0,1].barh(y + 0.17, ms_std, height=0.32, color="#B2182B", alpha=0.85, label="Standard Bayesian update")
axes[0,1].barh(y - 0.17, ms_rio, height=0.32, color="#2166AC", alpha=0.85, label="Rule-in-only safeguard")
axes[0,1].set_yticks(y); axes[0,1].set_yticklabels(labels); axes[0,1].set_xlim(12, 21)
axes[0,1].set_xlabel("Missed High-Risk Ischemia Cases (%)"); axes[0,1].set_title("(B) Missed High-Risk Cases: Standard vs. Rule-In-Only")
axes[0,1].legend(loc="lower right", frameon=False)

for k, lbl in zip(order[:-1], labels[:-1]):
    axes[1,0].scatter(std_p[k]["recall"][0]*100, std_p[k]["netben"][0], s=85, color=PAL[k], edgecolors="black", linewidths=0.7, zorder=4)
    dx, dy = (1.0, 0.15) if "Fuzzy + VOI" not in k else (1.0, -0.35)
    axes[1,0].annotate(lbl, (std_p[k]["recall"][0]*100 + dx, std_p[k]["netben"][0] + dy), fontsize=8)
axes[1,0].axhline(std_p["No MCG"]["netben"][0], color="#444444", ls="--", lw=1.0)
axes[1,0].set_xlim(8, 58); axes[1,0].set_ylim(87.5, 93.3)
axes[1,0].set_xlabel("High-Risk Scanner Recall (%)"); axes[1,0].set_ylabel("Clinical Net Benefit (per 1,000)")
axes[1,0].set_title("(C) The Recall–Net Benefit Paradox (B = 15%)")

ttd_order = [k for k in order if k != "No MCG"]
ttd_lbls = [l for l in labels if l != "No MCG"]
y2 = np.arange(len(ttd_order))[::-1]
ttd_med = [std_p[k]["ttd_med"][0] for k in ttd_order]
ttd_mean = [std_p[k]["ttd_mean"][0] for k in ttd_order]
axes[1,1].barh(y2 + 0.17, ttd_med, height=0.32, color="#0072B2", label="Median TTD (min)")
axes[1,1].barh(y2 - 0.17, ttd_mean, height=0.32, color="#E69F00", label="Mean TTD (min)")
axes[1,1].set_yticks(y2); axes[1,1].set_yticklabels(ttd_lbls); axes[1,1].set_xlim(0, 122)
axes[1,1].set_xlabel("Time-to-Decision Latency (minutes)"); axes[1,1].set_title("(D) Diagnostic Latency Across Budget-Matched Policies")
axes[1,1].legend(loc="lower right", frameon=False)

plt.tight_layout(); plt.savefig("results/figures/Fig2.png"); plt.close()
print("Saved Fig2.png")

# --- FIGURE 3: Sensitivity & Stress-Testing ---
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
pols_s = ["Oracle Bayes + VOI", "Logistic + VOI", "Fuzzy + VOI (Isotonic)", "Crisp rules", "Fuzzy rules", "Random", "No MCG"]
budgets = ["0.05", "0.15", "0.30"]
for p in pols_s:
    vals = [res["module6_budget_sweep"][b][p]["netben"][0] for b in budgets]
    axes[0].plot([5, 15, 30], vals, marker="o", lw=1.8, color=PAL[p], label=p)
axes[0].set_xticks([5, 15, 30]); axes[0].set_xlabel("Scanner Capacity Budget (%)"); axes[0].set_ylabel("Clinical Net Benefit (per 1,000)")
axes[0].set_title("(A) Capacity Budget Sensitivity"); axes[0].legend(frameon=False, fontsize=7.5)

prevs = ["0.05", "0.15", "0.30"]
for p in ["Oracle Bayes + VOI", "Logistic + VOI", "Fuzzy + VOI (Isotonic)", "Crisp rules", "Random"]:
    gains = [res["module6_prevalence_sweep"][pr][p]["netben"][0] - res["module6_prevalence_sweep"][pr]["No MCG"]["netben"][0] for pr in prevs]
    axes[1].plot([5, 15, 30], gains, marker="s", lw=1.8, color=PAL[p], label=p)
axes[1].axhline(0, color="#444444", ls="--", lw=0.9)
axes[1].set_xticks([5, 15, 30]); axes[1].set_xlabel("Ischemia Prevalence (%)"); axes[1].set_ylabel("Net Benefit Gain vs. No MCG")
axes[1].set_title("(B) Prevalence Stress-Test"); axes[1].legend(frameon=False, fontsize=7.5)

scens = ["0.70_0.70", "0.75_0.75", "0.83_0.77"]
scen_lbls = ["Weak MCG\n(0.70/0.70)", "Moderate MCG\n(0.75/0.75)", "Baseline MCG\n(0.83/0.77)"]
x = np.arange(len(scens))
w = 0.22
for idx, p in enumerate(["Oracle Bayes + VOI", "Logistic + VOI", "Fuzzy + VOI (Isotonic)", "Random"]):
    vals = [res["module4_se_sp_grid"][sc]["policies"][p]["netben"][0] for sc in scens]
    axes[2].bar(x + (idx - 1.5)*w, vals, width=w, color=PAL[p], label=p)
axes[2].axhline(std_p["No MCG"]["netben"][0], color="#444444", ls="--", lw=1.0, label="No MCG")
axes[2].set_xticks(x); axes[2].set_xticklabels(scen_lbls); axes[2].set_ylim(86, 94)
axes[2].set_ylabel("Clinical Net Benefit (per 1,000)"); axes[2].set_title("(C) Degraded OPM-MCG Sensitivity")
axes[2].legend(frameon=False, fontsize=7.2)

plt.tight_layout(); plt.savefig("results/figures/Fig3.png"); plt.close()
print("Saved Fig3.png")

# --- FIGURE 4: Stage 2 Biochemical Arbitration (ISF-Troponin Grid) ---
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
d_grid = ["0.0", "0.4", "0.8", "1.2", "1.6"]
d_num = [0.0, 0.4, 0.8, 1.2, 1.6]
w_keys = ["0.0", "0.2", "0.5", "0.8", "1.0", "DEV-calibrated"]
w_cols = ["#888888", "#009E73", "#56B4E9", "#E69F00", "#CC79A7", "#D55E00"]
for wk, wc in zip(w_keys, w_cols):
    ls = "--" if wk == "DEV-calibrated" else "-"
    lw = 2.2 if wk == "DEV-calibrated" else 1.5
    lbl = "w_ISF = " + wk if wk != "DEV-calibrated" else "DEV-calibrated w_ISF"
    axes[0].plot(d_num, [res["module5_isf_grid"][dk][wk]["recall"][0]*100 for dk in d_grid], marker="o", ls=ls, lw=lw, color=wc, label=lbl)
    axes[1].plot(d_num, [res["module5_isf_grid"][dk][wk]["netben"][0] for dk in d_grid], marker="o", ls=ls, lw=lw, color=wc, label=lbl)
    axes[2].plot(d_num, [res["module5_isf_grid"][dk][wk]["missed"][0]*100 for dk in d_grid], marker="o", ls=ls, lw=lw, color=wc, label=lbl)
axes[0].set_xlabel("True ISF-Troponin Effect Size (d_trop)"); axes[0].set_ylabel("High-Risk Recall (%)"); axes[0].set_title("(A) High-Risk Recall Across Sensor TRL")
axes[1].set_xlabel("True ISF-Troponin Effect Size (d_trop)"); axes[1].set_ylabel("Clinical Net Benefit (per 1,000)"); axes[1].set_title("(B) Net Benefit Across Sensor TRL")
axes[2].set_xlabel("True ISF-Troponin Effect Size (d_trop)"); axes[2].set_ylabel("Missed High-Risk Cases (%)"); axes[2].set_title("(C) Missed Ischemia Across Sensor TRL")
axes[1].legend(frameon=False, fontsize=7.5, loc="upper left")

plt.tight_layout(); plt.savefig("results/figures/Fig4.png"); plt.close()
print("Saved Fig4.png")

# --- FIGURE 5: Single-Scanner Queueing Analysis ---
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
q_pols = ["Fuzzy + VOI (Isotonic)", "Logistic + VOI", "Fuzzy rules"]
q_lbls = ["Fuzzy + VOI", "Logistic + VOI", "Fuzzy rules"]
for ax, ld, title in zip(axes, ["96", "400"], ["(A) District Hospital Load (96 patients/day)", "(B) High-Volume Tertiary Hub (400 patients/day)"]):
    x = np.arange(len(q_pols))
    w = 0.34
    fifo_m = [res["module7_queue"][p][ld]["stochastic"]["FIFO"]["median_hr"][0] for p in q_pols]
    prio_m = [res["module7_queue"][p][ld]["stochastic"]["VOI-Priority"]["median_hr"][0] for p in q_pols]
    ax.bar(x - w/2, fifo_m, width=w, color="#B2182B", alpha=0.85, label="FIFO Queueing")
    ax.bar(x + w/2, prio_m, width=w, color="#0072B2", alpha=0.90, label="VOI-Priority Queueing")
    for xi, (fv, pv) in enumerate(zip(fifo_m, prio_m)):
        ax.text(xi - w/2, fv + max(fifo_m)*0.02 + 0.3, f"{fv:.1f}", ha="center", fontsize=8)
        ax.text(xi + w/2, pv + max(fifo_m)*0.02 + 0.3, f"{pv:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(q_lbls)
    ax.set_ylabel("High-Risk Median Wait Time (minutes)"); ax.set_title(title)
    ax.set_ylim(0, max(fifo_m)*1.18 + 2.0)
    ax.legend(frameon=False)

plt.tight_layout(); plt.savefig("results/figures/Fig5.png"); plt.close()
print("Saved Fig5.png")

# --- FIGURE 6: Utility-Derived Test-Cost Sensitivity & Shadow Price ---
fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
c_keys = ["0.0005", "0.0010", "0.0020", "0.0050", "0.0100", "0.0200", "0.0500"]
c_vals = [float(k) for k in c_keys]
for pol, lbl in [("Oracle Bayes + VOI", "Oracle Bayes + VOI"), ("Logistic + VOI", "Logistic + VOI"), ("Fuzzy + VOI (Isotonic)", "Fuzzy + VOI (Isotonic)")]:
    nb_b = [res["module8_cost_sweep"][ck][f"{pol} [B=15%]"]["netben_cost"][0] for ck in c_keys]
    nb_u = [res["module8_cost_sweep"][ck][f"{pol} [Unconstrained]"]["netben_cost"][0] for ck in c_keys]
    axes[0].plot(c_vals, nb_b, marker="o", lw=1.9, color=PAL[pol], label=f"{lbl} [B=15%]")
    axes[0].plot(c_vals, nb_u, marker="s", lw=1.4, ls="--", color=PAL[pol], alpha=0.8, label=f"{lbl} [Unconstrained]")
axes[0].axhline(res["module8_cost_sweep"]["0.0020"]["No MCG"]["netben_cost"][0], color="#444444", ls=":", lw=1.2, label="No MCG (88.23)")
axes[0].set_xscale("log"); axes[0].set_xlabel("Normalized Per-Test Consumable Cost c_test (log scale)")
axes[0].set_ylabel("Cost-Adjusted Net Benefit (per 1,000)"); axes[0].set_title("(A) Net Benefit: Capacity-Constrained vs. Unconstrained")
axes[0].legend(frameon=False, fontsize=7.0, ncol=2, loc="lower left")

for pol, lbl in [("Oracle Bayes + VOI", "Oracle Bayes + VOI"), ("Logistic + VOI", "Logistic + VOI"), ("Fuzzy + VOI (Isotonic)", "Fuzzy + VOI (Isotonic)")]:
    lam_b = [res["module8_cost_sweep"][ck][f"{pol} [B=15%]"]["lambda"][0] for ck in c_keys]
    tot_b = [l + c for l, c in zip(lam_b, c_vals)]
    axes[1].plot(c_vals, lam_b, marker="o", lw=1.9, color=PAL[pol], label=f"{lbl} shadow price λ*")
    axes[1].plot(c_vals, tot_b, marker="", lw=1.3, ls="--", color=PAL[pol], alpha=0.75, label=f"{lbl} total threshold (λ* + c_test)")
axes[1].axvline(0.002, color="#666666", ls=":", lw=1.1, label="Baseline c_test = 0.002")
axes[1].set_xscale("log"); axes[1].set_xlabel("Normalized Per-Test Consumable Cost c_test (log scale)")
axes[1].set_ylabel("Effective VOI Stopping Threshold"); axes[1].set_title("(B) Endogenous Capacity Shadow Price λ* at B = 15%")
axes[1].legend(frameon=False, fontsize=7.2, loc="center left")

plt.tight_layout(); plt.savefig("results/figures/Fig6.png"); plt.close()
print("Saved Fig6.png")
