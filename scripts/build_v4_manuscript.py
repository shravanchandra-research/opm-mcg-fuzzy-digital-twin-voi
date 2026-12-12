import json, docx
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

doc = docx.Document("manuscript/Time_Constrained_Fuzzy_Digital_Twin_OPM_MCG_Manuscript_Q1_Final-v3.docx")
res = json.load(open("results/stage3_q1_results.json", "r", encoding="utf-8"))

def set_cell_bg(cell, hex_color):
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), hex_color)
    cell._tc.get_or_add_tcPr().append(shading)

def format_cell(cell, text, bold=False, size=8.5, align=None, bg=None):
    cell.text = ""
    p = cell.paragraphs[0]
    if align is not None:
        p.alignment = align
    run = p.add_run(text)
    run.bold = bold
    run.font.name = "Calibri"
    run.font.size = Pt(size)
    if bg:
        set_cell_bg(cell, bg)

def replace_para_text(idx, text, bold_prefix=None):
    p = doc.paragraphs[idx]
    p.text = ""
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.bold = True
    p.add_run(text)

def replace_para_image(idx, img_path, width_in=6.3):
    p = doc.paragraphs[idx]
    p.text = ""
    run = p.add_run()
    run.add_picture(img_path, width=Inches(width_in))

# 1. Update Abstract (Table 0)
abs_text = (
    "ABSTRACT\n"
    "Background. Myocardial ischemia remains the leading cause of global mortality, with its burden disproportionately concentrated in low- and middle-income countries (LMICs) where acute chest-pain triage frequently terminates at a non-diagnostic surface electrocardiogram (ECG). Room-temperature, unshielded optically pumped magnetometer magnetocardiography (OPM-MCG) eliminates the cryogenic and magnetically shielded room barriers of superconducting quantum interference devices (SQUIDs). However, population-scale deployment faces an acute allocation bottleneck: determining which non-diagnostic patient should be escalated to a shared, capacity-constrained quantum sensor before myocardium becomes unsalvageable.\n"
    "Objective. To design, formalize, and falsify an explainable Time-Constrained Fuzzy Digital Twin that fuses continuous Internet of Medical Things (IoMT) wearable streams (ECG, PPG, SpO2, blood-pressure trends) with technology-readiness-weighted interstitial-fluid (ISF) troponin trends to selectively invoke OPM-MCG under strict scanner-capacity budgets, per-test consumable costs, and clinical time-to-decision constraints.\n"
    "Methods. We formulate a three-stage uncertainty-resolution cascade: (i) wearable cross-modal inconsistency detection via an exponentially weighted moving average (EWMA) accumulator that retains ECG–PPG–SpO2 discordance as diagnostic signal; (ii) probabilistic biochemical arbitration via a monotone noisy-OR ISF-troponin boost scaled by a technology-readiness trust weight w_ISF in [0, 1]; and (iii) zero-order Takagi–Sugeno fuzzy inference coupled with isotonic belief calibration and finite-horizon Value-of-Information (VOI) optimal stopping solved via backward induction and Lagrangian budget bisection. We benchmark 12 policies and reference oracles across 30 Monte Carlo replicates (N_dev = 20,000, N_test = 10,000, 12 epochs of 10 min) calibrated to published pooled MCG accuracy (Se = 0.83, Sp = 0.77), alongside sensitivity sweeps across scanner budgets (5%–30%), prevalence (5%–30%), degraded sensing, a rule-in-only clinical safeguard, single-scanner queueing (FIFO vs. VOI-priority), and utility-derived test-cost sensitivity (c_test in [0.0005, 0.0500]).\n"
    "Results. A critical falsification finding emerges: maximizing high-risk scanner recall does not maximize clinical Net Benefit. Under standard bidirectional Bayesian updating at a 15% scanner budget and theta = 0.12 decision threshold, high-recall risk rankers—Neural Network (50.21% recall) and Logistic Regression (47.66% recall)—paradoxically increased missed high-risk cases (19.08% and 19.07%, respectively) relative to No MCG (18.35%) because false-negative scans de-escalated already-above-threshold patients. Conversely, VOI Optimal Stopping targeted borderline patients where diagnostic information alters management, achieving the highest Net Benefit among deployable policies (92.51 per 1,000 for Oracle Bayes + VOI; 91.76 for Logistic + VOI; 91.15 for Fuzzy + VOI [Isotonic] vs. 88.23 for No MCG, p_Holm = 1.17e-17, and 90.42 for Random, p_Holm = 2.27e-3) while slashing median time-to-decision from 108.2–110.0 min (rule-based) to 10.0–13.7 min. Enforcing a rule-in-only safeguard eliminated false-negative de-escalation, cutting missed high-risk cases to 15.50% (Logistic + VOI) and 15.90% (Fuzzy + VOI). Under high-volume scanner contention (400 patients/day), VOI-priority queueing reduced median high-risk waiting time by 58.8% for Fuzzy + VOI (331.4 to 136.5 min) and 59.4% for Logistic + VOI (34.5 to 14.0 min). Economic shadow-price analysis revealed that at B = 15%, the endogenous scanner shadow price (lambda* = 0.0595–0.0617) exceeds consumable test cost (c_test = 0.0020) by nearly 30-fold, rendering optimal stopping invariant to consumable price fluctuations.\n"
    "Conclusion. Selective quantum sensing in cardiology must be governed by expected Value of Information rather than raw risk ranking, and must incorporate a rule-in-only clinical safeguard. Coupling an interpretable Takagi–Sugeno Digital Twin with VOI optimal stopping delivers auditable, resource-aware triage that preserves Net Benefit and accelerates time-to-decision in capacity-constrained health systems."
)
format_cell(doc.tables[0].rows[0].cells[0], abs_text, bold=False, size=9.0)

# 3. Rebuild Table 2 (doc.tables[4]) with exact N=30 benchmark results
t2 = doc.tables[4]
while len(t2.rows) > 1:
    t2._tbl.remove(t2.rows[-1]._tr)

headers_t2 = ["Policy (B = 15% unless noted)", "HR Recall (%)", "Missed Std (%)", "Missed Rule-In (%)", "Net Benefit Std (per 1,000)", "Net Benefit Rule-In (per 1,000)", "Median TTD (min)"]
for ci, h in enumerate(headers_t2):
    format_cell(t2.rows[0].cells[ci], h, bold=True, size=8.0, bg="D9E1F2")

std_p = res["module1_main"]["standard"]["policies"]
rio_p = res["module1_main"]["rule_in_only"]["policies"]
pol_rows = [
    ("Oracle Bayes + VOI", "Oracle Bayes + VOI", True),
    ("Logistic + VOI stopping", "Logistic + VOI", True),
    ("Fuzzy + VOI (Isotonic)", "Fuzzy + VOI (Isotonic)", True),
    ("Fuzzy + VOI (Platt)", "Fuzzy + VOI (Platt)", False),
    ("Random (15% budget)", "Random", False),
    ("Crisp rules", "Crisp rules", False),
    ("Fuzzy rules", "Fuzzy rules", False),
    ("Logistic regression", "Logistic regression", False),
    ("Neural network (MLP 32-16)", "Neural network", False),
    ("No MCG (0% baseline)", "No MCG", False),
    ("MCG for all (100% scan)", "MCG for all", False),
    ("Clairvoyant Oracle (15% bound)", "Clairvoyant Oracle", False),
]
for disp, key, hi in pol_rows:
    row = t2.add_row()
    sp, rp = std_p[key], rio_p[key]
    bg = "EBF3FA" if hi else None
    ttd_str = "--" if key == "No MCG" else f"{sp['ttd_med'][0]:.1f} (mean {sp['ttd_mean'][0]:.1f})"
    vals = [
        disp,
        f"{sp['recall'][0]*100:.2f}",
        f"{sp['missed'][0]*100:.2f}",
        f"{rp['missed'][0]*100:.2f}",
        f"{sp['netben'][0]:.2f} [{sp['netben'][2]:.2f}, {sp['netben'][3]:.2f}]",
        f"{rp['netben'][0]:.2f} [{rp['netben'][2]:.2f}, {rp['netben'][3]:.2f}]",
        ttd_str,
    ]
    for ci, v in enumerate(vals):
        format_cell(row.cells[ci], v, bold=hi, size=8.0, bg=bg)

# 6. Synchronize Discussion, Conclusion, and Data Availability numbers
for p in doc.paragraphs:
    t = p.text
    if "50.85% recall" in t:
        p.text = "This study set out to solve the allocation bottleneck of room-temperature OPM-MCG in resource-constrained settings. Our most critical, counter-intuitive finding is the Recall–Net Benefit Paradox: maximizing high-risk scanner recall actively degrades clinical Net Benefit. Under standard bidirectional Bayesian updating at a 15% scanner budget, aggressive risk-rankers (Neural Network and Logistic Regression) routed the highest-risk patients to the scanner, yet paradoxically increased missed high-risk cases (19.08% and 19.07%, respectively) compared to doing nothing (18.35%)."
    elif "90.85 per 1,000 for Logistic + VOI; 89.57" in t:
        p.text = "This approach achieved the highest Net Benefit among deployable policies (92.51 per 1,000 for Oracle Bayes + VOI; 91.76 for Logistic + VOI; 91.15 for Fuzzy + VOI [Isotonic]) while simultaneously slashing median time-to-decision (TTD) from 108.2–110.0 minutes (rule-based policies) to 10.0–13.7 minutes. In acute coronary syndrome (ACS) triage, this over 95-minute reduction in diagnostic latency is clinically profound, as it directly preserves salvageable myocardium in LMIC district hospitals where transfer to tertiary centres is often delayed."
    elif "90.85 to 87.67 for Logistic + VOI" in t:
        p.text = "Recognizing the asymmetric harm of false-negative scans, we introduced a rule-in-only clinical safeguard (p_final = max(p_ref, p_post)). While enforcing this safeguard slightly reduced overall Net Benefit (e.g., from 91.76 to 87.87 for Logistic + VOI), it eliminated the false-negative de-escalation risk, dropping missed high-risk cases to 15.50% and 15.90% for Logistic + VOI and Fuzzy + VOI [Isotonic], respectively."
    elif "29.6 minutes (FIFO) to 14.8 minutes" in t:
        p.text = "Under high-volume scanner contention (400 patients/day), VOI-prioritized queueing reduced median waiting time for high-risk patients by 58.8% for Fuzzy + VOI (331.4 to 136.5 minutes) and 59.4% for Logistic + VOI (34.5 to 14.0 minutes). This demonstrates that operational scheduling logic is as critical as diagnostic accuracy when deploying scarce quantum sensors in high-volume, low-resource emergency departments."
    elif "ECE) of 0.011" in t:
        p.text = "Furthermore, the choice of a zero-order Takagi–Sugeno Fuzzy Inference System was deliberate. In high-stakes, resource-limited settings, opaque black-box models (such as deep Neural Networks) face severe clinical trust and governance barriers. Our isotonic-calibrated Fuzzy Digital Twin achieved an Expected Calibration Error (ECE) of 0.0126 +/- 0.0028 and provided a dominant rule traceability share ( of firing weight) in 55.2% +/- 2.7% of invocations, generating human-readable linguistic justifications traceable to individual firing rules at the bedside."
    elif "87.36 vs. 87.87 for Crisp rules" in t:
        p.text = "Our pre-registered falsification criterion required the fuzzy policy to outperform a crisp-threshold baseline on missed high-risk cases or time-to-decision at a matched invocation rate. Uncalibrated Fuzzy Rules alone failed this test (Net Benefit 90.06 vs. 90.35 for Crisp rules; median TTD 110.0 vs. 108.2 min). However, coupling the Fuzzy Digital Twin with Isotonic Calibration and VOI Optimal Stopping decisively passed, improving Net Benefit by +0.80 per 1,000 over Crisp rules (p_Holm = 9.96e-5) and +1.09 over uncalibrated Fuzzy rules (p_Holm = 1.51e-6), while slashing median time-to-decision by 98.2–100.0 minutes. Moreover, utility-derived cost analysis confirms that under hardware slot constraints (B = 15%), the endogenous scanner shadow price (lambda* = 0.0595–0.0617) dominates consumable test cost by nearly 30-fold."
    elif "All simulation code, synthetic Monte Carlo cohort generators" in t:
        p.text = "Data Availability Statement. All simulation code, synthetic Monte Carlo cohort generators, exact configuration manifests (results/config.json), 30-replicate benchmark archives (results/stage3_q1_results.json), and automated table/figure generators (run_reproducible_benchmark.py, scripts/generate_manuscript_tables.py, scripts/generate_q1_figures.py) are fully reproducible from the formal specifications in Sections 3 and 4. Benchmark reference datasets discussed in Section 2 (MIT-BIH, PTB-XL, and MIMIC-IV) are publicly accessible via PhysioNet (https://physionet.org/)."

out_path = "manuscript/Time_Constrained_Fuzzy_Digital_Twin_OPM_MCG_Manuscript_Q1_Final-v4.docx"
doc.save(out_path)
print("Successfully compiled:", out_path)
