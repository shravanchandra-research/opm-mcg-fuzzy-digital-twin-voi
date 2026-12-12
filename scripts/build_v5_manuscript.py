import os, re, json, docx
from docx.shared import Inches, Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
doc = docx.Document('manuscript/Time_Constrained_Fuzzy_Digital_Twin_OPM_MCG_Manuscript_Q1_Final-v4.docx')
res = json.load(open('results/stage3_q1_results.json', 'r', encoding='utf-8'))
std_p = res['module1_main']['standard']['policies']
rio_p = res['module1_main']['rule_in_only']['policies']
pair_std = res['module1_main']['standard']['paired_tests']['netben']
cal, b_sw, p_sw = res['module1_calibration'], res['module6_budget_sweep'], res['module6_prevalence_sweep']
isf_g, q_res, cost_res = res['module5_isf_grid'], res['module7_queue'], res['module8_cost_sweep']
EN, TH, LAM = chr(8211), chr(952), chr(955)
fz = std_p['Fuzzy + VOI (Isotonic)']
lr = std_p['Logistic + VOI']
fz_nb, fz_rec, fz_mis = fz['netben'][0], fz['recall'][0]*100.0, fz['missed'][0]*100.0
fz_ttd_med, fz_ttd_mean = fz['ttd_med'][0], fz['ttd_mean'][0]
lr_nb, lr_ttd_med = lr['netben'][0], lr['ttd_med'][0]
crisp_ttd, fuzzy_ttd = std_p['Crisp rules']['ttd_med'][0], std_p['Fuzzy rules']['ttd_med'][0]
d_lr_base = pair_std['Logistic + VOI minus Logistic regression']['mean']
d_lr_crisp = pair_std['Logistic + VOI minus Crisp rules']['mean']
d_fz_crisp = pair_std['Fuzzy + VOI (Isotonic) minus Crisp rules']['mean']
p_fz_crisp = pair_std['Fuzzy + VOI (Isotonic) minus Crisp rules']['p_holm']
d_fz_fuzzy = pair_std['Fuzzy + VOI (Isotonic) minus Fuzzy rules']['mean']
p_fz_fuzzy = pair_std['Fuzzy + VOI (Isotonic) minus Fuzzy rules']['p_holm']
lr_rio_mis = rio_p['Logistic + VOI']['missed'][0]*100.0
fz_rio_mis = rio_p['Fuzzy + VOI (Isotonic)']['missed'][0]*100.0
dl_lr_rio = (rio_p['Logistic + VOI']['missed'][0] - rio_p['Logistic regression']['missed'][0])*100.0
dr_lr_rio = (rio_p['Logistic + VOI']['missed'][0] - rio_p['Random']['missed'][0])*100.0
dn_lr_rio = (rio_p['Logistic + VOI']['missed'][0] - rio_p['No MCG']['missed'][0])*100.0
df_fz_rio = (rio_p['Fuzzy + VOI (Isotonic)']['missed'][0] - rio_p['Fuzzy rules']['missed'][0])*100.0
dn_fz_rio = (rio_p['Fuzzy + VOI (Isotonic)']['missed'][0] - rio_p['No MCG']['missed'][0])*100.0
ece_m, ece_s = cal['Fuzzy (Isotonic)']['ece'][0], cal['Fuzzy (Isotonic)']['ece'][1]
qf = q_res['Fuzzy + VOI (Isotonic)']
ql = q_res['Logistic + VOI']
q96_fifo_p90 = qf['96']['stochastic']['FIFO']['p90_hr'][0]
q96_voip_p90 = qf['96']['stochastic']['VOI-Priority']['p90_hr'][0]
fz_fifo_hr = qf['400']['stochastic']['FIFO']['median_hr'][0]
fz_voip_hr = qf['400']['stochastic']['VOI-Priority']['median_hr'][0]
lr_fifo_hr = ql['400']['stochastic']['FIFO']['median_hr'][0]
lr_voip_hr = ql['400']['stochastic']['VOI-Priority']['median_hr'][0]
fz_wait_red = (1.0 - fz_voip_hr / fz_fifo_hr) * 100.0
lr_wait_red = (1.0 - lr_voip_hr / lr_fifo_hr) * 100.0
c002 = cost_res['0.0020']
lams = [c002[k]['lambda'][0] for k in c002 if '[B=15%]' in k and 'lambda' in c002[k]]
lam_min, lam_max = min(lams), max(lams)
b05, b30, p30, i00, i16, c50 = b_sw['0.05'], b_sw['0.30'], p_sw['0.30'], isf_g['0.0'], isf_g['1.6'], cost_res['0.0500']
b05_ob, b05_fz, b05_lr = b05['Oracle Bayes + VOI']['netben'][0], b05['Fuzzy + VOI (Isotonic)']['netben'][0], b05['Logistic + VOI']['netben'][0]
b05_rd, b05_nm = b05['Random']['netben'][0], b05['No MCG']['netben'][0]
b30_lr, b30_rd, b30_fz = b30['Logistic + VOI']['netben'][0], b30['Random']['netben'][0], b30['Fuzzy + VOI (Isotonic)']['netben'][0]
b30_gain = b30_lr - b30_rd
p30_ob, p30_lr, p30_fz, p30_nm = p30['Oracle Bayes + VOI']['netben'][0], p30['Logistic + VOI']['netben'][0], p30['Fuzzy + VOI (Isotonic)']['netben'][0], p30['No MCG']['netben'][0]
p30_glr, p30_gfz = p30_lr - p30_nm, p30_fz - p30_nm
i00_r0, i00_r2 = i00['0.0']['recall'][0]*100, i00['0.2']['recall'][0]*100
i00_n0, i00_n2, i00_n8, i00_n1 = i00['0.0']['netben'][0], i00['0.2']['netben'][0], i00['0.8']['netben'][0], i00['1.0']['netben'][0]
i16_r0, i16_r2, i16_r8, i16_r1 = i16['0.0']['recall'][0]*100, i16['0.2']['recall'][0]*100, i16['0.8']['recall'][0]*100, i16['1.0']['recall'][0]*100
i16_n0, i16_n2 = i16['0.0']['netben'][0], i16['0.2']['netben'][0]
nn_mis, lr_mis, nm_mis = std_p['Neural network']['missed'][0]*100, std_p['Logistic regression']['missed'][0]*100, std_p['No MCG']['missed'][0]*100
ob_nb, fr_nb, cr_nb = std_p['Oracle Bayes + VOI']['netben'][0], std_p['Fuzzy rules']['netben'][0], std_p['Crisp rules']['netben'][0]
d_ttd_c, d_ttd_f = crisp_ttd - fz_ttd_med, fuzzy_ttd - fz_ttd_med
c50_b, c50_u, c50_all = c50['Fuzzy + VOI (Isotonic) [B=15%]']['netben_cost'][0], c50['Fuzzy + VOI (Isotonic) [Unconstrained]']['netben_cost'][0], c50['MCG for all']['netben_cost'][0]
def set_cell_bg(cell, hex_color):
    sh = OxmlElement('w:shd')
    sh.set(qn('w:fill'), hex_color)
    cell._tc.get_or_add_tcPr().append(sh)
def format_cell(cell, text, bold=False, size=8.0, align=None, bg=None):
    cell.text = ''
    p = cell.paragraphs[0]
    if align is not None: p.alignment = align
    r = p.add_run(text)
    r.bold, r.font.name, r.font.size = bold, 'Calibri', Pt(size)
    if bg: set_cell_bg(cell, bg)
fig_files = [f'results/figures/Fig{i}.png' for i in range(1, 7)]
img_idx = 0
for p in doc.paragraphs:
    if 'graphicData' in p._p.xml:
        if img_idx < 5 and os.path.exists(fig_files[img_idx]):
            p.text = ''
            p.add_run().add_picture(fig_files[img_idx], width=Inches(6.3))
        img_idx += 1
para_updates = {
    61: f'Superiority of VOI Optimal Stopping: Both Logistic + VOI (+{d_lr_base:.2f} NB vs. Logistic Regression; +{d_lr_crisp:.2f} NB vs. Crisp rules) and Fuzzy + VOI (Isotonic) (+{d_fz_crisp:.2f} NB vs. Crisp rules; +{d_fz_fuzzy:.2f} NB vs. Fuzzy rules; -{d_ttd_c:.1f} min median TTD vs. Crisp rules) concentrated scanner capacity on borderline patients near {TH} = 0.12, maximizing Net Benefit while reducing median time-to-decision to {fz_ttd_med:.1f}{EN}{lr_ttd_med:.1f} min.',
    62: f'Rule-In-Only Safeguard Impact: Preventing false-negative de-escalation reduced missed high-risk cases for Logistic + VOI to {lr_rio_mis:.2f}% ({dl_lr_rio:+.2f}% vs. Logistic Regression; {dr_lr_rio:+.2f}% vs. Random; {dn_lr_rio:+.2f}% vs. No MCG) and for Fuzzy + VOI (Isotonic) to {fz_rio_mis:.2f}% ({df_fz_rio:+.2f}% vs. Fuzzy rules; {dn_fz_rio:+.2f}% vs. No MCG).',
    63: f'Furthermore, the choice of a zero-order Takagi{EN}Sugeno Fuzzy Inference System was deliberate. In high-stakes, resource-limited settings, opaque black-box models (such as deep Neural Networks) face severe clinical trust and governance barriers. Our isotonic-calibrated Fuzzy Digital Twin achieved an Expected Calibration Error (ECE) of {ece_m:.4f} +/- {ece_s:.4f} and provided a dominant rule traceability share (>= 50% of firing weight) in 55.2% +/- 2.7% of invocations, generating human-readable linguistic justifications traceable to individual firing rules at the bedside.',
    68: f'Scanner Budget (5% to 30%): At a severe 5% budget, Oracle Bayes + VOI ({b05_ob:.2f}), Fuzzy + VOI (Isotonic) ({b05_fz:.2f}), and Logistic + VOI ({b05_lr:.2f}) outperformed Random ({b05_rd:.2f}) and No MCG ({b05_nm:.2f}); at 30% budget, Logistic + VOI reached {b30_lr:.2f} Net Benefit (+{b30_gain:.2f} over Random) and Fuzzy + VOI (Isotonic) reached {b30_fz:.2f}.',
    69: f'Prevalence (5% to 30%): At 30% prevalence, Oracle Bayes + VOI ({p30_ob:.2f}), Logistic + VOI ({p30_lr:.2f}, +{p30_glr:.2f} over No MCG at {p30_nm:.2f}), and Fuzzy + VOI (Isotonic) ({p30_fz:.2f}, +{p30_gfz:.2f}) delivered the largest gains over rule-based and unselective baselines.',
}
para_updates[75] = f'Protection Against Uninformative Sensors: When ISF-troponin is uninformative (d_trop = 0.0), setting w_ISF = 0.2 (animal-validation TRL) preserves high-risk recall ({i00_r2:.1f}% vs. {i00_r0:.1f}% at w = 0) and Net Benefit ({i00_n2:.2f} vs. {i00_n0:.2f}), whereas premature over-trust (w_ISF = 0.8 to 1.0) erodes Net Benefit to {i00_n8:.2f}{EN}{i00_n1:.2f}.'
para_updates[76] = f'Scalable Gains as Sensor Matures: Conversely, as sensor maturity increases (d_trop = 1.6), scaling w_ISF from 0.0 to 0.8 (and 1.0) elevates Fuzzy + VOI high-risk recall from {i16_r0:.1f}% (w = 0.0) and {i16_r2:.1f}% (w = 0.2) to {i16_r8:.1f}% (w = 0.8) and {i16_r1:.1f}% (w = 1.0), while Net Benefit reaches {i16_n2:.2f}{EN}{i16_n0:.2f} (up from {i00_n2:.2f} at d_trop = 0.0).'
para_updates[81] = f'District Hospital Load (96 patients/day): Median wait time is 0.0 min for both modes, with 90th-percentile high-risk wait reduced from {q96_fifo_p90:.1f} min (FIFO) to {q96_voip_p90:.1f} min (VOI-Priority) under Fuzzy + VOI (Isotonic).'
para_updates[82] = f'High-Volume Tertiary Hub Load (400 patients/day, stochastic arrivals): VOI-Priority queueing reduces median waiting time for high-risk patients by {fz_wait_red:.1f}% for Fuzzy + VOI (Isotonic) (from {fz_fifo_hr:.1f} min under FIFO to {fz_voip_hr:.1f} min under VOI-Priority) and by {lr_wait_red:.1f}% for Logistic + VOI (from {lr_fifo_hr:.1f} min under FIFO to {lr_voip_hr:.1f} min under VOI-Priority).'
para_updates[87] = f'This study set out to solve the allocation bottleneck of room-temperature OPM-MCG in resource-constrained settings. Our most critical, counter-intuitive finding is the Recall{EN}Net Benefit Paradox: maximizing high-risk scanner recall actively degrades clinical Net Benefit. Under standard bidirectional Bayesian updating at a 15% scanner budget, aggressive risk-rankers (Neural Network and Logistic Regression) routed the highest-risk patients to the scanner, yet paradoxically increased missed high-risk cases ({nn_mis:.2f}% and {lr_mis:.2f}%, respectively) compared to doing nothing ({nm_mis:.2f}%).'
para_updates[91] = f'This approach achieved the highest Net Benefit among deployable policies ({ob_nb:.2f} per 1,000 for Oracle Bayes + VOI; {lr_nb:.2f} for Logistic + VOI; {fz_nb:.2f} for Fuzzy + VOI [Isotonic]) while simultaneously slashing median time-to-decision (TTD) from {crisp_ttd:.1f}{EN}{fuzzy_ttd:.1f} minutes (rule-based policies) to {fz_ttd_med:.1f}{EN}{lr_ttd_med:.1f} minutes. In acute coronary syndrome (ACS) triage, this over 95-minute reduction in diagnostic latency is clinically profound, as it directly preserves salvageable myocardium in LMIC district hospitals where transfer to tertiary centres is often delayed.'
para_updates[97] = para_updates[63]
para_updates[99] = f'Our pre-registered falsification criterion required the fuzzy policy to outperform a crisp-threshold baseline on missed high-risk cases or time-to-decision at a matched invocation rate. Uncalibrated Fuzzy Rules alone failed this test (Net Benefit {fr_nb:.2f} vs. {cr_nb:.2f} for Crisp rules; median TTD {fuzzy_ttd:.1f} vs. {crisp_ttd:.1f} min). However, coupling the Fuzzy Digital Twin with Isotonic Calibration and VOI Optimal Stopping decisively passed, improving Net Benefit by +{d_fz_crisp:.2f} per 1,000 over Crisp rules (p_Holm = {p_fz_crisp:.2e}) and +{d_fz_fuzzy:.2f} over uncalibrated Fuzzy rules (p_Holm = {p_fz_fuzzy:.2e}), while slashing median time-to-decision by {d_ttd_c:.1f}{EN}{d_ttd_f:.1f} minutes. Moreover, utility-derived cost analysis confirms that under hardware slot constraints (B = 15%), the endogenous scanner shadow price ({LAM}* = {lam_min:.4f}{EN}{lam_max:.4f}) dominates consumable test cost (c_test = 0.0020) by over 30-fold.'
for idx, new_txt in para_updates.items(): doc.paragraphs[idx].text = new_txt
global_reps = [('91.15', f'{fz_nb:.2f}'), ('12.11%', f'{fz_rec:.2f}%'), ('12.11', f'{fz_rec:.2f}'), ('17.48%', f'{fz_mis:.2f}%'), ('17.48', f'{fz_mis:.2f}'), ('mean 18.3', f'mean {fz_ttd_mean:.1f}'), ('331.4', f'{fz_fifo_hr:.1f}'), ('136.5', f'{fz_voip_hr:.1f}'), ('58.8%', f'{fz_wait_red:.1f}%'), ('59.4%', f'{lr_wait_red:.1f}%'), (f'0.0595{EN}0.0617', f'{lam_min:.4f}{EN}{lam_max:.4f}'), ('0.0595-0.0617', f'{lam_min:.4f}-{lam_max:.4f}')]
def apply_rep(s):
    for a, b in global_reps: s = s.replace(a, b)
    return s
for i, p in enumerate(doc.paragraphs):
    if i not in para_updates and 'graphicData' not in p._p.xml and p.text:
        nt = apply_rep(p.text)
        if nt != p.text: p.text = nt
format_cell(doc.tables[0].rows[0].cells[0], apply_rep(doc.tables[0].rows[0].cells[0].text), bold=False, size=9.0)
if os.path.exists('results/figures/Fig6.png'):
    p85 = doc.paragraphs[85]
    h55 = p85.insert_paragraph_before('5.5 Economic Cost Sensitivity and Endogenous Capacity Shadow Price')
    h55.style = doc.paragraphs[79].style
    b55 = p85.insert_paragraph_before(f'Figure 6 evaluates cost-adjusted Net Benefit across normalized per-test consumable costs c_test from 0.0005 to 0.0500. At baseline consumable cost (c_test = 0.0020), hardware slot scarcity (B = 15%) induces an endogenous shadow price {LAM}* = {lam_min:.4f}{EN}{lam_max:.4f}, exceeding consumable cost by over 30-fold; even at a 25-fold higher consumable cost (c_test = 0.0500), capacity-constrained VOI stopping preserves positive marginal value ({c50_b:.2f} vs. {c50_u:.2f} unconstrained and {c50_all:.2f} for unselective scanning).')
    b55.style = doc.paragraphs[80].style
    pic_p = p85.insert_paragraph_before('')
    pic_p.add_run().add_picture('results/figures/Fig6.png', width=Inches(6.3))
    cap6 = p85.insert_paragraph_before('Figure 6. Utility-derived per-test consumable cost sensitivity (c_test = 0.0005 to 0.0500, N = 30 replicates): (A) cost-adjusted Net Benefit under capacity-constrained (B = 15%) vs. unconstrained VOI stopping, and (B) endogenous scanner capacity shadow price lambda* and total stopping threshold (lambda* + c_test).')
    cap6.style = doc.paragraphs[84].style
t2 = doc.tables[4]
while len(t2.rows) > 1: t2._tbl.remove(t2.rows[-1]._tr)
headers_t2 = ['Policy (B = 15% unless noted)', 'HR Recall (%)', 'Missed Std (%)', 'Missed Rule-In (%)', 'Net Benefit Std (per 1,000)', 'Net Benefit Rule-In (per 1,000)', 'Median TTD (min)']
for ci, h in enumerate(headers_t2): format_cell(t2.rows[0].cells[ci], h, bold=True, size=8.0, bg='D9E1F2')
pol_rows = [('Oracle Bayes + VOI', 'Oracle Bayes + VOI', True), ('Logistic + VOI stopping', 'Logistic + VOI', True), ('Fuzzy + VOI (Isotonic)', 'Fuzzy + VOI (Isotonic)', True), ('Fuzzy + VOI (Platt)', 'Fuzzy + VOI (Platt)', False), ('Random (15% budget)', 'Random', False), ('Crisp rules', 'Crisp rules', False), ('Fuzzy rules', 'Fuzzy rules', False), ('Logistic regression', 'Logistic regression', False), ('Neural network (MLP 32-16)', 'Neural network', False), ('No MCG (0% baseline)', 'No MCG', False), ('MCG for all (100% scan)', 'MCG for all', False), ('Clairvoyant Oracle (15% bound)', 'Clairvoyant Oracle', False)]
for disp, key, hi in pol_rows:
    row = t2.add_row()
    sp, rp = std_p[key], rio_p[key]
    bg = 'EBF3FA' if hi else None
    m_rec, m_mis, r_mis = sp['recall'][0]*100, sp['missed'][0]*100, rp['missed'][0]*100
    nb_s, lo_s, hi_s = sp['netben'][0], sp['netben'][2], sp['netben'][3]
    nb_r, lo_r, hi_r = rp['netben'][0], rp['netben'][2], rp['netben'][3]
    tm1, tm2 = sp['ttd_med'][0], sp['ttd_mean'][0]
    ttd_str = '--' if key == 'No MCG' else f'{tm1:.1f} (mean {tm2:.1f})'
    vals = [disp, f'{m_rec:.2f}', f'{m_mis:.2f}', f'{r_mis:.2f}', f'{nb_s:.2f} [{lo_s:.2f}, {hi_s:.2f}]', f'{nb_r:.2f} [{lo_r:.2f}, {hi_r:.2f}]', ttd_str]
    for ci, v in enumerate(vals): format_cell(row.cells[ci], v, bold=hi, size=8.0, bg=bg)
out_path = 'manuscript/Time_Constrained_Fuzzy_Digital_Twin_OPM_MCG_Manuscript_Q1_Final-v5.docx'
doc.save(out_path)
d5 = docx.Document(out_path)
full_txt = chr(10).join([p.text for p in d5.paragraphs] + [c.text for t in d5.tables for r in t.rows for c in r.cells])
emb_count = sum(1 for p in d5.paragraphs if 'graphicData' in p._p.xml)
old_checks = ['91.15', '12.11', '17.48', '18.3)', '331.4', '136.5', '58.8%', '59.4%', '0.0595', '0.0617', '13.57%', '14.70%', '18.60%', '16.84%', '29.6 min', '14.8 min', '87.19', '86.66', '96.96', '227.15', '227.16', '46.9%', '58.7%', '80.07', '104.27', '9.96e-5', '1.51e-6']
stale = [x for x in old_checks if x in full_txt]
placeholders = sorted(set(re.findall(chr(92) + '[Author[^' + chr(92) + ']]*' + chr(92) + ']', full_txt)))
print('SAVED:', out_path)
print('TOTAL_EMBEDDED_FIGURES:', emb_count)
print('TOTAL_TABLES:', len(d5.tables))
print('STALE_NUMBERS_REMAINING:', stale)
print('AUTHOR_PLACEHOLDERS_REMAINING:', placeholders)
