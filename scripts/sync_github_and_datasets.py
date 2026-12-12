import os, subprocess, docx
def get_repo_info():
    remotes = ['origin', 'shravan']
    try:
        for r in subprocess.check_output(['git', 'remote'], stderr=subprocess.DEVNULL).decode().split():
            if r not in remotes: remotes.append(r)
    except Exception:
        pass
    for remote in remotes:
        try:
            url = subprocess.check_output(['git', 'remote', 'get-url', remote], stderr=subprocess.DEVNULL).decode().strip()
            if url:
                if url.startswith('git@github.com:'): url = 'https://github.com/' + url.split(':', 1)[1]
                if url.endswith('.git'): url = url[:-4]
                return url, remote
        except Exception:
            continue
    return 'https://github.com/shravan/opm-mcg-fuzzy-digital-twin-voi', None
repo_url, remote_name = get_repo_info()
try:
    commit_hash = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD']).decode().strip()
except Exception:
    commit_hash = 'main'
print(f'Detected GitHub URL: {repo_url} (remote: {remote_name}) | Commit: {commit_hash}')
doc_path = 'manuscript/Time_Constrained_Fuzzy_Digital_Twin_OPM_MCG_Manuscript_Q1_Final-v4.docx'
doc = docx.Document(doc_path)
def copy_run_style(src_p, dst_p, text, force_bold=None):
    dst_p.text = ''
    r = dst_p.add_run(text)
    if src_p.runs:
        sr = src_p.runs[0]
        if sr.font.name: r.font.name = sr.font.name
        if sr.font.size: r.font.size = sr.font.size
        r.bold = sr.bold if force_bold is None else force_bold
    elif force_bold is not None:
        r.bold = force_bold
    dst_p.alignment = src_p.alignment
data_avail_body = f'All simulation source code, 8-module validation suites, unit and mathematical invariance tests (pytest), exact hyperparameter manifests (results/config.json), 30-replicate Monte Carlo outputs (results/stage3_q1_results.json), and 300-DPI figure generation scripts are openly archived under the MIT License at {repo_url} (commit {commit_hash}). Because this study establishes a falsifiable pre-clinical computational benchmark using a synthetic generative state-space cohort (N = 30 replicates, M = 2,000 patients per replicate), no new human subjects were enrolled. To support external multi-center calibration and prospective clinical validation across each digital twin modality, observation noise floors and transition priors map directly to four open-access public repositories: (1) PTB-XL and the PTB Diagnostic ECG Database (PhysioNet; 21,799 annotated 12-lead ECG recordings) for acute/subacute myocardial infarction and ST-T ischemia priors; (2) MIMIC-IV and MIMIC-IV-ED (PhysioNet) for emergency department chest-pain arrival rates, longitudinal high-sensitivity cardiac troponin trajectories, and disposition outcomes; (3) WESAD and PPG-DaLiA (UCI Machine Learning Repository / PhysioNet) for wearable photoplethysmography, heart-rate variability, and motion-artifact baselines; and (4) publicly archived multi-channel magnetocardiography (MCG) recordings on PhysioNet and Zenodo OPM biomagnetic datasets for forward-model and sensor noise-floor verification.'
updated = False
for i, p in enumerate(doc.paragraphs):
    txt = p.text.strip()
    if txt.lower().startswith('data availability') or txt.lower().startswith('data and code availability'):
        if len(txt) < 45 and i + 1 < len(doc.paragraphs):
            copy_run_style(p, p, 'Data and Code Availability', force_bold=True)
            copy_run_style(doc.paragraphs[i + 1], doc.paragraphs[i + 1], data_avail_body, force_bold=False)
        else:
            copy_run_style(p, p, 'Data and Code Availability: ' + data_avail_body, force_bold=False)
        updated = True
        print(f'Updated Data and Code Availability at paragraph {i} in v4.docx')
        break
if not updated:
    ref_p = doc.paragraphs[-1]
    h = doc.add_paragraph()
    copy_run_style(ref_p, h, 'Data and Code Availability', force_bold=True)
    b = doc.add_paragraph()
    copy_run_style(ref_p, b, data_avail_body, force_bold=False)
    print('Appended Data and Code Availability section to v4.docx')
doc.save(doc_path)
readme = open('README.md', 'r', encoding='utf-8').read()
marker = '## Code Availability & GitHub Repository'
if marker in readme: readme = readme.split(marker)[0].rstrip()
readme_section = f'\n\n## Code Availability & GitHub Repository\n\n- **GitHub Repository:** [{repo_url}]({repo_url}) (commit `{commit_hash}`)\n- **License:** MIT (`LICENSE`)\n- **Reproducible Artifacts:**\n  - `results/config.json`: Complete hyperparameter and solver tolerance manifest\n  - `results/stage3_q1_results.json`: Aggregated $N = 30$ Monte Carlo benchmark results across all 8 modules\n  - `results/manuscript_tables.md`: Publication-ready Markdown tables synchronized with the manuscript\n  - `results/figures/Fig1.png`–`Fig6.png`: 300-DPI publication figures\n  - `tests/test_benchmark_integrity.py`: Mathematical invariance and budget-conservation unit tests (`pytest`)\n\n## Public Reference Datasets for External Calibration\n\nWhile the primary benchmark evaluates a controlled synthetic generative cohort ($N = 30$ replicates, $M = 2,000$ patients/replicate), each sensing modality maps directly to open-access clinical and physiological repositories for prospective hospital calibration:\n\n| Digital Twin Modality | Public Benchmark Dataset | Repository | Calibration Role |\n| :--- | :--- | :--- | :--- |\n| **12-Lead ECG ($y_t^{{\\text{{ECG}}}}$)** | [PTB-XL](https://physionet.org/content/ptb-xl/) / [PTB Diagnostic ECG](https://physionet.org/content/ptbdb/) | PhysioNet | Acute/subacute myocardial infarction & ST-T ischemia priors |\n| **Serial Troponin & Triage ($y_t^{{\\text{{trop}}}}$)** | [MIMIC-IV](https://physionet.org/content/mimiciv/) / [MIMIC-IV-ED](https://physionet.org/content/mimic-iv-ed/) | PhysioNet | Emergency chest-pain arrival rates & longitudinal hs-cTn trajectories |\n| **Wearable Physiology ($y_t^{{\\text{{wear}}}}$)** | [WESAD](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection) / [PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg+dalia) | UCI / PhysioNet | Continuous PPG, HRV, and motion-artifact noise baselines |\n| **Biomagnetic Sensor ($y_t^{{\\text{{MCG}}}}$)** | Open Multi-Channel MCG & OPM Cardiac Archives | PhysioNet / Zenodo | Cardiac dipole forward-model & sensor noise-floor verification |\n'
open('README.md', 'w', encoding='utf-8').write(readme.rstrip() + readme_section)
print('Updated README.md')
cff = f'cff-version: 1.2.0\nmessage: If you use this benchmark framework, code, or results, please cite it as below.\ntitle: Time-Constrained Fuzzy Digital Twin for Selective OPM-MCG Invocation in Resource-Constrained Cardiac Care - A Falsifiable Decision Framework\ntype: software\nlicense: MIT\nrepository-code: {repo_url}\nkeywords:\n  - digital twin\n  - magnetocardiography\n  - optically pumped magnetometers\n  - value of information\n  - optimal stopping\n  - fuzzy inference system\n  - cardiac triage\n'
open('CITATION.cff', 'w', encoding='utf-8').write(cff)
print('Created CITATION.cff')
