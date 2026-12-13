import argparse, json, math, os

def fmt(v, d=2):
    if isinstance(v, list) and len(v) == 4:
        m, s = v[0], v[1]
        if m is None or (isinstance(m, float) and math.isnan(m)):
            return '--'
        return f'{m:.{d}f} +/- {s:.{d}f}'
    if isinstance(v, float):
        return '--' if math.isnan(v) else f'{v:.{d}f}'
    return str(v)

DEC = {'recall': 3, 'missed': 3, 'netben': 2, 'netben_cost': 2, 'netben_disc': 2, 'tti_med': 1, 'tti_mean': 1, 'ttd_med': 1, 'ttd_mean': 1, 'inv_rate': 3, 'raw_rate': 3, 'lambda': 4, 'brier': 4, 'ece': 4, 'auroc': 3, 'auprc': 3, 'wait_mean': 1, 'wait_p95': 1, 'renege': 3, 'util': 3, 'mean': 2, 'sd': 2, 'cohens_dz': 2, 'p_holm': 4, 'p_holm_ttest': 4, 'p_holm_wilcoxon': 4, 'ci95_low': 2, 'ci95_high': 2, 'n_pairs': 0}

def md_table(title, rows_dict, cols=None):
    if not rows_dict:
        return ''
    first = next(iter(rows_dict.values()))
    if not isinstance(first, dict):
        return ''
    if cols is None:
        cols = [k for k, v in first.items() if not isinstance(v, list) or len(v) == 4]
    out = [f'## {title}\n', '| Policy / Setting | ' + ' | '.join(cols) + ' |', '| --- | ' + ' | '.join(['---:'] * len(cols)) + ' |']
    for rk, rv in rows_dict.items():
        if rk.startswith('_'):
            continue
        vals = [fmt(rv.get(c, '--'), DEC.get(c, 2)) for c in cols]
        out.append(f'| {rk} | ' + ' | '.join(vals) + ' |')
    return '\n'.join(out) + '\n\n'

def main(path='results/stage3_q1_results.json', output_path=None):
    d = json.load(open(path, 'r', encoding='utf-8'))
    md = [f'# Benchmark Manuscript Tables (N = {d.get("n_reps", 30)} Replicates)\n\n']
    for mode in ['standard', 'rule_in_only']:
        md.append(md_table(f'module1_main [{mode}]', d['module1_main'][mode]['policies']))
        for metric in ['netben', 'netben_cost', 'netben_disc']:
            md.append(md_table(f'module1_paired_{metric} [{mode}]', d['module1_main'][mode]['paired_tests'][metric], ['n_pairs', 'mean', 'sd', 'ci95_low', 'ci95_high', 'cohens_dz', 'p_holm_ttest', 'p_holm_wilcoxon']))
    md.append(md_table('module1_calibration', d['module1_calibration']))
    for pol_ab, ab_dict in d['module3_ablations'].items(): md.append(md_table(f'module3_ablations [{pol_ab}]', ab_dict))
    for gkey in ['module6_budget_sweep', 'module6_prevalence_sweep', 'module4_se_sp_grid', 'module5_isf_grid', 'module8_cost_sweep']:
        for subk, subv in d[gkey].items():
            md.append(md_table(f'{gkey} [{subk}]', subv))
    for pol, loads in d['module7_queue'].items():
        flat = {
            f'N={ld}/day | {hrs}h/day | {em} | {qm}': vals
            for ld, hours_dict in loads.items()
            for hrs, ems in hours_dict.items()
            for em, qms in ems.items()
            for qm, vals in qms.items()
        }
        md.append(md_table(f'module7_queue [{pol}]', flat))
    txt = ''.join(md)
    if output_path is None:
        if os.path.basename(path) == 'stage3_q1_results.json':
            output_path = os.path.join(os.path.dirname(path) or '.', 'manuscript_tables.md')
        else:
            stem, _ = os.path.splitext(path)
            output_path = stem + '_tables.md'
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    open(output_path, 'w', encoding='utf-8').write(txt)
    for sec in ['module1_main [standard]', 'module1_main [rule_in_only]', 'module1_calibration', 'module3_ablations', 'module8_cost_sweep [0.0020]', 'module8_cost_sweep [0.0500]']:
        idx = txt.find(f'## {sec}')
        print(txt[idx:txt.find('\n## ', idx + 4)])

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate manuscript tables from benchmark JSON.')
    parser.add_argument('input', nargs='?', default='results/stage3_q1_results.json')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    main(args.input, args.output)
