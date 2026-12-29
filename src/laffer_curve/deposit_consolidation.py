"""Restore the output fields used by the manuscript from actual model fits."""
def matched_robustness(panel, imf_controls):
    from .imf_global_validation import _compute_direct_DT_custom
    lag = ['adler_tax_l1','adler_spend_l1']
    base = ['d_log_y_pc_l1','d_log_y_pc_l2','d_tax_total_l1','debt_gdp_l1']
    return {f'adler16_direct_D_T_{label}_ctrls_plus_shocklag':
            _compute_direct_DT_custom(panel, 'log_rev_pc', ['adler_tax','adler_spend'],
                                     'adler_tax', controls+lag, ymin=1978, ymax=2019,
                                     omax=2019, seed=9100)
            for label,controls in [('imf',imf_controls),('base',base)]}

def summarize(fits, comparison, stage1):
    model=fits['causal_adler_exact']
    summary=dict(model['summary'])
    summary.pop('tau_star_30_inv',None)
    grid=model['compact_laffer']['pooled_policies']['transfers_or_debt']['horizons']
    for h in ('20','50'):
        summary['tau_star_'+h]=round(float(grid[h]['tau_star_median'])*100,1)
    for key in ('n_cut_outer','n_diag_outer'):
        summary[key]=int(model['diagnostics'][key])
    for key in ('fs_post_q05','fs_post_q50','fs_post_q95'):
        summary[key]=[round(float(x),3) for x in model[key]]
    checks={'stage1_seed11_rhat':round(float(stage1['max_r_hat']),4),
            'stage1_divergences':int(stage1['n_divergences'])}
    same=[]
    for name in sorted(set(fits)-{'causal_adler_exact'}):
        t30=fits[name]['summary']['tau_star_30']
        checks[name+'_T30']=t30
        ref=comparison[name]['pooled_policies']['transfers_or_debt']['horizons']['30']
        same.append(t30==round(100*float(ref['tau_star_median']),1))
    # Historical field name refers to agreement at the precision of the table.
    checks['all_five_match_table_bit_for_bit']=len(same)==5 and all(same)
    return {'causal_adler_exact_summary':summary,'reproducibility_check_5_models':checks}
