"""Select plotting series for Figure 7 and the supplementary figures."""


def extract(files):
    theory = files["theory_witness"]["unit_area_memory_witness"]
    fo = files["jpube_final_foresight"]
    gl = files["jpube_final_global"]
    au = files["jpube_submission_audit"]
    at = files["jpube_phase1_attenuation"]
    we = files["jpube_final_welfare_and_checks"]
    pa = files["jpube_phase4_partial_id"]
    ec = files["econometric_audits"]
    fore=fo['part_a_foresight_timing']
    g=gl['by_outcome_lag1_common_sample']
    gd=g['gdp_normalized_pct_Y0']
    au2=au['part2_empirical_22dim_and_witnesses']['by_calibration']

    C=files['final_consolidation']['joint_tier3_dinkelbach']
    W=au2['target_90pct']['cr2_satt_supt']['by_eps']['eps_0.00']['inner_witnesses']
    assert W['proves_sign_ambiguity_all_20_to_48pct']
    assert W['witness_max_Kbar']['verified_feasible_1e8'] and W['witness_min_Kbar']['verified_feasible_1e8']
    for val in au2.values():
     for row in val.values():
      for eps in row['by_eps'].values():assert eps['inner_witnesses']['proves_sign_ambiguity_all_20_to_48pct']
    def tr(v,k='est',ci='ci90_webb'):return [v[k],*v[ci]]
    def spline(v):return dict(p=v['joint_nonlin_p_chi2'],points=[[z['tau_init_pct'],*tr(z,'est','ci90_supt')] for z in v['curve']])
    D={'S1':{k:[[z['beta'],z['se_dk']] for nm in ['dy_t_minus_6','dy_t_minus_5','dy_t_minus_4','cum_t7_to_t4'] for z in [ec['nonmechanical_pretrends'][k][nm]]] for k in ['tax_gdp','real_rev_pc']},
       'S2':{t:[tr(fore['forecast_adjustment_contrasts'][k]['gdp_diff'][t],'diff_A_minus_B','ci90_webb_diff') for k in ['impl_pre_ann_weo_minus_base','impl_pre_impl_weo_minus_base','impl_pre_impl_minus_pre_ann','unantic_u_weo_minus_base','prev_ann_a_pre_impl_minus_pre_ann']] for t in ['1','10']},
       'S3':[spline(gd),spline(g['gdp_normalized_pct_Y0_gr'])],
       'S4':{k:[C['per_model_T30_z0']['causal_aug_primary'][k],*[C['ensembles'][x]['by_country'][k]['bounds'] for x in ['core_exact_param_z0','core_exact_x_K_z0','wide_exact_x_K_z0']]] for k in C['per_model_T30_z0']['causal_aug_primary']},
       'S5':pa['analysis_5c_extrapolation_validation']['out_of_horizon_validation']['afg_full_1978_2014']['splits']['train_h0_5_eval_h6_10']['eval_detail'],
       'S6':{nm:[100*v['by_target']['target_90pct'][nm]['joint_22dim_box_coverage'] for v in au['part1_mc_22dim_small_cluster'].values()] for nm in ['webb_supt','cr2_wild_supt','cr2_satt_supt','cr2_bonf']},
       'S7':[[z['gdp_avg_h1_4_pct'],z['gdp_avg_h1_4_se_cl']] for key,z in files['jpube_phase3_identification']['analysis_4_vat_waterfall']['waterfall_steps'].items() if key.startswith(('step1_','step2_','step3_','step4_','step5_','step6_','benchmark_afg_core15'))],
       'S8':[[[z['h'],*tr(z,'diff_adj_minus_ord_log_pp','ci90_diff_webb')] for z in v['by_horizon']] for key,v in files['jpube_phase5_welfare']['analysis_7c_inkind_direct_test'].items() if key.endswith('joint_spend')],
       '7':{t:{flow:[v[flow]['P_pos_joint'][key] for key in ['v_1.5','v_2.0','v_3.0','v_5.0']] for flow in ['gross_tax_rev_D','net_F_soc_and_int']} for t,v in we['priority4bc_budget_reconciliation_and_frontiers']['joint_uncertainty_welfare_frontiers']['afg_tax_total_imp'].items() if t in ['1','5','10']}}
    assert len(D)==9
    assert all(len(values)==7 for values in D['S6'].values())
    assert list(D['S2'])==['1','10'] and list(D['7'])==['1','5','10']
    assert spline(gd)==D['S3'][0] and len(D['S7'])==7
    assert len(D['S4'])==16 and len(D['S8'])==2
    assert [r['h'] for r in D['S5']]==list(range(6,11))
    assert [r[0] for r in D['S3'][0]['points']]==list(range(10,46,5))
    return D
