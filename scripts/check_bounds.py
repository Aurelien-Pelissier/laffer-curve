"""Reproduce the self-financing grid, contraction diagnostics, and peak shifts."""
from pathlib import Path
import json,sys
import numpy as np
root=Path(sys.argv[1] if len(sys.argv)>1 else '.')
sys.path.insert(0,str(root/'src'))
from laffer_curve.theory import (check_public_capital_contraction,
    endogenous_public_capital_path, dynamic_envelope_sensitivity_bound,
    unit_area_memory_kernel)

def read(name):
    return json.loads((root/'results'/f'{name}.json').read_text('utf8'))

def calculate():
    budget=read('endogenous_budget')
    gamma=round(read('model_summaries')['causal_aug_primary']['param_summary']['gamma']['q50'],3)
    tau0=.36
    # theory.distortion_phi is unnormalized and works with tax fractions.
    # Normalize the loss kernel at tau0 to match simulation._np_phi_tilde.
    loss=np.asarray(read('primary_laffer_surfaces')['unit_kernels']['gdp_loss_q50'][:31])
    k=loss/(1+gamma*tau0)
    param=dict(inv0_share=round(budget['inv0_share_gdp'],4),delta_g=budget['delta_g'],
               eta_g=round(budget['eta_g_calibrated']['median'],3),kind='quadratic',gamma=gamma)
    grid=np.linspace(.05,.80,151)
    years=np.arange(31)
    pv=.96**years
    baseline=np.exp(.015*years)
    results={'parameters':param,'policies':{}}
    for phi in (0,.074,.25,.50,.75,1.):
        diag=check_public_capital_contraction(grid,tau0,k,phi_inv=phi,**param)
        revenues=np.stack([endogenous_public_capital_path(
            float(tau),tau0,k,phi_inv=phi,n_iter=40,**param)[1] for tau in grid])
        gap=.9*param['inv0_share']*baseline+phi*(revenues-tau0*baseline)
        feasible=np.flatnonzero((gap>=-1e-12).all(axis=1))
        assert np.all(np.diff(feasible)==1)
        peak=np.argmax(revenues@pv)
        assert peak in feasible
        diag.update(feasible_pct=(100*grid[feasible[[0,-1]]]).tolist(),peak_pct=100*grid[peak])
        if phi in (.074,.25,.50):
            diag['envelope']=dynamic_envelope_sensitivity_bound(tau0,k,phi_inv=phi,**param)
        results['policies'][str(phi)]=diag
    results['high_tilt']=dynamic_envelope_sensitivity_bound(.28,
        unit_area_memory_kernel(30,impact=.15,total_delayed_drag=3.20,rho=.86),
        phi_inv=.80,inv0_share=.015,delta_g=.02,eta_g=.22,kind='linear',gamma=0.)
    return results

if __name__=='__main__':
    print(json.dumps(calculate(), indent=2, default=lambda x:x.item()))

