"""Table S12. Compute pooled T=30 revenue peak mixtures from the saved draws."""
from pathlib import Path
import json, sys
import numpy as np
root = Path(sys.argv[1] if len(sys.argv)>1 else '.')
D = root / 'results'
sys.path.insert(0, str(root / 'src'))
from laffer_curve.fiscal_capacity import _simulate_unit_factor_kernels, _np_phi_tilde, TAU_REF

def mixture():
    countries=json.loads((D/'primary_laffer_surfaces.json').read_text('utf8'))['by_country']
    alpha=np.mean([v['alpha_k'] for v in countries.values()])
    w=np.array([alpha, 1., 1-alpha, 1-alpha])
    grid=np.linspace(.05,.80,151)
    disc=(.96*np.exp(.015))**np.arange(31)
    peaks=[]
    result={}
    for name in ('causal_aug_primary','causal_aug_markov','causal_base_afg','causal_unantic','causal_adler_exact','causal_us_rr'):
        primary=name=='causal_aug_primary'
        with np.load(D/'primary_posterior_draws.npz' if primary else D/'draws'/(name+'.npz')) as f:
            smp=dict(f)
        n=len(smp['gamma'])
        idx=np.random.default_rng(342).choice(n,1200,replace=False) if primary else np.arange(n)
        smp['gamma_imp']=smp['gamma_mem']=np.zeros((n,4))
        kt=_simulate_unit_factor_kernels(smp,idx,30,name!='causal_aug_markov')[0]/100 @ w
        gamma=smp['gamma'][idx]
        dp=_np_phi_tilde(grid,'quadratic',gamma)-_np_phi_tilde(np.array([TAU_REF]),'quadratic',gamma)
        rev=grid*sum(disc[t]*np.exp(np.clip(-dp*kt[:,t:t+1],-3.5,3.5)) for t in range(31))
        peaks.append(grid[rev.argmax(axis=1)])
        if len(peaks)>=5:
            sample=np.concatenate(peaks)
            result['core' if len(peaks)==5 else 'wide']=dict(n=len(sample),median_pct=np.median(sample)*100,
                    q05_pct=np.quantile(sample,.05)*100,q95_pct=np.quantile(sample,.95)*100,
                    cens_pct=100*np.mean(sample>=.79999))
    return result

if __name__=='__main__':
    print(json.dumps(mixture(),indent=2))
