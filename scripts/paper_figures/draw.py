"""Original main figures for Beyond the Laffer Curve."""
import numpy as np
from scipy.optimize import linprog, brentq
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib import font_manager


def load(name):
    return _files[name]


N='#15385C'; B='#235A85'; TE='#006B63'; OR='#AE491D'; INK='#182D40'; GR='#465D70'
GRID='#D7E2EA'; MID='#95A9B6'; BG='#EAF0F5'; W=470
font=next(n for n in ['Arial','Liberation Sans','DejaVu Sans'] if n in {f.name for f in font_manager.fontManager.ttflist})
mpl.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.family':font,'font.size':9,'text.color':INK,
    'axes.labelsize':9,'axes.labelcolor':GR,'axes.linewidth':.6,'axes.edgecolor':MID,
    'axes.axisbelow':True,'xtick.labelsize':8.3,'ytick.labelsize':8.3,'xtick.major.size':0,'ytick.major.size':0,
    'xtick.major.pad':4,'ytick.major.pad':4,'xtick.color':GR,'ytick.color':GR,
    'lines.linewidth':1.7,'lines.solid_capstyle':'round','lines.markersize':4.3,'legend.frameon':False,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})

def start(h):
    global H,f
    H=h
    f=plt.figure(figsize=(W/72,H/72))
def text(x,y,s,sz=9,c=INK,ha='left',bold=False):
    f.text(x/W,1-y/H,s,fontsize=sz,color=c,ha=ha,va='center',fontweight='bold' if bold else 'normal')
def panel(x,title,sub='',y=10):
    text(x,y,title,10,N,bold=True)
    if sub: text(x,y+15,sub,8.6,GR)
def axes(x,w,t=43,b=32,grid=True):
    a=f.add_axes([x/W,b/H,w/W,1-(t+b)/H])
    if grid:a.grid(axis='y',color=GRID,lw=.55,zorder=0)
    return a
def zero(a):
    a.axhline(0,color='#738390',lw=.8,zorder=2.1)
def note(a,x,y,s,c=N,ha='center',sz=8.7,bold=True,**kw):
    a.text(x,y,s,fontsize=sz,color=c,ha=ha,va='center',weight='bold' if bold else 'normal',zorder=7,**kw)
def rule(x,y,x2,c=GRID,lw=.65):
    f.add_artist(Line2D([x/W,x2/W],[1-y/H]*2,transform=f.transFigure,lw=lw,c=c))
def rect(x,y,w,h,c):
    f.add_artist(Rectangle((x/W,1-(y+h)/H),w/W,h/H,transform=f.transFigure,fc=c,lw=0))
def sign(a,n=2):
    return f'{a:+.{n}f}'.replace('-','−')
def save(n):
    f.savefig(OUT/('fig'+n+'.pdf'),metadata={'CreationDate':None,'Creator':'draw.py'})
    plt.close(f)

def receipts():
    # The annual identity is in logs. Cumulation uses the manuscript's growth-adjusted weights.
    rows=load('jpube_phase1_attenuation')['analysis_1c_decomposition']['by_horizon_log_identity']
    x,tax,base,total=np.array([[r['h'],r['d_log_tau_pct'],r['d_log_Y_pct'],r['d_log_R_pct']] for r in rows]).T
    assert max(abs(tax+base-total))<.00021
    cum=np.cumsum(total*(.96*np.exp(.015))**x)
    z=load('econometric_audits')['direct_empirical_D_T']['afg_aug']
    h,v,lo,hi=np.array([[int(t),d['D_cum_pct_rev0'],*d['ci90_webb_cum']] for t,d in z.items()]).T
    assert max(abs(cum[h.astype(int)]-v))<.001
    cum[h.astype(int)]=v
    start(400)
    panel(3,'A   Annual revenue response','Log changes × 100')
    panel(244,'B   Cumulative revenue gain','Percent of baseline annual tax receipts')
    a=axes(22,201,58,235)
    d=axes(266,194,58,235)
    rect(22,37,7,7,'#58A69E');text(33,40.5,'Tax share',8.55,GR)
    rect(87,37,7,7,'#E09C71');text(98,40.5,'Output',8.55,GR)
    rule(139,40.5,153,N,1.65);text(158,40.5,'Receipts',8.55,GR)
    rect(266,37,12,7,'#C5DAE9');text(283,40.5,'90% pointwise interval',8.55,GR)
    a.bar(x,tax,color='#69ACA3',width=.69,lw=0)
    a.bar(x,base,color='#E09C71',width=.69,lw=0)
    a.plot(x,total,'o-',color=N,mec='white',mew=.55,ms=4.5,zorder=4)
    a.set(xlim=(-.65,10.65),ylim=(-2.03,2.03),yticks=[-2,-1,0,1,2])
    d.fill_between(h,lo,hi,fc='#D6E6F1',lw=0,zorder=1)
    d.plot(h,lo,c='#84A8C0',lw=.85)
    d.plot(h,hi,c='#84A8C0',lw=.85)
    d.plot(x,cum,color=N,zorder=4)
    d.plot(h,v,'o',c=N,ms=5,mec='white',mew=.7,zorder=5)
    note(d,1,4.3,sign(v[0])+'%')
    note(d,10,2.3,sign(v[-1])+'%',ha='right')
    d.set(xlim=(-.27,10.32),ylim=(-12,12),yticks=[-10,-5,0,5,10])
    for ax in [a,d]:
        zero(ax)
        ax.set(xticks=[0,2,4,6,8,10],xlabel='Years since implementation')
    from .historical import fixed_samples
    fixed_samples(cum)
    save('2')

def forecasts():
    """Re-express the three matched fits as a boundary plot, a survival count,
    and country classifications, all from saved estimates and probabilities."""
    z=load('jpube_final_foresight')
    source=z['part_a_foresight_timing']
    assert source['matched_sample_counts']['n_matched_obs']==384
    fits=z['part_b_structural_models_ABCD']
    specs=[
        ('No forecasts','implemented_baseline_matched','B_matched_1990_2014_base'),
        ('Pre-announcement','implemented_pre_ann_weo','C_preann_1990_2014_weo'),
        ('Pre-implementation','implemented_pre_impl_weo','C_matched_1990_2014_weo')]
    cols=[N,'#A14B19','#006B63']
    markers=['o','s','D']
    gdp=[]; cens=[]; p=[]; low=[]; high=[]
    for j,(title,key,fitkey) in enumerate(specs):
        v=fits[fitkey]
        r=source['timing_comparison_lps'][key]['gdp']['1']['beta']
        assert abs(v['empirical_inputs']['gdp_pc_h0_h1_h5_h10'][1]-r)<.0011
        gdp.append(r)
        peaks=v['laffer_peaks_pct']
        cens.append(peaks['T30_cens_pct'])
        assert (peaks['T30']==80)==(cens[-1]>50)
        c=v['country_classifications_T30_alpha80']
        d=c['by_country']
        if not j: iso=sorted(d,key=lambda i:-d[i]['p_param_T30'])
        assert len(iso)==16 and set(d)==set(iso)
        p.append(np.array([d[i]['p_param_T30'] for i in iso]))
        low.append(np.array([d[i]['p_boxK_T30'][0] for i in iso]))
        high.append(np.array([d[i]['p_boxK_T30'][1] for i in iso]))
        assert (p[-1]>=.8).sum()==c['parametric']['pos']
        assert (low[-1]>=.8).sum()==c['continuation_box_K']['pos']
        assert c['parametric']['neg']==c['continuation_box_K']['neg']==0
    p,low,high=map(np.array,(p,low,high))
    assert ((low>=.8)<=(p>=.8)).all()
    assert not np.any(high<=.2)
    print('Country order:',iso)
    print('Fit and continuation counts at 80%:',(p>=.8).sum(axis=1),(low>=.8).sum(axis=1))
    start(326)
    panel(3,'A   Output response and peak censoring','30-year peaks at the 80% grid limit (% of draws)')
    panel(244,'B   Sensitivity to the decision threshold','Countries classified as positive (out of 16)')
    a=axes(24,193,45,H-169,False)
    d=axes(266,194,45,H-169)
    a.set(xlim=(-.8,0),ylim=(0,70),xticks=[-.8,-.6,-.4,-.2,0],yticks=[0,10,20,30,40,50,60,70],
          xlabel='Year-one GDP per capita response (%)')
    a.axhspan(50,70,fc='#E8EEF4',lw=0,zorder=0)
    a.axhline(50,color='#708499',lw=.9,ls=(0,(3,2)))
    note(a,-.777,63.2,'Median at the grid limit',N,'left',8.55,True)
    for j,(xx,yy) in enumerate(zip(gdp,cens)):
        a.plot([xx,xx],[0,yy],c=cols[j],ls=':',lw=.85,zorder=1)
        a.plot([-.8,xx],[yy,yy],c=cols[j],ls=':',lw=.85,zorder=1)
        a.plot(xx,yy,markers[j],c=cols[j],ms=6.6,mec='white',mew=.7,zorder=4)
        note(a,xx+.035,yy+3.3 if j!=2 else yy+1.9,f'{yy:.1f}%',cols[j],ha='left',sz=8.9)
        note(a,xx,5.25,sign(xx),cols[j],sz=8.45,bbox=dict(fc='white',ec='none',pad=.6))
    d.set(xlim=(50,100),ylim=(0,16.7),xticks=[50,60,70,80,90,100],yticks=range(0,17,4),xlabel='Required posterior probability (%)')
    d.axvline(80,color=GR,lw=.95,ls=(0,(3,2)),zorder=3)
    for j,(row,c,mark,style) in enumerate(zip(p,cols,markers,['-',(0,(4.2,1.65)),(0,(1.1,1.1))])):
        # At the exact cut include all ties. Immediately above it the count falls.
        x=np.unique(np.r_[.5,row[row>.5],1.])
        y=(row[:,None]>=x).sum(axis=0)
        d.step(100*x,y,where='pre',lw=1.55,c=c,ls=style,zorder=4)
        n=(row>=.80).sum()
        d.plot(80,n,mark,ms=6.3,color=c,mec='white',mew=.7,zorder=6)
        # Separate adjacent labels when the counts differ by one.
        dy=2.04 if j==0 and (p[1]>=.8).sum()==n+1 else 1.27
        note(d,77.5,n-dy,str(n),c,'right',9.3,bbox=dict(fc='white',ec='none',pad=.5))
        xx=[45,170,314][j]
        f.add_artist(Line2D([xx/W,(xx+19)/W],[1-211/H]*2,color=c,lw=1.5,ls=style,transform=f.transFigure))
        f.add_artist(Line2D([(xx+9.5)/W],[1-211/H],color=c,marker=mark,ms=5.0,mec='white',mew=.5,transform=f.transFigure))
        text(xx+24,211,specs[j][0],8.9,c,bold=True)
    rule(3,224,467)
    text(3,238,'C   Positive classifications at the 80% probability threshold',10,N,bold=True)
    left=91;pitch=(467-left)/16
    for i,code in enumerate(iso):
        text(left+pitch*(i+.5),254,code,8.25,GR,'center',True)
    colors=['#E8EDF1','#C2B5D4','#543972']
    def symbol(x,y,v):
        color='white' if v==2 else '#4B3069'
        f.add_artist(Line2D([x/W],[1-y/H],color=color,mfc=color if v==2 else 'none',mec=color,mew=.9,marker='o',ms=3.8,transform=f.transFigure))
    for j,(title,_,_) in enumerate(specs):
        y=266+j*14
        text(3,y,title,8.65,INK)
        for i in range(16):
            val=int(p[j,i]>=.80)+int(low[j,i]>=.80)
            rect(left+pitch*i+.48,y-6.5,pitch-.96,13,colors[val])
            if val:
                symbol(left+pitch*(i+.5),y,val)
    for xx,j,label in [(28,2,'Fitted and alternative paths'),(202,1,'Fitted path only'),(329,0,'Neither (indeterminate)')]:
        rect(xx,307.9,16,10.5,colors[j])
        if j: symbol(xx+8,313,j)
        text(xx+20.5,313,label,8.7,INK)
    save('5')

def basis(t):
    # Same restricted cubic basis as _rcs_basis in jpube_final_global.py.
    z=np.asarray(t)
    p=lambda k:np.maximum(z-k,0.)**3
    return np.column_stack([np.ones_like(z),(z-25)/10,(p(15)-2*p(25)+p(35))/4000])
def splines():
    data=load('jpube_final_global')['by_outcome_lag1_common_sample']
    start(222)
    titles=['A   Relative to initial tax receipts','B   Relative to pre-reform GDP']
    desc=['Cumulative log change × 100','Cumulative change in levels (% of GDP)']
    for j,name in enumerate(['rev_normalized_log_pct','gdp_normalized_pct_Y0']):
        s=data[name]
        assert s['knots']==[15.,25.,35.] and s['spec_type']=='rcs'
        x,y,lo,hi,plo,phi=np.array([[r['tau_init_pct'],r['est'],*r['ci90_supt'],*r['ci90_pt']] for r in s['curve']]).T
        # Recover a spline consistent with the eight rounded fitted values, to within rounding.
        X=basis(x)
        A=np.column_stack([np.vstack((X,-X)),-np.ones(2*len(x))])
        result=linprog([0,0,0,1],A_ub=A,b_ub=np.r_[y,-y],bounds=[(None,None)]*4,method='highs')
        assert result.success and result.fun<.0005001
        co=result.x[:3]
        xx=np.linspace(10,45,351)
        yy=basis(xx)@co
        print(name,'max deviation at archived grid',max(abs(X@co-y)))
        panel(3+235*j,titles[j],desc[j])
        a=axes(25+235*j,197,51,51)
        for v,w,color in [(lo,hi,['#DEEBF4','#F7E6D9'][j]),(plo,phi,['#ADCDE0','#EDC09F'][j])]:
            a.fill_between(x,v,w,fc=color,lw=0,zorder=1)
        zero(a)
        a.plot(xx,yy,c=[N,OR][j],lw=1.85,zorder=3)
        a.plot(x,y,'o',mec='white',mew=.65,ms=4.3,c=[N,OR][j],zorder=4)
        a.set(xticks=x,xlim=(9,46),ylim=[(-22,34),(-4.3,6.6)][j],yticks=[[-20,-10,0,10,20,30],[-4,-2,0,2,4,6]][j],xlabel='Initial tax-to-GDP ratio (%)')
        text(25+j*235,39,f"Test of constancy,  p = {s['joint_nonlin_p_chi2']:.3f}",8.45,INK,'left',True)
    rect(39,207,12,7,'#ABC5D5');rect(51,207,12,7,'#E9B997');text(70,210.5,'90% pointwise interval',8.5,GR)
    rect(204,207,12,7,'#DEEBF4');rect(216,207,12,7,'#F7E6D9');text(235,210.5,'90% simultaneous interval over eight tax shares',8.5,GR)
    save('3')

def frontier():
    """Regularized persistent-box LP using the eleven pairs of published response estimates."""
    z=load('jpube_phase4_partial_id')['analysis_5a_partial_id_lp']
    # Reproduce the Phase IV bounds before the response vector was rounded.
    r,g=_responses
    t=np.arange(len(r))
    L=np.tril(np.ones((len(r),len(r))))
    T=np.tril(r[t[:,None]-t[None,:]])
    A=np.vstack([T,-T,-L])
    w=(.96*np.exp(.015))**t
    c=L.T@(w/w.sum())
    def solve(e):
        b=np.r_[e-g,e+g,np.zeros(len(t))]
        bounds=[]
        for s in (1,-1):
            fit=linprog(s*c,A_ub=A,b_ub=b,bounds=(-3,6),method='highs')
            assert fit.success
            bounds.append(s*fit.fun)
        return np.array(bounds)
    eps=np.linspace(0,1,401)
    bounds=np.array([solve(e) for e in eps])
    for row in z['classes_regularized_k']['persistent_box'][:6]:
        q=bounds[round(400*row['eps_pct_gdp'])]
        np.testing.assert_allclose(q,row['point_Kbar_id_set'],atol=.00051)
        np.testing.assert_allclose(1-.36*q[::-1],row['point_SFR10_tau36_set'],atol=.00053)
    print('Break-even limits at 0.10:',100/bounds[40,::-1])
    return eps,100/bounds[:,1],100/bounds[:,0]

def identification():
    eps,lo,hi=frontier()
    z=load('jpube_submission_audit')['part2_empirical_22dim_and_witnesses']['by_calibration']
    paths=z['target_90pct']['cr2_satt_supt']['by_eps']['eps_0.00']['inner_witnesses']
    assert paths['proves_sign_ambiguity_all_20_to_48pct']
    start(231)
    panel(3,'A   Sign at the estimated responses','Bound on direct effects (log points × 100)')
    panel(256,'B   Two feasible response paths','Ten-year marginal revenue score')
    a=axes(28,204,41,35,False)
    a.set(xlim=(20,48),ylim=(0,.5),xticks=[20,24,28,32,36,40,44,48],yticks=[0,.1,.2,.3,.4,.5],xlabel='Tax-to-GDP ratio (%)')
    cut=eps<=.5
    y=eps[cut]; l=lo[cut]; h=np.minimum(48,hi[cut])
    a.fill_betweenx(y,20,l,color='#B3DDD2',lw=0)
    a.fill_betweenx(y,l,h,color='#EBF0F5',lw=0)
    a.fill_betweenx(y,h,48,color='#F6CFB4',lw=0)
    a.plot(l,y,c=TE,lw=1.55)
    a.plot(hi[cut],y,c=OR,lw=1.55)
    note(a,40.5,.412,'Either sign',N,sz=9.6)
    note(a,24.1,.209,'Positive',TE,sz=9.15)
    note(a,44.3,.057,'Negative',OR,sz=9.0)
    a.axvline(36,c='#647888',ls=(0,(3,3)),lw=.8)
    a.hlines(.1,20,48,lw=.8,colors=GR,linestyles=(0,(3,3)))
    a.plot([lo[40],hi[40]],[.1,.1],c=N,lw=2.4)
    for v in [lo[40],hi[40]]:a.plot(v,.1,'o',mfc='white',mec=N,ms=4)
    a.plot(36,.1,'o',ms=4.6,mfc=N,mec='white',mew=.6,zorder=5)
    note(a,lo[40]-1.6,.062,f'{lo[40]:.1f}',N,sz=8.4)
    note(a,hi[40]+3.7,.137,f'{hi[40]:.1f}',N,sz=8.4)
    d=axes(282,178,41,35)
    d.set(xlim=(20,48),ylim=(-10.5,2.5),xticks=[20,24,28,32,36,40,44,48],yticks=[-10,-8,-6,-4,-2,0,2],xlabel='Tax-to-GDP ratio (%)')
    zero(d)
    d.axvline(36,c='#647888',ls=(0,(3,3)),lw=.8)
    for tag,c,style,m in [('min',TE,'-','o'),('max',OR,'--','s')]:
        witness=paths['witness_'+tag+'_Kbar']
        assert witness['verified_feasible_1e8']
        w=witness['Kbar']
        x=np.linspace(20,48,100)
        score=1-.36*w
        assert abs(score-witness['SFR_at_tau36'])<.0001
        d.plot(x,1-x*w/100,color=c,ls=style,lw=1.95,zorder=4)
        d.plot(36,score,m,color=c,mec='white',mew=.6,ms=5.5,zorder=5)
        note(d,37.5,score+.65,sign(score),c,ha='left',sz=9.25)
    note(d,20.55,1.84,'Zero output loss',TE,'left',8.5,False)
    note(d,20.55,-7.47,'High output loss',OR,'left',8.5,False)
    save('4')

def waterfall():
    z=load('jpube_final_welfare_and_checks')['priority4bc_budget_reconciliation_and_frontiers']['budget_balance_reconciliation']['afg_tax_total_imp']['10']
    val=lambda k:z[k]['est']
    tax=val('gross_tax_rev_D')
    cash=-val('induced_soc_transfers')
    interest=-val('induced_interest')
    net=val('net_F_soc_and_int')
    nt=val('nontax_revenue')
    exp=-val('non_social_prim_exp')
    bal=val('imf_overall_balance_FB')
    gap=val('diff_FB_minus_Fsocint')
    assert max(abs(tax+cash+interest-net),abs(net+nt+exp-bal),abs(bal-net-gap))<.001
    lo,hi=z['diff_FB_minus_Fsocint']['ci90_sync_webb']
    start(206)
    text(3,11,'Contributions through year 10 (% of pre-reform GDP)',9.4,N,bold=True)
    for xc,lbl,color in [(277,'Totals',N),(332,'Deductions',OR),(409,'Additions',TE)]:
        rect(xc,7.5,7,7,color)
        text(xc+11,11,lbl,8.3,GR)
    # Vertical connectors carry the running sum, while the three blue columns are levels.
    a=axes(23,435,25,38,False)
    a.set(xlim=(-.55,6.6),ylim=(-4.55,5.6),yticks=[-4,-2,0,2,4])
    a.set_xticks(range(7),['Gross tax\nreceipts','Cash\ntransfers','Interest\npayments','Partial net\nfinancing','Non-tax\nrevenue','Lower other\nspending','Overall\nbalance'])
    for t in [0,3,6]:
        a.get_xticklabels()[t].set_color(N)
        a.get_xticklabels()[t].set_weight('bold')
    zero(a)
    width=.62
    for i,(start_pt,step,c) in enumerate([(0,tax,N),(tax,cash,OR),(tax+cash,interest,OR),
                                          (0,net,N),(net,nt,OR),(net+nt,exp,TE),(0,bal,N)]):
        end=start_pt+step
        a.bar(i,step,bottom=start_pt,width=width,color=c,lw=0,zorder=3)
        if i<6:a.plot([i+width/2,i+1-width/2],[end,end],color=GR,lw=.85,zorder=4)
        if i in [1,5,6]:
            note(a,i,(start_pt+end)/2,sign(step),'white',sz=9.2)
        elif i in [2,3,4]:
            note(a,i,min(end,start_pt)-.53,sign(step),c,sz=9.2)
        else:
            note(a,i,end+.6,sign(step),c,sz=9.2)
    # The difference is a paired estimate from the same bootstrap draws.
    note(a,-.38,4.6,'Balance less partial net financing',N,'left',9.1)
    note(a,-.38,3.5,f'{sign(gap)} percentage points',TE,'left',10.5)
    note(a,-.38,2.46,f'90% interval   [{lo:.2f}, {hi:.2f}]',GR,'left',8.7,False)
    save('7')

def theory():
    z=load('theory_witness')['unit_area_memory_witness']
    tau=z['tau0'];h=np.arange(31)
    w=(z['beta']*np.exp(z['g0']))**h
    def kernel(rho):
        return z['impact']+z['total_delayed_drag']*(1-rho**h)
    def score(rho):
        return 1-tau/(1-tau)*np.cumsum(w*kernel(rho))/np.cumsum(w)
    start(243)
    panel(3,'A   Ten-year Laffer curves','Discounted receipts, indexed to 100 at 38%')
    panel(241,'B   Timing and the revenue sign','Adjustment persistence at a 38% tax share')
    a=axes(25,195,59,35)
    d=axes(270,190,59,35,False)
    a.set(xlim=(15,55),ylim=(58,117),xticks=[15,25,38,45,55],yticks=[60,70,80,90,100,110],xlabel='Tax-to-GDP ratio (%)')
    d.set(xlim=(-.5,30.5),ylim=(0,1),xticks=[0,5,10,15,20,25,30],yticks=[0,.25,.50,.75,1],xlabel='Evaluation horizon (years)')
    a.axvline(38,color=GR,ls=':',lw=.85)
    a.axhline(100,color=GR,ls=':',lw=.85)
    thresh=np.array([0 if score(0.)[k]>=0 else brentq(lambda q:score(q)[k],0,1) for k in h])
    d.fill_between(h,0,thresh,color='#F6D4BC',step='mid',lw=0)
    d.fill_between(h,thresh,1,color='#B6DCD4',step='mid',lw=0)
    d.axvspan(-.5,0,color='#B6DCD4',lw=0)
    d.fill_between([30,30.5],0,thresh[-1],color='#F6D4BC',lw=0)
    d.fill_between([30,30.5],thresh[-1],1,color='#B6DCD4',lw=0)
    d.step(h,thresh,where='mid',color=INK,lw=1.15)
    d.axvline(10,c=GR,ls=':',lw=1.0)
    for j,(pace,color,m,ls) in enumerate([('front',N,'o','-'),('back','#745188','s','--')]):
        rho=z['rho_'+pace]
        rate=np.linspace(.15,.55,4001)
        y=100*rate/tau*(((1-rate[:,None])/(1-tau))**kernel(rho)[:11] @ w[:11])/w[:11].sum()
        ix=np.argmax(y)
        assert abs(rate[ix]-z['tau_star_'+pace][z['horizons'].index(10)])<.0001
        assert abs(score(rho)[10]-z['sfr_'+pace][z['horizons'].index(10)])<1e-8
        a.plot(100*rate,y,color=color,lw=1.8,ls=ls)
        a.plot(100*rate[ix],y[ix],m,color=color,mew=.6,mec='white',ms=5.1,zorder=5)
        note(a,100*rate[ix]+j*4.8,y[ix]+4.1,f'{rate[ix]*100:.1f}%',color,sz=8.8)
        d.plot(10,rho,m,color=color,mec='white',mew=.75,ms=5.6,zorder=5)
        if j==0:
            note(d,11.4,rho,sign(score(rho)[10],3),color,'left',9.1)
        else:
            note(d,9.3,.949,sign(score(rho)[10],3),color,'right',8.6)
            d.plot([9.4,10],[.928,rho],lw=.65,c=color,zorder=3)
    for xx,lab,cc,st,mk in [(70,'Earlier adjustment (ρ = 0.25)',N,'-','o'),(260,'Later adjustment (ρ = 0.88)','#745188','--','s')]:
        f.add_artist(Line2D([xx/W,(xx+19)/W],[1-42/H]*2,color=cc,lw=1.45,ls=st,transform=f.transFigure))
        f.add_artist(Line2D([(xx+9.5)/W],[1-42/H],color=cc,marker=mk,ms=4.5,transform=f.transFigure))
        text(xx+24,42,lab,8.75,cc)
    note(d,2.55,.846,'Positive',TE,sz=8.6)
    note(d,22,.52,'Negative',OR,sz=9.4)
    assert abs(thresh[10]-.87742)<1e-5
    assert round(score(z['rho_back'])[11],3)==-.023
    print('Timing boundary, T=10:',thresh[10])
    save('1')

def welfare():
    """Main Figure 8. Program value and the resources available for financing."""
    from matplotlib.colors import to_rgb
    V='#69497F'
    def mix(c,k):
        return (1-k)*np.array(to_rgb('white'))+k*np.array(to_rgb(c))
    # The compact extract independently collects all 24 plotted frequencies.
    freq=_data['8']
    flows=load('jpube_final_welfare_and_checks')['priority4bc_budget_reconciliation_and_frontiers']['joint_uncertainty_welfare_frontiers']['afg_tax_total_imp']
    series=['gross_tax_rev_D','net_F_soc_and_int']
    early=[flows['1'][s] for s in series]
    cost=early[0]['cost_util_dedup_median']
    assert cost==early[1]['cost_util_dedup_median']
    start(232)
    panel(3,'A   Break-even financing through year one','Financing (% of pre-reform GDP)')
    panel(252,'B   Positive welfare contrasts','Share of joint reference draws (%)')
    a=axes(28,202,46,H-196,False)
    v=np.linspace(1,5,501)
    a.fill_between(v,cost/v,1.46,fc='#D6EBE5',lw=0)
    a.fill_between(v,0,cost/v,fc='#F9E8DB',lw=0)
    a.plot(v,cost/v,color=INK,lw=1.6)
    a.set(xlim=(1,5),ylim=(0,1.46),xticks=[1,2,3,4,5],yticks=[0,.25,.5,.75,1,1.25],xlabel='Program value per unit of funds')
    note(a,3.69,1.26,'Positive',TE,sz=9.4)
    note(a,1.26,.15,'Negative',OR,'left',9.1)
    for i,(r,c,lab,m) in enumerate(zip(early,[N,V],['Gross receipts','Partial net financing'],['o','s'])):
        flow=r['flow_pt'];cut=cost/flow
        assert abs(cut-r['v_star_joint_median'])<.0011
        a.axhline(flow,c=c,ls=['--','-.'][i],lw=1.)
        a.plot(cut,flow,m,c=c,mec='white',mew=.8,ms=6,zorder=5)
        note(a,4.92,flow+.074,lab,c,'right',8.25)
        note(a,cut+[.14,.03][i],flow+[.123,-.143][i],f'{cut:.2f}',c,sz=8.9)
    ks=['v_1.5','v_2.0','v_3.0','v_5.0']
    for j,m in enumerate(series):
        top=44+83*j
        text(252,top,['Gross receipts','Partial net financing'][j],9.2,[N,V][j],bold=True)
        for i,vv in enumerate(['1.5','2','3','5']):
            text(319+i*42,top+13,vv,8.5,GR,'center',True)
        text(252,top+13,'Value',8.5,GR,bold=True)
        for h,t in enumerate(['1','5','10']):
            y=top+28+h*18
            text(252,y,'Year '+t,8.55,INK)
            for k,keyname in enumerate(ks):
                p=flows[t][m]['P_pos_joint'][keyname]
                assert 0 <= p <= 1 and freq[t][m][k]==p
                x=319+k*42
                rect(x-20.5,y-8.4,41,16.8,mix(N,.045+.93*p))
                if k==1:
                    f.add_artist(Rectangle(((x-20.5)/W,1-(y+8.4)/H),41/W,16.8/H,
                                      fill=False,lw=.8,ec='#B55B25',transform=f.transFigure))
                text(x,y,f'{p*100:.2f}'.rstrip('0').rstrip('.'),8.45,'white' if p>.56 else INK,'center',True)
    text(252,212,'The outlined column fixes program value at 2.',8.55,GR)
    # Check all text against the page boundary before vector export.
    f.canvas.draw()
    renderer=f.canvas.get_renderer()
    for t in f.findobj(mpl.text.Text):
        if t.get_visible() and t.get_text():
            l,b,r,u=t.get_window_extent(renderer).extents
            assert min(l,b,f.bbox.width-r,f.bbox.height-u)>-1.6,('fig8',t.get_text(),l,b,r,u)
    # Preserve the accepted artwork's original PDF provenance and byte stream.
    f.savefig(OUT/'fig8.pdf',metadata={'CreationDate':None,'Creator':'supplement.py'})
    plt.close(f)


def render(files, plots, responses, output):
    """Render the main panels and initialize the shared plotting helpers."""
    global OUT, _files, _data, _responses
    OUT, _files, _data, _responses = output, files, plots, responses
    theory()
    receipts()
    splines()
    identification()
    forecasts()
    waterfall()
    welfare()
