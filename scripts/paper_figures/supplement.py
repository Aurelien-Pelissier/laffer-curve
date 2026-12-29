"""Supplementary vector figures S1 through S8."""
import numpy as np
from . import draw as g
from .draw import (W,start,axes,rule,rect,zero,text,note,sign,panel,load,
                  N,TE,OR,INK,GR,B,GRID,MID,BG,Line2D,plt,mpl,basis,linprog)
from matplotlib.colors import to_rgb
from decimal import Decimal, ROUND_HALF_UP
V='#69497F';SG='#467498';PEACH='#F8E0CD'; MINT='#C5E6DB'; LAV='#E8DFEF'; LT='#EFF3F6'
def num(x,k=2):
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-k),rounding=ROUND_HALF_UP)).replace('-','−')
def sign(x,k=2):
    return ('+' if x>=0 else '')+num(x,k)
def mix(c,k,base='white'):
    return (1-k)*np.array(to_rgb(base))+k*np.array(to_rgb(c))
def axis(x,w,y,y2,grid=True):
    return axes(x,w,y,g.H-y2,grid)
def key(x,y,lab,c=N,m='o',style='-',size=8.55,wide=17,op=False):
    if style=='box':rect(x,y-3.7,wide,7.4,c)
    else:
        if style:
            g.f.add_artist(Line2D([x/W,(x+wide)/W],[1-y/g.H]*2,c=c,ls=style,lw=1.55,transform=g.f.transFigure))
        if m:
            g.f.add_artist(Line2D([(x+wide/2)/W],[1-y/g.H],marker=m,ms=4.7,ls='none',mfc='white' if op else c,mec=c if op else 'white',mew=.85 if op else .55,transform=g.f.transFigure))
    text(x+wide+5,y,lab,size,INK)
def finish(n):
    # Check all text against the page boundary before vector export.
    g.f.canvas.draw()
    renderer=g.f.canvas.get_renderer()
    for t in g.f.findobj(mpl.text.Text):
        if t.get_visible() and t.get_text():
            l,b,r,u=t.get_window_extent(renderer).extents
            assert min(l,b,g.f.bbox.width-r,g.f.bbox.height-u)>-1.6,(n,t.get_text(),l,b,r,u)
    g.f.savefig(OUT/('figS'+str(n)+'.pdf'),metadata={'CreationDate':None,'Creator':'supplement.py'})
    plt.close(g.f)
def pre():
    # Annual changes telescope on the common sample. Use the separate cumulative
    # regression for uncertainty, as the lagged outcomes share observations.
    start(209)
    for j,rows in enumerate(data['S1'].values()):
        vals,se=np.array(rows).T
        assert abs(vals[:-1].sum()-vals[-1])<1e-7
        y=vals.cumsum()
        color=N if j==0 else TE
        panel(3+235*j,['A   Tax-to-GDP ratio','B   Real receipts per capita'][j],['Percentage points','Percent'][j])
        a=axis(28+j*235,195,41,150)
        lim=[.8,2][j]
        a.set(xlim=(-.64,3.82),ylim=(-1.02*lim,.37*lim),yticks=[-.8,-.6,-.4,-.2,0,.2])
        if j: a.set_yticks([-2,-1.5,-1,-.5,0,.5])
        a.set_xticks([0,1,2,3.26],['Year −6','Year −5','Year −4','Total'])
        zero(a)
        for k in range(3):
            bot=0 if not k else y[k-1]
            c=TE if vals[k]>0 else OR
            a.bar(k,vals[k],bottom=bot,color=c,width=.68,lw=0,zorder=3)
            a.plot([k+.34,k+(.66 if k!=2 else .92)],[y[k]]*2,lw=.8,c=GR)
            note(a,k,bot+vals[k]/2 if k else y[0]+.094*lim,sign(vals[k]),'white' if k else c,sz=8.4)
        a.bar(3.26,vals[-1],width=.68,color=N,lw=0,zorder=3)
        note(a,3.26,.11*lim,sign(vals[-1]),N,sz=9.3)
        # The separate intervals below refer to increments, not to the running level.
        for k,v in enumerate(vals):
            xx=28+235*j+(a.get_xticks()[k]+.64)*195/4.46
            text(xx,185,num(v+1.645*se[k]),8.3,GR,'center')
            text(xx,198,num(v-1.645*se[k]),8.3,GR,'center')
        rule(26+235*j,176,223+235*j)
    text(235,169,'90% intervals for annual changes and the three-year total',8.6,N,'center',True)
    for x in [2,237]:
        text(x,185,'High',8.25,GR)
        text(x,198,'Low',8.25,GR)
    finish(1)

def diffs():
    z=load('jpube_final_foresight')['part_a_foresight_timing']
    levels=z['timing_comparison_lps']
    diff=z['forecast_adjustment_contrasts']
    groups=[('All reforms','implemented_baseline_matched','implemented_pre_ann_weo','implemented_pre_impl_weo'),
            ('Announced','previously_announced_a_baseline','previously_announced_a_pre_ann_weo','previously_announced_a_pre_impl_weo'),
            ('Unanticipated','unanticipated_u_baseline_matched',None,'unanticipated_u_plus_weo')]
    start(329)
    titles=['A   Output after one year','B   Receipts through year one']
    for j in range(2):
        panel(3+235*j,titles[j],['Real GDP per capita (%)','Percent of baseline annual tax receipts'][j])
        a=axis(69+j*235,150,43,115,False)
        a.set_yticks([2,1,0],[q[0] for q in groups])
        a.set(ylim=(-.48,2.48),xlim=[(-1,0),(.94,2.73)][j],xticks=[[-1,-.75,-.5,-.25,0],[1,1.5,2,2.5]][j])
        a.grid(axis='x',lw=.6,c=GRID)
        for i,(title,*ks) in enumerate(groups):
            xs=[levels[k]['gdp']['1']['beta'] if j==0 else levels[k]['D_T']['1']['est'] for k in ks if k]
            a.plot([min(xs),max(xs)],[2-i]*2,color=MID,lw=1.65)
            for kk,c,m in zip(ks,[N,OR,TE],['o','s','D']):
                if not kk:continue
                x=levels[kk]['gdp']['1']['beta'] if j==0 else levels[kk]['D_T']['1']['est']
                a.plot(x,2-i,m,ms=5.9,mec='white',mew=.65,color=c,zorder=4)
                note(a,x,2-i+.326,num(x),c,sz=8.05)
    for x,lab,c,m in [(43,'No forecasts',N,'o'),(166,'Pre-announcement',OR,'s'),(316,'Pre-implementation',TE,'D')]:
        key(x,139,lab,c,m,None,8.7,10)
    rule(3,151,466)
    panel(3,'C   Difference in GDP responses between forecast specifications',y=163)
    keys=['impl_pre_ann_weo_minus_base','impl_pre_impl_weo_minus_base','impl_pre_impl_minus_pre_ann','prev_ann_a_pre_impl_minus_pre_ann','unantic_u_weo_minus_base']
    labels=['Pre-announcement vs. none','Pre-implementation vs. none','Pre-impl. vs. pre-ann.','Pre-impl. vs. pre-ann.','Pre-implementation vs. none']
    for xx,s in [(3,'Reforms'),(70,'Forecast controls')]:text(xx,180,s,8.3,GR,bold=True)
    for i,hh in enumerate(['1','5','10']):text(235+92*i,180,'Year '+hh,8.5,N,'center',True)
    for k,name in enumerate(keys):
        y=199+k*24
        if k in [0,3,4]:text(3,y,{0:'All',3:'Announced',4:'Unanticipated'}[k],8.5,INK,bold=True)
        if k in [0,3,4]:rule(3,y-12,465)
        text(70,y,labels[k],8.15,GR)
        for j,h in enumerate(['1','5','10']):
            r=diff[name]['gdp_diff'][h]
            p=r['diff_A_minus_B'];l,u=r['ci90_webb_diff']
            assert abs(r['est_A']-r['est_B']-p)<.0011
            x=235+92*j
            rect(x-45,y-11.1,90,22.2,MINT if l>0 else LT)
            text(x,y-4.7,sign(p),8.75,TE if l>0 else N,'center',True)
            text(x,y+5.2,'['+num(l)+', '+num(u)+']',7.85,GR,'center')
    key(3,318,'90% interval strictly above zero',MINT,'','box')
    text(465,318,'Percentage points, with paired 90% intervals',8.45,GR,'right')
    finish(2)

def weights():
    z=load('jpube_final_global')['by_outcome_lag1_common_sample']
    start(228)
    panel(3,'A   Cumulative receipts through year ten','Percent of pre-reform GDP')
    panel(244,'B   Effect of changing the weights','Growth-adjusted less discount only (pp)')
    a=axis(24,198,54,190)
    d=axis(271,188,54,190)
    preds=[]; anchors=[]
    for j,series in enumerate(['gdp_normalized_pct_Y0','gdp_normalized_pct_Y0_gr']):
        r=z[series]
        assert r['knots']==[15.,25.,35.] and r['spec_type']=='rcs'
        x,y,lo,hi=np.array(data['S3'][j]['points']).T
        X=basis(x)
        A=np.column_stack([np.vstack([X,-X]),-np.ones(2*len(x))])
        sol=linprog([0,0,0,1],A_ub=A,b_ub=np.r_[y,-y],bounds=[(None,None)]*4,method='highs')
        assert sol.success and sol.fun<.000501
        xx=np.linspace(10,45,351);pred=basis(xx)@sol.x[:3]
        preds.append(pred);anchors.append(y)
        # Draw the slightly wider envelope first, then the discount-only band.
        c=[N,OR][j];ms=['o','s'][j];ls=['-','--'][j]
        a.fill_between(x,lo,hi,fc=['#D7E6F0','#F6DDC9'][j],lw=0,zorder=2-j)
        a.plot(xx,pred,c=c,ls=ls,lw=1.65,zorder=5-j)
        a.plot(x,y,ms,color=c,mew=.7,ms=[4,5.5][j],mec=['white',OR][j],mfc=[N,'white'][j],zorder=7-j)
    key(17,39,'Discount only',N)
    key(118,39,'Growth-adjusted',OR,'s','--',op=True)
    gap=anchors[1]-anchors[0]
    assert np.all(np.isfinite(gap)) and min(gap)>-.046 and max(gap)<.259
    d.fill_between(xx,0,preds[1]-preds[0],fc=PEACH,lw=0)
    d.plot(xx,preds[1]-preds[0],c=OR,lw=1.65)
    d.plot(x,gap,'o',c=OR,mec='white',mew=.7,ms=5.1,zorder=4)
    d.set(ylim=(-.046,.259),yticks=[0,.05,.10,.15,.20,.25])
    note(d,11.5,.223,sign(gap[0],3),OR,'left',8.7)
    note(d,43.8,.109,sign(gap[-1],3),OR,'right',8.6)
    a.set(ylim=(-4.4,6.65),yticks=[-4,-2,0,2,4,6])
    for ax in [a,d]:
        zero(ax);ax.set(xticks=x,xlim=(9,46),xlabel='Initial tax-to-GDP ratio (%)')
    text(250,39,'Difference in fitted values at each tax share',8.45,GR)
    finish(3)

def countries():
    z=data['S4']
    order=sorted(z,key=lambda i:-z[i][0])
    bounds=np.array([[[v[0],v[0]],*v[1:]] for v in [z[k] for k in order]])
    assert np.all(bounds[:,:,1]>=bounds[:,:,0])
    # Primary probabilities have four decimals; archived ranges have three.
    assert np.max(np.diff(bounds[:,:,0],axis=1))<.00051
    assert np.min(np.diff(bounds[:,:,1],axis=1))>-.00051
    lower,upper=bounds[:,:,0],bounds[:,:,1]
    confidence=np.maximum(lower,1-upper)
    print('Gains:',(lower>=.8).sum(axis=0))
    print('Losses:',(upper<=.2).sum(axis=0))
    start(301)
    panel(3,'A   Countries classified by sign','Positive or negative, out of 16')
    panel(193,'B   Probability of positive marginal revenue','Posterior probability or range (%)')
    a=axis(22,149,46,164)
    a.set(xlim=(50,100),ylim=(-.35,16.6),yticks=[0,4,8,12,16],xticks=[50,60,70,80,90,100],xlabel='Required probability (%)')
    a.axvline(80,lw=.9,c=GR,ls=(0,(3,2)))
    styles=[(N,'o','-'),(OR,'s','--'),(TE,'D','-.'),(V,'^',':')]
    for j,(col,m,sty) in enumerate(styles):
        r=confidence[:,j]
        x=np.unique(np.r_[.5,r[r>.5],1.])
        y=(r[:,None]>=x).sum(axis=0)
        a.step(x*100,y,where='pre',c=col,lw=1.55,ls=sty,zorder=3+j)
        n=sum(r>=.8)
        a.plot(80,n,m,c=col,ms=5.4,mec='white',mew=.6,zorder=8,clip_on=False)
        key(6,207+j*15,['Primary model','Core models','Core + alternative paths','Wider + alternative paths'][j],col,m,sty,8.35,15)
        text(170,207+j*15,str(n),9,col,'right',True)
    text(170,194,'At 80%',8.2,GR,'right')
    xs=[239,291,359,431];widths=[38,64,68,72]
    for xx,label in zip(xs,['Primary','Core','Core + paths','Wider + paths']):
        text(xx,44,label,8.25,N,'center',True)
    rule(191,52,467)
    for i,k in enumerate(order):
        y=60+i*13.25
        text(193,y,k,8.45,INK,bold=True)
        for j,(xx,wd) in enumerate(zip(xs,widths)):
            lo,hi=100*bounds[i,j]
            status=1 if lo>=80 else -1 if hi<=20 else 0
            rect(xx-wd/2+.4,y-6.2,wd-.8,12.4,{1:MINT,-1:PEACH,0:LT}[status])
            val=f'{lo:.2f}' if not j else f'{lo:.1f}–{hi:.1f}'
            text(xx,y,val,8.55,{1:TE,-1:OR,0:GR}[status],'center',bool(status))
    rule(3,270,467)
    text(3,285,'At the 80% threshold',8.7,N,bold=True)
    for x,s,c in [(136,'Positive',MINT),(233,'Negative',PEACH),(328,'Indeterminate',LT)]:key(x,285,s,c,'','box')
    finish(4)

def holdout():
    z=load('jpube_phase4_partial_id')['analysis_5c_extrapolation_validation']['out_of_horizon_validation']
    names=['afg_full_1978_2014','adler_exact_oecd16','afg_early_1978_1998','afg_late_1999_2014']
    samples=[z[name]['splits']['train_h0_5_eval_h6_10'] for name in names]
    assert samples[0]['eval_detail']==data['S5']
    def arrays(s):return np.array([[q[k] for q in s['eval_detail']] for k in ['h','obs_loss_pct','obs_se','pred_memory','box_lo','box_hi']])
    h,y,se,mem,lo,hi=arrays(samples[0])
    start(320)
    panel(3,'A   Extrapolation from years 0–5','GDP loss (%)')
    panel(244,'B   Sampling uncertainty in years 6–10','GDP loss (%)')
    a=axis(25,194,58,170)
    b=axis(270,191,58,170)
    key(16,40,'Empirical estimate',N)
    key(137,40,'Model forecast',OR,'s','--',op=True)
    key(245,40,'Allowed paths','#A4D6C9','','box')
    key(351,40,'90% interval','#D9E4F1','','box')
    emp=np.array(z[names[0]]['empirical_gdp_loss_h0_10'])
    assert np.allclose(emp[6:],y,atol=.001)
    h2=np.r_[5,h]
    a.fill_between(h2,np.r_[emp[5],lo],np.r_[emp[5],hi],fc='#A4D6C9',lw=0)
    a.plot(np.arange(11),emp,'o-',color=N,ms=4.6,mec='white',mew=.55,lw=1.55,zorder=4)
    a.plot(h,mem,'s--',mfc='white',color=OR,lw=1.55,ms=4.2,zorder=5)
    a.axvline(5.5,c=GR,lw=.8,ls=':')
    note(a,2.35,1.80,'Used in fit',GR,sz=8.3)
    note(a,8,1.92,'Held out',N,sz=8.3)
    a.set(xticks=range(0,11,2),xlim=(-.35,10.35),ylim=(0,2.05),yticks=[0,.5,1,1.5,2],xlabel='Years since implementation')
    b.fill_between(h,y-1.645*se,y+1.645*se,fc='#D9E4F1',lw=0)
    b.fill_between(h,lo,hi,fc='#A4D6C9',lw=0,zorder=2)
    for line in [lo,hi]:b.plot(h,line,color=TE,lw=.85)
    b.plot(h,y,'o-',color=N,ms=4.9,mec='white',mew=.55,lw=1.65,zorder=4)
    zero(b);b.set(xlim=(5.82,10.18),xticks=h,ylim=(-1.03,3.55),yticks=[-1,0,1,2,3],xlabel='Years since implementation')
    rule(3,207,467)
    text(3,219,'C   Position of the held-out estimate relative to the allowed range',9.7,N,bold=True)
    for x,s in [(3,'Estimation sample'),*[(152+i*47,'Year '+str(i+6)) for i in range(5)],(380,'Inside'),(439,'Overlap')]:
        text(x,235,s,8.4,GR,'left' if x==3 else 'center',True)
    for i,s in enumerate(samples):
        h,y,se,mem,lo,hi=arrays(s)
        inside=(y>=lo)&(y<=hi)
        overlap=(y+1.645*se>=lo)&(y-1.645*se<=hi)
        assert inside.mean()==s['box_point_coverage'] and overlap.mean()==s['box_ci90_intersection_coverage']
        yp=249+15*i
        text(3,yp,['AFG, 1978–2014','IMF, OECD-16','AFG, 1978–1998','AFG, 1999–2014'][i],8.65,INK)
        for j,ok in enumerate(inside):
            x=152+j*47
            bg,c,lab=(MINT,TE,'Inside') if ok else ((PEACH,OR,'Above') if y[j]>hi[j] else (LAV,V,'Below'))
            rect(x-23,yp-6.85,46,13.7,bg)
            text(x,yp,lab+('' if overlap[j] else '*'),8.5,c,'center',True)
        for xx,w in [(380,inside),(439,overlap)]:
            text(xx,yp,f'{w.sum()} / 5',9,N,'center',True)
    text(3,311,'* The empirical 90% interval also lies outside the allowed range.',8.4,GR)
    finish(5)

def coverage():
    z=load('jpube_submission_audit')['part1_mc_22dim_small_cluster']
    start(212)
    text(3,11,'Joint coverage across seven simulation designs',10,N,bold=True)
    text(467,11,'500 replications per design',8.6,GR,'right')
    xx=[3,44,88]
    for x,label in zip([14,55,102],['G','Pass-through','Score']):text(x,49,label,8.15,GR,'center',True)
    methods=['webb_supt','cr2_wild_supt','cr2_satt_supt','cr2_bonf']
    for j,target in enumerate([90,95]):
        x0=124+175*j
        text(x0+83.5,31,f'{target}% target',9.4,N,'center',True)
        rule(x0,39,x0+167,MID)
        for k,label in enumerate(['Webb','Wild','Satt.','Bonf.']):
            text(x0+20.875+k*41.75,49,label,8.55,GR,'center',True)
    designs=list(z.values())
    for t,ii in enumerate([3,0,4,2,1,5,6]):
        v=designs[ii];cfg=v['config'];assert v['n_mc']==500
        y=66+t*17
        for x,s in zip([14,55,102],[str(cfg['G']),num(cfg['pass_through']),sign(v['SFR_true'])]):
            text(x,y,s,8.6,INK,'center')
        if t in [0,3,5]:rule(3,y-8.5,120,MID,.6)
        for j,target in enumerate([90,95]):
            for k,method in enumerate(methods):
                pct=100*v['by_target'][f'target_{target}pct'][method]['joint_22dim_box_coverage']
                if not j:assert abs(data['S6'][method][ii]-pct)<.0001
                dev=pct-target
                bg=mix(OR if dev<0 else TE,min(1.,.075+abs(dev)*.077))
                c='white' if abs(dev)>7.4 else INK
                x=124+175*j+20.875+k*41.75
                rect(x-20.25,y-7.9,40.5,15.8,bg)
                text(x,y,num(pct,1),8.9,c,'center',True)
    text(3,194,'Coverage minus target (percentage points)',8.65,N,bold=True)
    for i,val in enumerate([-12,-8,-4,0,4,8]):
        x=212+41.3*i
        rect(x,187,40.5,14.5,mix(OR if val<0 else TE,min(1,.075+abs(val)*.077)))
        text(x+20.25,194,sign(val,0) if val else '0',8.5,INK if abs(val)<8 else 'white','center',True)
    finish(6)

def vat():
    # The left and right coefficients have different estimands. Preserve
    # individual pointwise intervals and avoid connecting estimates across units.
    z=load('jpube_phase3_identification')['analysis_4_vat_waterfall']
    r=z['waterfall_steps']
    keys=['step1_','step2_','step3_','step4_','step5_','step6_','benchmark_afg_core15']
    series=[next(v for k,v in r.items() if k.startswith(lead)) for lead in keys]
    base=z['vat_taxable_base_stats']
    overlap=z['consolidation_overlap_core15']
    start(245)
    panel(3,'A   One-point change in the VAT rate','Average GDP response in years 1–4 (%)')
    panel(246,'B   Ex ante yield of 1% of GDP','Average GDP response in years 1–4 (%)')
    for j,rows in enumerate([series[:4],series[4:]]):
        left=3+243*j
        a=axis(left+101,121,46,143,False)
        labs=[['53 economies','15 in common','1978–2014','Increases only'],['All VAT changes','VAT increases','AFG indirect tax']][j]
        a.set(xlim=[(-2.3,.97),(-7.35,3.35)][j],xticks=[[-2,-1,0],[-6,-4,-2,0,2]][j],ylim=(-.55,len(rows)-.45),yticks=[])
        a.axvline(0,c=GR,lw=.7)
        a.grid(axis='x',c=GRID,lw=.55)
        text(left,38,'Specification',8.2,GR,bold=True)
        text(left+84,38,'Events',8.2,GR,'center',True)
        for i,v in enumerate(rows):
            h=len(rows)-i-1
            cy=46+97*(i+.55)/(len(rows)+.1)
            text(left,cy,labs[i],8.2,INK)
            text(left+84,cy,str(v['n_nonzero_shocks']),8.8,GR,'center',True)
            val=v['gdp_avg_h1_4_pct']; delta=1.645*v['gdp_avg_h1_4_se_cl']
            c=OR if j and i==2 else N
            a.plot([val-delta,val+delta],[h,h],lw=1.7,c=c,zorder=2)
            a.plot(val,h,'D' if c==OR else 'o',ms=5.4,mec='white',mew=.6,c=c,zorder=4)
            note(a,val,h+(.27 if j==0 else .24),num(val),c,sz=8.35,bbox=dict(fc='white',pad=.3,ec='none'))
    rule(3,164,466)
    text(3,177,'C   From the statutory rate to the tax yield',9.4,N,bold=True)
    text(246,177,'D   Overlap with fiscal consolidations',9.4,N,bold=True)
    m=base['mean_base_pct_gdp_per_1pp_vat_core15']
    q=base['implied_pp_vat_hike_for_1pct_gdp_yield_core15']
    assert abs(1/m-q)<.001
    for y,w,lab,value in [(197,m,'1.00 pp',f'{m:.2f}%'),(217,1,f'{q:.2f} pp','1.00%')]:
        text(3,y,lab,8.65,INK,bold=True)
        rect(47,y-4.3,118*w,8.6,TE if w!=1 else N)
        text(51+118*w,y,value+' of GDP',8.3,INK)
    text(3,236,'Illustration at the mean VAT base in the 15 economies',8.15,GR)
    n=overlap['n_gunter_exog_hikes_core15_1978_2014']
    ov=overlap['n_inside_afg_consolidation_year']
    assert n==series[3]['n_nonzero_shocks']==18 and ov==14
    for k in range(n):
        rect(246+k*12.2,193,10.4,12.0,OR if k<ov else '#CDD8E2')
    text(246,219,f'{ov} increases in consolidation years',8.65,OR,bold=True)
    text(246,235,f'{n-ov} increases outside those years',8.35,GR)
    finish(7)

def incomes():
    z=load('jpube_phase5_welfare')['analysis_7c_inkind_direct_test']
    rows=[z[k]['by_horizon'] for k in ['naag_B7N_vs_B6N_common_sample_joint_spend','table14_common_deflator_B7G_vs_B6G_joint_spend']]
    start(303)
    panel(3,'A   Net disposable income','Response in log percentage points')
    panel(244,'B   Gross income, common deflator','Response in log percentage points')
    key(88,40,'Ordinary income',N)
    key(250,40,'Including services in kind',TE,'s','--',op=True)
    for j,r in enumerate(rows):
        h,ordy,adj,gap,l,u=np.array([[q['h'],q['beta_ordinary_pct'],q['beta_adjusted_pct'],q['diff_adj_minus_ord_log_pp'],*q['ci90_diff_webb']] for q in r]).T
        assert max(abs(adj-ordy-gap))<.0011
        assert np.array_equal(np.array(data['S8'][j]),np.array([h,gap,l,u]).T)
        a=axis(31+235*j,193,53,142)
        b=axis(31+235*j,193,181,265)
        a.plot(h,ordy,'o-',c=N,ms=4.75,mec='white',mew=.55,zorder=4)
        a.plot(h,adj,'s--',c=TE,ms=4,mfc='white',mew=1.05,zorder=5)
        a.fill_between(h,ordy,adj,color='#DAEDE5',lw=0)
        a.set(ylim=(-1.60,.58),yticks=[-1.5,-1,-.5,0,.5],xticks=h,xticklabels=[])
        b.fill_between(h,l,u,fc='#D8E6F0',lw=0)
        b.plot(h,gap,'o-',c=B,ms=4.6,mec='white',mew=.7,zorder=4)
        # Highlight the two intervals above zero, with no multiple-testing claim.
        ok=l>0
        b.plot(h[ok],gap[ok],'D',c=OR,ms=5.45,mec='white',mew=.7,zorder=5)
        note(b,8,gap[5]+.15,sign(gap[5]),OR if ok[5] else N,'center',8.55)
        note(b,9.92,gap[-1]-.34 if j else gap[-1]-.22,sign(gap[-1]),N,'right',8.55)
        b.set(ylim=(-.52,1.02),yticks=[-.5,0,.5,1],xticks=h,xlabel='Years since implementation')
        for ax in [a,b]:zero(ax);ax.set_xlim(-.38,10.32)
    text(3,155,'C   Adjusted less ordinary, net',9.65,N,bold=True)
    text(244,155,'D   Adjusted less ordinary, gross',9.65,N,bold=True)
    key(62,169,'Paired 90% interval','#D8E6F0','','box')
    key(244,169,'Interval above zero',OR,'D',None)
    finish(8)


def render(plots, output):
    """Draw the supplement after the main figures have initialized draw."""
    global data, OUT
    data, OUT = plots, output
    pre()
    diffs()
    weights()
    countries()
    holdout()
    coverage()
    vat()
    incomes()
