"""Figure S9 from the paired 5–80% grid at one and thirty years."""
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

SPECS = (
    ('causal_aug_primary', 'AFG, primary'),
    ('causal_adler_exact', 'IMF tax measures'),
    ('causal_aug_markov', 'AFG, no memory'),
    ('causal_base_afg', 'AFG, minimal controls'),
    ('causal_unantic', 'AFG, unanticipated'),
    ('causal_imf_ext', 'IMF, extended'),
    ('causal_us_rr', 'United States'),
    ('A_full_sample_1978_2014', 'Full sample'),
    ('B_matched_1990_2014_base', 'Matched sample'),
    ('C_preann_1990_2014_weo', 'Before announcement'),
    ('C_matched_1990_2014_weo', 'Before implementation'),
    ('D_matched_1990_2014_weo_stress', 'With fiscal stress'),
    ('C_unantic_1990_2014_weo', 'Unanticipated'),
)

def counts(data):
    pairs = data.loc[data.upper_pct == 80].set_index("spec", verify_integrity=True)
    assert set(pairs.index) == {spec for spec, _ in SPECS}
    for spec, label in SPECS:
        row = pairs.loc[spec]
        assert abs(row.p_left + row.p_tied_edge - row.p_left_if_all_tied_edges_left) < 1e-8
        n = int(row.n)
        raw = [n * p for p in (row.p_left, row.p_sfr_falls, row.p_tied_edge)]
        assert all(0 <= x <= n and abs(x - round(x)) < 1e-5 for x in raw)
        yield label, n, *map(round, raw)

BLUE, PURPLE, TEAL = '#15385C', '#745188', '#82C2B6'
EYE, MUTED, GRID = '#182D40', '#465D70', '#D7E2EA'
W, H = 470, 319

def percent(k,n):
    """One decimal place, with exact half cases rounded upwards."""
    t = (2000*k+n)//(2*n)
    return f'{t//10}.{t%10}%'

def render(data, dst, fonts):
    for tag, file in zip(["Regular", "Bold"], fonts):
        pdfmetrics.registerFont(TTFont(tag, str(file)))
    p = Canvas(str(dst), pagesize=(W,H), pageCompression=1, invariant=1, initialFontName='Regular')
    p.setAuthor('')
    p.setTitle('Fiscal returns and revenue-maximizing tax shares at one and thirty years')
    def text(x,y,t,size=8.5,c=EYE,face='Regular',align='l'):
        width = pdfmetrics.stringWidth(t,face,size)
        x -= {'l':0,'c':.5,'r':1}[align]*width
        assert x>=0 and x+width<=W, (t,x,width)
        p.setFillColor(HexColor(c))
        p.setFont(face,size)
        p.drawString(x,H-y,t)
    def line(x1,y1,x2,y2,c=GRID,w=.55):
        p.setStrokeColor(HexColor(c))
        p.setLineWidth(w)
        p.line(x1,H-y1,x2,H-y2)
    def rect(x,y,w,h,c):
        p.setFillColor(HexColor(c))
        p.rect(x,H-y-h,w,h,stroke=0,fill=1)
    def header(x,label,title):
        rect(x,.25,174,17,'#EAF0F5')
        line(x+19,4.05,x+19,13.45,'#9CB3C6',.62)
        text(x+5.65,12.37,label,10.55,'#193D60','Bold')
        text(x+25.1,12.17,title,9.92,'#193957','Bold')
    def marker(x,y,square=False):
        if square:
            p.setLineWidth(1.15)
            p.setStrokeColor(HexColor(PURPLE))
            p.setFillColor(HexColor('#FFFFFF'))
            p.rect(x-1.89,H-y-1.89,3.78,3.78,stroke=1,fill=1)
        else:
            p.setLineWidth(.45)
            p.setStrokeColor(HexColor('#FFFFFF'))
            p.setFillColor(HexColor(BLUE))
            p.circle(x,H-y,2.45,stroke=1,fill=1)
    def value(x,y,k,n,c,align):
        t=percent(k,n)
        w=pdfmetrics.stringWidth(t,'Bold',8.2)
        rect(x-(w if align=='r' else 0)-.6,y-4.35,w+1.2,8.7,'#FFFFFF')
        text(x,y+2.9,t,8.2,c,'Bold',align)
    header(111,'A','Strict declines')
    header(295,'B','Counting endpoint ties')
    marker(119,28)
    text(126,31,'Peak tax share',8.5,BLUE)
    marker(198,28,True)
    text(205,31,'Return at 36%',8.5,PURPLE)
    rect(300,25,10,6,BLUE)
    text(314,31,'Strict decline',8.5,BLUE)
    rect(379,25,10,6,TEAL)
    text(393,31,'Endpoint ties',8.5,'#19695F')
    span=138
    x_a,x_b=118,302
    for x in [x_a,x_b]:
        for t in (0,25,50,75,100):
            xt=x+span*t/100
            p.saveState()
            if t==50:
                p.setDash([2.6,2.4],0)
            line(xt,43,xt,288,'#9AB0C1' if t==50 else GRID,.58)
            p.restoreState()
            text(xt,299,f'{t}%',8.1,MUTED,'Regular','c')
        line(x,288,x+span,288,'#94A9B6',.6)
    for tag,y in [('Core models',43),('Other samples',137),('Forecast refits',188)]:
        text(3,y+2.9,tag,8.95,BLUE,'Bold')
        for start in [111,295]:
            line(start,y,start+174,y,'#C6D6E1',.7)
    ys = [58,73,88,103,118,152,167,203,218,233,248,263,278]
    for (label,n,pe,ret,tie),y in zip(counts(data),ys,strict=True):
        text(8,y+2.9,label,8.5)
        assert 0<pe<ret<=n and pe+tie<=n
        x_peak=x_a+span*pe/n
        x_return=x_a+span*ret/n
        assert x_return-x_peak>5.2
        line(x_peak,y,x_return,y,'#8A9FB3',1.65)
        marker(x_peak,y)
        marker(x_return,y,True)
        value(x_peak-5,y,pe,n,BLUE,'r')
        value(x_return+5,y,ret,n,PURPLE,'l')
        xs=x_b+span*pe/n
        xe=x_b+span*(pe+tie)/n
        rect(x_b,y-3.65,xs-x_b,7.3,BLUE)
        rect(xs,y-3.65,xe-xs,7.3,TEAL)
        value(467,y,pe+tie,n,BLUE,'r')
    text(279,313,'Share of paired draws',8.9,MUTED,'Regular','c')
    p.showPage()
    p.save()
