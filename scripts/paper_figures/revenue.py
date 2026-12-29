"""Build 2, S5 and S10 from the fitted responses and a fresh vector export."""
from pathlib import Path
import io
import os
import pymupdf as fitz
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as met
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

def font_paths():
    locations = [Path(os.environ.get("LIBERATION_FONT_DIR", ".")),
                 Path("/usr/share/fonts/truetype/liberation2"),
                 Path("/usr/share/fonts/truetype/liberation"),
                 Path.home()/".local/share/fonts", Path.home()/"Library/Fonts",
                 Path(os.environ.get("WINDIR", "C:/Windows"))/"Fonts"]
    for directory in locations:
        fonts = [directory / f"LiberationSans-{style}.ttf" for style in ("Regular", "Bold")]
        if all(f.is_file() for f in fonts):
            return fonts
    raise FileNotFoundError("Set LIBERATION_FONT_DIR to the folder with LiberationSans-Regular.ttf and LiberationSans-Bold.ttf.")


def render(files, output, fonts):
    for family, file in zip(["Reg", "Bold"], fonts):
        met.registerFont(TTFont(family, str(file)))
    source = fitz.open(stream=(output/"fig2.pdf").read_bytes(), filetype="pdf")
    est = files["historical/estimates"]
    est = est.query("panel == 'afg_aug' and metric == 'log_discounted'").set_index(["sample", "controls"])
    choices = [("full", "base"), ("matched", "base"), ("matched", "S7_preann"),
               ("strict", "base"), ("strict", "preann")]
    rows, lim = [], []
    for key in choices:
        row = est.loc[key]
        assert abs(row.late - row.early - row.difference) < 1e-8
        # Table S5D displays period averages and differences to two decimals.
        rows.append((row.n, round(row.early, 2), round(row.late, 2), round(row.difference, 2)))
        lim.append((row.difference_cr2_lo90, row.difference_cr2_hi90))
    assert [r[0] for r in rows] == [496, 304, 304, 291, 291]
    C = H = buffer = None
    blue = '#15385C'
    navy = '#193957'
    mid = '#465D70'
    pale = '#EAF0F5'
    light = '#D7E2EA'
    gray = '#94A9B6'
    purple = '#745188'
    teal = '#006B63'
    rust = '#AE491D'
    dark = '#182D40'
    bg = '#F3F7FA'

    def init(w, h):
        nonlocal C, H, buffer
        H = h
        buffer = io.BytesIO()
        C = canvas.Canvas(buffer, pagesize=(w, h), pageCompression=1, initialFontName='Reg', invariant=1)
        C.setAuthor('')
        C.setLineCap(0)


    def tx(x, y, t, sz=8.5, col=mid, f='Reg', al='l'):
        C.setFillColor(HexColor(col))
        C.setFont(f, sz)
        {'l': C.drawString, 'r': C.drawRightString, 'c': C.drawCentredString}[al](x, H - y, t)


    def rect(x, y, w, h, c):
        C.setFillColor(HexColor(c))
        C.rect(x, H - y - h, w, h, stroke=0, fill=1)


    def line(x1, y1, x2, y2, c=light, lw=0.55):
        C.setLineWidth(lw)
        C.setStrokeColor(HexColor(c))
        C.line(x1, H - y1, x2, H - y2)


    def dot(x, y, c, r=2.8, shape='o', fill=True):
        C.setStrokeColor(HexColor('#ffffff' if fill else c))
        C.setLineWidth(0.55 if fill else 1.3)
        C.setFillColor(HexColor(c if fill else '#ffffff'))
        if shape == 'o':
            C.circle(x, H - y, r, stroke=1, fill=1)
        else:
            C.rect(x - r, H - y - r, 2 * r, 2 * r, stroke=1, fill=1)


    def header(x, y, w, letter, title):
        rect(x, y, w, 17, pale)
        line(x + 19, y + 3.8, x + 19, y + 13.2, '#9CB3C6', 0.62)
        tx(x + 5.65, y + 12.12, letter, 10.55, '#193D60', 'Bold')
        tx(x + 25.1, y + 11.92, title, 9.92, navy, 'Bold')


    def sign(v):
        return ('+' if v >= 0 else '−') + f'{abs(v):.2f}'


    def base():
        C.showPage()
        C.save()
        return fitz.open(stream=buffer.getvalue(), filetype='pdf')

    parts = []

    def copy(pg, original, x, y, box):
        b = fitz.Rect(*box)
        # Remove all off-panel text from each PDF fragment.
        part = fitz.open(stream=original.tobytes(), filetype='pdf')
        part[0].clip_to_rect(b)
        parts.append(part)
        pg.show_pdf_page(fitz.Rect(x, y, x + b.width, y + b.height), part, 0, clip=b)


    def finish(d, file, title):
        d.set_metadata({'title': title})
        target = output / (file + '.pdf')
        d.save(target, garbage=4, deflate=True, no_new_id=True)
        print(target)


    # Figure 2. Decomposition and early versus later annual responses.
    init(470, 198)
    header(240, 0.25, 230, 'B', 'Annual gains by period')
    tx(245.8, 28.2, 'Same country-years in both periods', 8.6)
    labels = ['Full (496)', 'Matched (304)', '+ forecasts', 'Strict (291)', '+ forecasts']
    xx = lambda t: 384 + 45 * t
    dot(310, 40.7, blue, 2.95)
    tx(317, 43.55, 'Years 0–1', 8.5, blue)
    dot(382, 40.7, purple, 2.4, 's', False)
    tx(389, 43.55, 'Years 2–10', 8.5, purple)
    yy = [62, 86.5, 105.5, 131, 150]
    for y in [74, 118]:
        line(244, y, 467, y, light, 0.55)
    for k in [-1, 0, 1]:
        x = xx(k)
        line(x, 54, x, 164.7, gray if k == 0 else light, 1 if k == 0 else 0.55)
        tx(x, 175.1, str(k).replace('-', '−'), 8.3, mid, 'Reg', 'c')
    line(313, 164.7, 462, 164.7, gray, 0.6)
    for j, ((n, a, b, delta), y, lab) in enumerate(zip(rows, yy, labels)):
        tx(245.8 + (6 if j in (2, 4) else 0), y + 2.9, lab, 8.2, mid if j in (2, 4) else dark, 'Reg' if j in (2, 4) else 'Bold')
        line(xx(a), y, xx(b), y, '#95ACBD', 1.75)
        dot(xx(a), y, blue, 3.15)
        dot(xx(b), y, purple, 2.45, 's', False)
        if j != 0:
            continue
        for v, dx, al, col in [(a, 5.2, 'l', blue), (b, -5.2, 'r', purple)]:
            x = xx(v) + dx
            lab = sign(v)
            ww = met.stringWidth(lab, 'Bold', 8.25)
            rect(x - (ww if dx < 0 else 0) - 0.6, y - 4.5, ww + 1.2, 9, '#FFFFFF')
            tx(x, y + 2.95, lab, 8.25, col, 'Bold', al)
    tx(378.5, 187.35, 'Average annual response (log points)', 9, mid, 'Reg', 'c')
    main = base()
    copy(main[0], source, 0, 0, (0, 0, 230, 198))
    finish(main, 'fig2', 'Annual revenue responses and the persistence of gains')

    # Figure S10. Preserve both cumulative paths and display the CR2 intervals.
    init(470, 359)
    header(0, 0.25, 230, 'A', 'Cumulative revenue gain')
    header(240, 0.25, 230, 'B', 'Following the same reforms')
    header(0, 200.25, 470, 'C', 'Change in average annual receipts')
    tx(5.8, 230, 'Years 2–10 minus years 0–1, in log points', 8.6)
    tx(461, 230, '90% CR2 intervals', 8.6, mid, 'Reg', 'r')
    line(3, 238, 467, 238, light, 0.6)
    for x, t, al in [(5.8, 'Sample', 'l'), (90, 'Forecasts', 'l'), (391, 'Change', 'r'), (465, 'Interval', 'r')]:
        tx(x, 250, t, 8.45, mid, 'Bold', al)
    x = lambda v: 323 + 39 * v
    for k in [-4, -3, -2, -1, 0, 1]:
        line(x(k), 252, x(k), 340, gray if k == 0 else light, 1 if k == 0 else 0.5)
        tx(x(k), 351, str(k).replace('-', '−'), 8.1, mid, 'Reg', 'c')
    ys = [260.5, 278.5, 294.5, 312.5, 328.5]
    for z in [268.5, 303.5]:
        line(4, z, 465, z, light, 0.5)
    for j, (y, (lo, hi), row) in enumerate(zip(ys, lim, rows)):
        use = j == 2 or j == 4
        color = rust if use else blue
        tx(5.8, y + 2.9, ['Full (496)', 'Matched (304)', '', 'Strict (291)', ''][j], 8.35, dark, 'Bold')
        tx(90, y + 2.9, 'Yes' if use else 'No', 8.45, mid)
        line(x(lo), y, x(hi), y, color, 1.3)
        dot(x(row[3]), y, color, 2.8, 's' if use else 'o')
        tx(391, y + 2.9, sign(row[3]), 8.5, color, 'Bold', 'r')
        tx(465, y + 2.9, '[' + sign(lo) + ', ' + sign(hi) + ']', 8.35, mid, 'Reg', 'r')
    supp = base()
    copy(supp[0], source, 0, 17.5, (240, 17.5, 470, 197))
    copy(supp[0], source, 240, 17.5, (0, 219.5, 230, 399.0))
    finish(supp, 'figS10', 'Cumulative receipts, sample composition and uncertainty')

    # Figure S5. Read the bounds and model paths at their original precision.
    predictions = files["validation/predictions"]
    from .supplement import num

    def path(xy, c, lw=1, dash=None, fill=None):
        C.saveState()
        C.setLineWidth(lw)
        C.setStrokeColor(HexColor(c))
        if dash:
            C.setDash(dash)
        if fill:
            C.setFillColor(HexColor(fill))
        v = C.beginPath()
        for j, (a, b) in enumerate(xy):
            (v.lineTo if j else v.moveTo)(a, H - b)
        if fill:
            v.close()
        C.drawPath(v, stroke=int(not fill), fill=int(bool(fill)))
        C.restoreState()

    init(470, 285)
    header(0, 0.25, 230, 'A', 'Full AFG sample')
    header(240, 0.25, 230, 'B', 'IMF OECD-16 sample')
    tx(5.8, 30, 'Loss in real GDP per capita (log points)', 8.65)
    ci = '#7493B1'
    zone = '#C3E5D9'
    line(248, 27, 260, 27, ci, 1.15)
    for j in [248, 260]:
        line(j, 24.5, j, 29.5, ci, 0.85)
    tx(265, 30, '90% interval', 8.5, mid)
    rect(345, 23.2, 14, 7.2, zone)
    tx(364, 30, 'Continuation bounds', 8.5, mid)
    for a, col, lab, dash, m in [(6, blue, 'Local projection', None, 'o'), (125, rust, 'Memory model', None, 's'), (245, purple, 'Scalar fit', [4, 2], None), (344, '#525E6A', 'Year-five loss', [1.4, 2], None)]:
        path([(a, 43), (a + 17, 43)], col, 1.3, dash)
        if m:
            dot(a + 8.5, 43, col, 2.5 if m == 'o' else 2.05, m, m == 'o')
        tx(a + 22, 46, lab, 8.5, dark)
    for j in [0, 1]:
        off = j * 240
        sample = ("AFG", "IMF")[j]
        frame = predictions.loc[predictions.panel == sample]
        forecasts = frame.pivot(index="h", columns="model", values="forecast").sort_index()
        assert list(forecasts.index) == list(range(6, 11))
        empirical = frame.loc[frame.model == "memory"].sort_values("h")
        low, high, flat, scalar, mem = [forecasts[k].to_numpy() for k in
            ("decay_5y", "S17_upper", "flat_h5", "S17_scalar", "memory")]
        lp = empirical.observed.to_numpy()
        margin = 1.64485 * empirical.obs_lp_se.to_numpy()
        assert (low <= high).all() and (lp > mem).all()
        assert ((lp - margin <= high) & (lp + margin >= low)).all()
        # The original interval labels used two decimal places.
        lo, hi = [[float(num(x).replace("−", "-")) for x in a] for a in (lp-margin, lp+margin)]
        assert len(lo) == len(hi) == 5 and all((l < a < h for l, a, h in zip(lo, lp, hi)))
        X = [off + 37 + k * 44.5 for k in range(5)]
        Y = lambda t: 211 - 35 * t
        array = lambda vals: list(zip(X, map(Y, vals)))
        for k in [0, 1, 2, 3, 4]:
            line(off + 23, Y(k), off + 227, Y(k), gray if k == 0 else light, 0.8 if k == 0 else 0.5)
            tx(off + 16, Y(k) + 2.9, str(k), 8.5, mid, 'Reg', 'r')
        path(array(low) + array(high)[::-1], teal, fill=zone)
        for seriesvals in [low, high]:
            path(array(seriesvals), '#5EAD95', 0.7)
        for x, a, b in zip(X, lo, hi):
            line(x, Y(b), x, Y(a), ci, 0.95)
            for h in [a, b]:
                line(x - 3, Y(h), x + 3, Y(h), ci, 0.9)
        for vals, col, lw, dash in [(flat, '#525E6A', 1.05, [1.4, 2]), (scalar, purple, 1.25, [4, 2]), (mem, rust, 1.35, None), (lp, blue, 1.8, None)]:
            path(array(vals), col, lw, dash)
        for x, y in array(mem):
            dot(x, y, rust, 2.05, 's', False)
        for x, y in array(lp):
            dot(x, y, blue, 2.85)
        line(off + 23, 242, off + 227, 242, gray, 0.55)
        for k, x in enumerate(X):
            tx(x, 254, str(k + 6), 8.6, mid, 'Reg', 'c')
        tx(off + 126, 270, 'Years since implementation', 9, mid, 'Reg', 'c')
    s5new = base()
    finish(s5new, 'figS5', 'Testing projections of output losses beyond year five')
