"""Set the paper’s panel headings on single-page Matplotlib exports."""
from collections import Counter
import re
import pymupdf as pdf


# Coordinates in PDF points measured from the top left. A row is a list of
# (left edge, top edge, width) triples. The common header height is 17 pt.
def pair(y=0.25, split=230, width=470):
    return [(0, y, split), (split + 10, y, width - split - 10)]


LAYOUT = {
    "1": pair(),
    "2": pair() + pair(202.25),
    "3": pair(),
    "4": pair(split=242),
    "5": pair() + [(0, 226, 470)],
    "6": [(x, 0.25, 150) for x in (0, 160, 320)],
    "7": [],
    "8": pair(split=236),
    "S1": pair(),
    "S2": pair() + [(0, 151.65, 470)],
    "S3": pair(),
    "S4": pair(split=180),
    "S6": [],
    "S7": pair(split=232) + pair(166.1, split=232),
    "S8": pair() + pair(144.7),
}
# Replace only the old rules between panel rows. Keep every chart gridline.
RULES = {"5": (102, 467), "S2": (178, 466), "S7": (81, 466)}
TEXT = re.compile(rb"q\n1 0 -?0 1 ([\d.]+) ([\d.]+) cm\nBT\n.*?\nET\nQ", re.S)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def spans(page):
    return [s for block in page.get_text("dict")["blocks"]
            for line in block.get("lines", []) for s in line["spans"]]


def label(text, x, y, size, color):
    # Matplotlib embeds these Type 0 fonts using Unicode code points as CIDs.
    encoded = text.encode("utf-16-be").hex()
    return (f"q {color} rg BT /F2 {size} Tf 1 0 0 1 {x:g} {y:g} Tm "
            f"<{encoded}> Tj ET Q\n").encode("ascii")


def restyle(doc, key, layout):
    page = doc[0]
    height = page.rect.height
    require(len(page.get_contents()) == 1, "Unexpected content stream count")
    require(any(f[4] == "F2" and "Bold" in f[3] and f[5] == "Identity-H"
                for f in page.get_fonts()), "Expected embedded bold font F2")
    text = spans(page)
    titles = [s for s in text if s["size"] >= 9.3 and re.match(r"^[A-D]   \S", s["text"])]
    require(len(titles) == len(layout), "Check panel count or PDF template")
    moves = {}
    bands = []

    def origin(s):
        x, y = s["origin"]
        return x, height - y

    for j, (span, (x, y, width)) in enumerate(zip(titles, layout)):
        letter, title = span["text"].split("   ", 1)
        require(letter == chr(65 + j), "Unexpected panel order")
        tx, ty = span["origin"]
        require(abs(tx-x) < 10 and abs(ty-y-12) < 4, "Panel position changed")
        bottom = height - y - 17
        bands.append(f"q 0.91765 0.94118 0.96078 rg {x:g} {bottom:g} {width:g} 17 re f Q\n")
        bands.append(f"q 0.61176 0.70196 0.77647 RG 0.62 w {x+19:g} {bottom+3.8:g} m "
                     f"{x+19:g} {bottom+13.2:g} l S Q\n")
        moves[origin(span)] = (
            label(letter, x+5.65, height-y-12.12, 10.55, "0.09804 0.23922 0.37647")
            + label(title, x+25.1, height-y-11.92, 9.92, "0.09804 0.22353 0.34118")
        )
        if y < 1 or key == "2":
            subs = [s for s in text if abs(s["size"] - 8.6) < 0.01
                    and abs(s["origin"][0] - tx) < 0.1
                    and abs(s["origin"][1] - y - 27) < 0.3]
            require(len(subs) == 1, "Subtitle position changed")
            moves[origin(subs[0])] = (x+5.8, height-y-27.95)

    # In 5A, align the first percentage vertically with its dot when the
    # next series' horizontal guide runs through the original label.
    if key == "5":
        for s in text:
            x, y = s["origin"]
            if 62 < x < 64 and abs(y - 109.48) < 0.1 and s["text"] == "31.6%":
                moves[origin(s)] = (x, height-116.35)

    def replace(match):
        x, y = map(float, match.group(1, 2))
        pos = next((pt for pt in moves
                    if abs(pt[0]-x) < 0.005 and abs(pt[1]-y) < 0.005), None)
        if pos is None:
            return match[0]
        new = moves.pop(pos)
        if isinstance(new, bytes):
            require(b"/F2 " in match[0], "Unexpected title font")
            return new
        return (b"q\n1 0 0 1 %g %g" % new) + match[0][match.end(2)-match.start():]

    stream = TEXT.sub(replace, page.read_contents())
    require(not moves, "PDF backend changed the text commands")
    if key in RULES:
        y, end = RULES[key]
        rule = f"\n3 {y} m\n{end} {y} l\n\nS\n".encode()
        require(stream.count(rule) == 1, "Unexpected row separator")
        stream = stream.replace(rule, b"\n")
    after_white_background = stream.index(b"\nh\n\nf\n") + 6
    stream = (stream[:after_white_background] + "".join(bands).encode("ascii")
              + stream[after_white_background:])
    doc.update_stream(page.get_contents()[0], stream)
    data = doc.tobytes(garbage=3, deflate=True, no_new_id=True)
    with pdf.open(stream=data, filetype="pdf") as check:
        output = spans(check[0])
        words = lambda seq: Counter(w for s in seq for w in s["text"].split())
        require(words(text) == words(output), "Figure text changed")
        for s, (x, y, width) in zip(titles, layout):
            title = next(v for v in output if v["text"] == s["text"][4:])
            box = title["bbox"]
            require(x + width - box[2] >= 4 and box[1] >= y and box[3] <= y+17,
                    "Title does not fit its band")
    return data


def apply(folder):
    for key, layout in LAYOUT.items():
        if layout:
            path = folder / f"fig{key}.pdf"
            with pdf.open(stream=path.read_bytes(), filetype="pdf") as doc:
                result = restyle(doc, key, layout)
            path.write_bytes(result)
