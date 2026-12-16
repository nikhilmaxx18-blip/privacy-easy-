import io, os, re, json
import cv2, numpy as np, pytesseract
from flask import Flask, request, jsonify, send_file, render_template
from PIL import Image, ImageOps

app = Flask(__name__, template_folder=".")
app.config.update(MAX_CONTENT_LENGTH=10*1024*1024, MAX_FORM_MEMORY_SIZE=1024*1024)
WEIGHT = {"critical": 45, "high": 30, "medium": 15, "low": 8}

def luhn(s):
    d = [int(c) for c in s if c.isdigit()][::-1]
    return 13 <= len(d) <= 19 and sum(x if i % 2 == 0 else sum(divmod(2*x, 10)) for i, x in enumerate(d)) % 10 == 0

def iban(s):
    s = s.replace(" ", "").upper()
    return 15 <= len(s) <= 34 and int("".join(str(int(c, 36)) for c in s[4:]+s[:4])) % 97 == 1

# category, severity, regex (group "v" is hidden), validator, reason
RULES = [
 ("Password","critical",r"(?i)\b(?:password|passwd|pwd|passcode|parola)\b\s*(?:is\b|[:=\-])\s*(?P<v>\S+)",None,"Follows a password label"),
 ("API key / token","critical",r"(?P<v>\b(?:sk-[\w\-]{16,}|AKIA[0-9A-Z]{16}|ghp_\w{30,}))",None,"Matches a secret key format"),
 ("Payment card","critical",r"(?P<v>\b(?:\d[ \-]?){12,18}\d\b)",luhn,"Card-length number that passes the Luhn check"),
 ("IBAN","high",r"(?P<v>\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b)",iban,"Valid IBAN checksum"),
 ("Bank account","high",r"(?i)\b(?:account|acct|a/c)\b\D{0,20}?(?P<v>\d{8,18})\b",None,"Long number next to an account label"),
 ("Email address","medium",r"(?P<v>[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+)",None,"Email address format"),
 ("National ID","high",r"(?P<v>\b\d{3}-\d{2}-\d{4}\b|\b[1-9]\d{12}\b)",None,"US SSN or Romanian CNP shape"),
 ("Phone number","high",r"(?P<v>(?<![\w.])(?:\+\d{1,3}[ .\-]?|\(?0)(?:\(?\d\)?[ .\-]?){7,11}\d(?!\w))",None,"Phone number with a country or trunk prefix"),
 ("Phone number","high",r"(?P<v>\b\(?\d{3}\)?[ .\-]\d{3}[ .\-]\d{4}\b)",None,"Grouped like a phone number"),
 ("Address","high",r"(?i)(?:\baddress\s*[:\-]\s*(?P<v>.{8,})|(?P<w>\b\d{1,5}\s+(?:\w+\s){1,3}(?:street|st|road|rd|avenue|ave|lane|drive|boulevard|blvd)\b.*|\b(?:strada|str\.|bulevardul|bd\.)\s.*\d.*))",None,"Address label or street pattern"),
]
OTP_KEY = re.compile(r"(?i)\b(otp|verification|one[- ]time|security code|login code|2fa)\b")

def load():
    f = request.files.get("image")
    if not f: raise ValueError("Choose a screenshot first.")
    try:
        im = Image.open(f.stream)
        if im.format not in ("PNG", "JPEG"): raise ValueError
        if im.width*im.height > 25_000_000: raise ValueError
        return ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        raise ValueError("Use a valid PNG or JPEG under 25 megapixels.")

def ocr_lines(im):
    g = np.array(im.convert("L"))
    if g.mean() < 128: g = 255 - g  # dark mode
    s = 2 if max(g.shape) < 2500 else 1
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    d = pytesseract.image_to_data(g, config="--psm 11", output_type=pytesseract.Output.DICT, timeout=60)
    words = [(d["left"][i]/s, d["top"][i]/s, d["width"][i]/s, d["height"][i]/s, d["text"][i], float(d["conf"][i]))
             for i in range(len(d["text"])) if d["text"][i].strip()]
    rows = []
    for w in sorted(words, key=lambda w: w[1]+w[3]/2):
        if rows and abs((w[1]+w[3]/2) - (rows[-1][0][1]+rows[-1][0][3]/2)) < .6*max(w[3], rows[-1][0][3]):
            rows[-1].append(w)
        else: rows.append([w])
    return [sorted(r) for r in rows]

def detect(rows):
    out, previous = [], ""
    for row in rows:
        text, spans = "", []
        for w in row:
            spans.append((len(text), len(text)+len(w[4]), w)); text += w[4] + " "
        rules = list(RULES)
        if OTP_KEY.search(text) or (OTP_KEY.search(previous) and re.fullmatch(r"\s*[\d \-]{4,9}\s*", text)):
            rules.append(("OTP / code","critical",r"(?<![\w\-])(?P<v>\d{4,8}|\d{3}[ \-]\d{3})(?![\w\-])",None,"Short number near verification wording"))
        taken = []
        for cat, level, rx, check, why in rules:
            for m in re.finditer(rx, text):
                g = "v" if m.group("v") else "w"
                a, b = m.span(g); val = m.group(g).strip()
                if (check and not check(val)) or any(a < y and b > x for x, y in taken): continue
                taken.append((a, b))
                hit = [w for x, y, w in spans if a < y and b > x]
                x0 = min(w[0] for w in hit); y0 = min(w[1] for w in hit)
                x1 = max(w[0]+w[2] for w in hit); y1 = max(w[1]+w[3] for w in hit)
                p = max(3, (y1-y0)*.2)
                out.append(dict(category=cat, level=level, reason=why,
                    masked=val[:2] + "•"*min(8, max(3, len(val)-2)) if level != "critical" else "••••••",
                    box=[int(x0-p), int(y0-p), int(x1-x0+2*p), int(y1-y0+2*p)],
                    review=min(w[5] for w in hit) < 60))
        previous = text
    return out

def score(items):
    s = min(100, sum(WEIGHT[i["level"]] for i in items))
    if any(i["level"] == "critical" for i in items): s = max(s, 70)
    status = "SAFE" if not items else "HIGH RISK" if any(i["level"] in ("high","critical") for i in items) else "WARNING"
    return s, status

def redact(im, boxes, strength, solid):
    a = np.array(im); H, W = a.shape[:2]
    for x, y, w, h in boxes:
        x0, y0, x1, y1 = max(0,int(x)), max(0,int(y)), min(W,int(x+w)), min(H,int(y+h))
        if x1 <= x0 or y1 <= y0: continue
        r = a[y0:y1, x0:x1]
        if solid: r[:] = 20; continue
        block = max(6, int(min(y1-y0, x1-x0) * (.25 + strength/15)))
        small = cv2.resize(r, (max(1,(x1-x0)//block), max(1,(y1-y0)//block)), interpolation=cv2.INTER_AREA)
        big = cv2.resize(small, (x1-x0, y1-y0), interpolation=cv2.INTER_NEAREST)
        a[y0:y1, x0:x1] = cv2.GaussianBlur(big, (0,0), block/3)
    return Image.fromarray(a)

@app.get("/")
def home(): return render_template("index.html", contact=os.getenv("CONTACT_EMAIL", ""))

@app.post("/scan")
def scan():
    im = load(); items = detect(ocr_lines(im)); s, status = score(items)
    return jsonify(items=items, score=s, status=status)

@app.post("/protect")
def protect():
    im = load()
    boxes = json.loads(request.form.get("boxes", "[]"))[:300]
    out = redact(im, boxes, min(10, max(1, int(request.form.get("strength", 5)))), request.form.get("mode") == "solid")
    buf = io.BytesIO(); out.save(buf, "PNG"); buf.seek(0)  # fresh PNG: no original metadata
    return send_file(buf, mimetype="image/png")

@app.errorhandler(ValueError)
def bad(e): return jsonify(error=str(e)), 400
@app.errorhandler(413)
def big(e): return jsonify(error="The file is over 10 MB."), 413
@app.errorhandler(RuntimeError)
def slow(e): return jsonify(error="Text recognition timed out. Try a smaller image."), 500
@app.after_request
def headers(r):
    r.headers["Cache-Control"] = "no-store"; r.headers["X-Content-Type-Options"] = "nosniff"; return r

if __name__ == "__main__": app.run(port=5000)
