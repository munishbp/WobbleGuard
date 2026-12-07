import json, sys, io, base64
from PIL import Image, ImageChops

CREAM = (253, 253, 220)

def to_cream(path):
    """Re-seat a diagram drawn on white onto the cream poster surface.
    Near-white pixels become cream on a ramp, so anti-aliased edges show
    no halo. Colored content stays untouched."""
    im = Image.open(path).convert("RGB")
    r, g, b = im.split()
    lo = ImageChops.darker(ImageChops.darker(r, g), b)
    mask = lo.point(lambda v: 0 if v < 236 else min(255, int((v - 236) * 255 / 19)))
    out = Image.composite(Image.new("RGB", im.size, CREAM), im, mask)
    # Trim the figure's own whitespace margin so the content reads larger
    # at a fixed column width.
    inv = mask.point(lambda v: 255 - v)
    box = inv.getbbox()
    if box:
        pad = 6
        box = (max(0, box[0] - pad), max(0, box[1] - pad),
               min(out.width, box[2] + pad), min(out.height, box[3] + pad))
        out = out.crop(box)
    return out

def b64(im):
    buf = io.BytesIO(); im.save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()

src = "/tmp/claude-1000/-home-munish-persaud-WobbleGuard/886602f7-bb13-4c2c-9ce9-10928bfb8dad/scratchpad/svg/"
d = sys.argv[1]
assets = json.loads(open(d + "/logos.json").read())
for key, fn in [("FIG_OURS", "ours.png"), ("FIG_WM", "wm.png")]:
    im = to_cream(src + fn)
    assets[key] = b64(im)
    im.save(d + "/check_" + key + ".png")
    print(key, im.size, "b64", len(assets[key]))
open(d + "/assets.json", "w").write(json.dumps(assets))
