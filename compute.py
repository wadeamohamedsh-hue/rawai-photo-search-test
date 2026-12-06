#!/usr/bin/env python3
"""CI: embed every store product photo with MobileCLIP-S0 (same preprocessing as the Android app)
and write site/data/catalog.json. Read-only GETs against the public store feed and its images."""
import base64, concurrent.futures as cf, io, json, os, sys, time, urllib.parse, urllib.request
import numpy as np
import onnxruntime as ort
from PIL import Image

FEED = "https://rawaiamanzilia.com/rawai-products-feed.php"
BASE = "https://rawaiamanzilia.com/"
UA = {"User-Agent": "rawai-photo-search-test-ci/1.0"}
S = 256
sess = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
name = sess.get_inputs()[0].name


FAILS = []


def get(url, tries=4):
    u = urllib.parse.quote(urllib.parse.urljoin(BASE, url), safe=":/%?&=")
    last = None
    for a in range(tries):
        try:
            time.sleep(0.12)
            return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=40).read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (a + 1))
    if len(FAILS) < 8:
        FAILS.append(f"{u[:90]} -> {last}")
    raise last


def embed(im):
    im = im.convert("RGBA")
    im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im).convert("RGB")
    a = np.asarray(im.resize((S, S), Image.BICUBIC), dtype=np.float32) / 255.0
    v = sess.run(None, {name: a.transpose(2, 0, 1)[None]})[0].reshape(-1).astype(np.float32)
    return v / np.linalg.norm(v)


products, off, total = [], 0, None
while total is None or off < total:
    page = json.loads(get(f"{FEED}?limit=200&offset={off}&lang=ar"))
    items = page.get("products", [])
    if not items:
        break
    total = int(page.get("total", 0)) or None
    products += items
    off += len(items)
print("feed products", len(products), flush=True)


def fetch_imgs(p):
    main = p.get("image") or ""
    alts = [u for u in (p.get("images") or []) if u and u != main][:1]
    out = []
    for u in [main] + alts:
        try:
            out.append((u, get(u)))
        except Exception:
            out.append((u, None))
    return out


meta, vecs, owner = [], [], []
selftest = None
with cf.ThreadPoolExecutor(2) as ex:
    for n, (p, imgs) in enumerate(zip(products, ex.map(fetch_imgs, products))):
        if not imgs or imgs[0][1] is None:
            continue
        idx = len(meta)
        meta.append({
            "id": int(p["id"]), "name": p.get("name") or "", "price": float(p.get("price") or 0),
            "special": float(p["special_price"]) if p.get("special_price") else None,
            "image": p.get("image") or "", "url": p.get("url") or "",
            "cats": [int(c["id"]) for c in (p.get("categories") or []) if str(c.get("id", "")).isdigit()][:40],
        })
        for k, (u, raw) in enumerate(imgs):
            if raw is None:
                continue
            try:
                im = Image.open(io.BytesIO(raw))
                vecs.append(embed(im)); owner.append(idx)
                if selftest is None:
                    selftest = im.convert("RGB").resize((S, S), Image.BICUBIC)
            except Exception:
                pass
        if n % 100 == 0:
            print("embedded", n, flush=True)

print("sample fetch failures:", FAILS, flush=True)
if len(meta) < 0.9 * len(products):
    sys.exit(f"only {len(meta)} of {len(products)} products had a fetchable main image; not publishing an incomplete catalog")
os.makedirs("site/data", exist_ok=True)
selftest.save("site/data/selftest.jpg", quality=95)
ref = embed(Image.open("site/data/selftest.jpg"))
q = np.clip(np.round(np.stack(vecs) * 127), -127, 127).astype(np.int8)
json.dump({
    "dim": 512, "products": meta, "owner": owner,
    "vectors": base64.b64encode(q.tobytes()).decode(),
    "selftest": base64.b64encode(ref.astype("<f4").tobytes()).decode(),
}, open("site/data/catalog.json", "w"), ensure_ascii=False, separators=(",", ":"))
print("wrote catalog", len(meta), "products", len(vecs), "vectors", os.path.getsize("site/data/catalog.json"), "bytes")
