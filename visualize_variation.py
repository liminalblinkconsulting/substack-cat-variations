"""
Generates three Substack-friendly PNGs from images named cat_XXX.png:

1) cats_variation_map.png      — UMAP-based thumbnail mosaic (semantic if CLIP available; HSV fallback)
2) cats_clusters_panel.png     — Clustered panels (up to 6 clusters × 9 thumbs each)
3) cats_palette_strip.png      — Palette strip summarizing color vibes

Usage:
  - Put this file in your repo (e.g., src/visualize_variation.py)
  - cd into the folder that has cat_001.png … cat_100.png (or set PATTERN/OUTDIR below)
  - Run: python visualize_variation.py

Optional installs (semantic mode):
  pip install torch torchvision open-clip-torch umap-learn pillow numpy opencv-python hdbscan

Minimal installs (fallback mode):
  pip install pillow numpy umap-learn opencv-python hdbscan
"""

from pathlib import Path
import sys, math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------- CONFIG ----------------------
EMBED_MODE = "clip"   # "clip" (semantic) or "hsv" (fast fallback)
PATTERN    = "out/cat_*.png"
OUTDIR     = "artifacts"      # where to write PNGs
THUMB      = 100      # thumbnail size for mosaics
GRID       = 22       # grid for mosaic snapping (>= sqrt(N))
MARGIN     = 64       # padding around mosaics
CAPTION    = "100 Images • Same Prompt • Stochastic Sampling Variation"
CANVAS     = (2000, 2200)   # (W,H) for variation map
RANDOM_SEED= 42

# Cluster panel settings
MAX_CLUSTERS        = 6      # show up to this many clusters
THUMBS_PER_CLUSTER  = 9      # thumbnails per cluster panel
PANEL_COLUMNS       = 3      # layout inside each cluster panel

# Palette strip settings
PALETTE_STRIP_SIZE  = (2000, 200)  # (W,H)
PALETTE_SWATCHES    = 100          # one per image

# ---------------------------------------------------

rng = np.random.default_rng(RANDOM_SEED)

def load_images(pattern):
    paths = sorted(Path(".").glob(pattern))
    if not paths:
        print(f"No images matched pattern '{pattern}'.")
        sys.exit(1)
    return paths

def safe_open_rgb(p):
    img = Image.open(p).convert("RGB")
    return img

def try_load_font(pt=28):
    # Try common system fonts, fall back to default
    preferred = [
        "arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    for f in preferred:
        try:
            return ImageFont.truetype(f, pt)
        except:
            pass
    return ImageFont.load_default()

def text_size(draw, text, font):
    # Pillow >= 8: use textbbox; fallback to font.getsize
    try:
        bbox = draw.textbbox((0,0), text, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        return w, h
    except Exception:
        try:
            return font.getsize(text)
        except Exception:
            # safe fallback guess
            return (len(text) * 7, int(font.size * 1.2) if hasattr(font, "size") else 16)

def compute_embeddings_clip(paths):
    try:
        import torch, open_clip
        device = "cuda" if (hasattr(torch, "cuda") and torch.cuda.is_available()) else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
        model = model.to(device).eval()
        feats = []
        with torch.no_grad():
            for p in paths:
                im = preprocess(safe_open_rgb(p)).unsqueeze(0).to(device)
                f = model.encode_image(im)
                f = f / f.norm(dim=-1, keepdim=True)
                feats.append(f.cpu().numpy()[0])
        X = np.stack(feats)  # (N, D) unit-normalized
        return X
    except Exception as e:
        print(f"[WARN] CLIP embedding failed ({e}). Falling back to HSV features.")
        return None

def compute_embeddings_hsv(paths, bins=16):
    import cv2
    H = []
    for p in paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            rgb = np.array(safe_open_rgb(p))  # RGB
            bgr = rgb[:, :, ::-1]            # to BGR
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv],[0,1,2],None,[bins,bins,bins],[0,180,0,256,0,256]).flatten()
        hist = hist / (hist.sum() + 1e-9)
        H.append(hist)
    H = np.stack(H)
    H = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-9)
    return H

def layout_umap(X):
    try:
        import umap
    except Exception as e:
        print("UMAP not installed. Please `pip install umap-learn`.")
        sys.exit(1)
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.08, metric="cosine", random_state=RANDOM_SEED)
    Z = reducer.fit_transform(X)  # (N,2)
    mn = Z.min(0); mx = Z.max(0)
    span = np.where(mx>mn, mx-mn, 1)
    Z0 = (Z - mn) / span
    return Z0

def snap_to_grid(coords, grid_n):
    taken = set()
    placed = []
    def neighbors(gx, gy, r):
        for x in range(gx-r, gx+r+1):
            for y in (gy-r, gy+r):
                if 0 <= x < grid_n and 0 <= y < grid_n:
                    yield (x,y)
        for y in range(gy-r+1, gy+r):
            for x in (gx-r, gx+r):
                if 0 <= x < grid_n and 0 <= y < grid_n:
                    yield (x,y)
    for (x,y) in coords:
        gx = int(round(x*(grid_n-1)))
        gy = int(round(y*(grid_n-1)))
        if (gx,gy) not in taken:
            taken.add((gx,gy)); placed.append((gx,gy)); continue
        found = None
        for r in range(1, grid_n+grid_n):
            for cand in neighbors(gx,gy,r):
                if cand not in taken:
                    found = cand; break
            if found: break
        if found is None:
            free = [(i,j) for i in range(grid_n) for j in range(grid_n) if (i,j) not in taken] or [(gx,gy)]
            found = free[0]
        taken.add(found)
        placed.append(found)
    return placed

def compose_variation_map(paths, placed_cells, grid_n, thumb_px=THUMB, canvas=CANVAS, margin=MARGIN, caption=CAPTION):
    W,H = canvas
    bg = Image.new("RGB", (W,H), (255,255,255))
    draw = ImageDraw.Draw(bg)
    gx = np.linspace(margin, W-margin, grid_n)
    gy = np.linspace(margin, H-margin-80, grid_n)  # reserve ~80px for footer

    for p,(cx,cy) in zip(paths, placed_cells):
        x = int(gx[cx]); y = int(gy[cy])
        im = safe_open_rgb(p).copy()
        w,h = im.size; s = min(w,h)
        left = (w - s)//2; top = (h - s)//2
        im = im.crop((left, top, left+s, top+s)).resize((thumb_px, thumb_px), Image.LANCZOS)
        # subtle border for legibility
        tile = Image.new("RGB", (thumb_px+4, thumb_px+4), (255,255,255))
        tile.paste(im, (2,2))
        bg.paste(tile, (x - (thumb_px+4)//2, y - (thumb_px+4)//2))

    if caption:
        font = try_load_font(28)
        tw, th = text_size(draw, caption, font)
        draw.text(((W-tw)//2, H - margin - th//2), caption, fill=(0,0,0), font=font)
    return bg

def kmeans_cluster(X, k):
    # tiny wrapper around numpy k-means++
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, n_init="auto", random_state=RANDOM_SEED)
    labels = km.fit_predict(X)
    centers = km.cluster_centers_
    return labels, centers

def hdbscan_cluster(X):
    try:
        import hdbscan
    except Exception:
        return None
    lab = hdbscan.HDBSCAN(min_cluster_size=5, metric="euclidean").fit_predict(X)
    return lab

def compose_clusters_panel(paths, X, outfile):
    """
    Makes cats_clusters_panel.png
    - Use HDBSCAN if available; else fall back to KMeans (k<=MAX_CLUSTERS)
    - For each cluster, pick up to THUMBS_PER_CLUSTER images nearest the center
    - Lay clusters as rows; title each row "Cluster # (n)"
    """
    # Cluster
    labels = hdbscan_cluster(X)
    if labels is None or (labels >= 0).sum() == 0:
        # Fallback: KMeans
        k = min(MAX_CLUSTERS, max(2, int(np.sqrt(len(paths))//4)))
        labels, centers = kmeans_cluster(X, k)
        unique = list(range(k))
        centers_used = centers
    else:
        # For HDBSCAN, compute centers by mean of points per cluster
        unique = sorted([c for c in np.unique(labels) if c != -1])
        if not unique:
            # all noise; fall back to KMeans
            k = min(MAX_CLUSTERS, max(2, int(np.sqrt(len(paths))//4)))
            labels, centers = kmeans_cluster(X, k)
            unique = list(range(k))
            centers_used = centers
        else:
            centers_used = []
            for c in unique:
                centers_used.append(X[labels==c].mean(0))
            centers_used = np.stack(centers_used)

    # Limit to top clusters by size
    sizes = [(c, int((labels==c).sum())) for c in unique]
    sizes.sort(key=lambda t: t[1], reverse=True)
    top = sizes[:MAX_CLUSTERS]
    rows = len(top)
    if rows == 0:
        return

    # Layout
    thumb = 140
    hmargin, vmargin = 40, 60
    row_title_h = 36
    per_row_w = (thumb * PANEL_COLUMNS) + (hmargin * (PANEL_COLUMNS+1))
    W = per_row_w + 80
    row_h = row_title_h + vmargin + (thumb * math.ceil(THUMBS_PER_CLUSTER / PANEL_COLUMNS)) + vmargin
    H = rows * row_h + 60
    img = Image.new("RGB", (W, H), (255,255,255))
    draw = ImageDraw.Draw(img)
    title_font = try_load_font(30)

    y = 30
    for idx,(c, n) in enumerate(top):
        # Header
        header = f"Cluster {idx+1}  (n={n})"
        tw, th = text_size(draw, header, title_font)
        draw.text(((W - tw)//2, y), header, fill=(0,0,0), font=title_font)
        y0 = y + row_title_h

        # pick representatives closest to center
        center = centers_used[idx]
        inds = np.where(labels==c)[0]
        # cosine distance on L2-normalized features, else Euclidean
        if np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-3):
            d = 1 - (X[inds] @ center)
        else:
            d = np.linalg.norm(X[inds] - center, axis=1)
        order = inds[np.argsort(d)][:THUMBS_PER_CLUSTER]

        # paste grid
        x = (W - per_row_w)//2 + hmargin
        yy = y0 + vmargin
        for k,pi in enumerate(order):
            im = safe_open_rgb(paths[pi]).copy()
            w,h = im.size; s = min(w,h)
            im = im.crop(((w - s)//2, (h - s)//2, (w + s)//2, (h + s)//2)).resize((thumb, thumb), Image.LANCZOS)
            tile = Image.new("RGB", (thumb+4, thumb+4), (255,255,255))
            tile.paste(im, (2,2))
            img.paste(tile, (x, yy))
            x += thumb + hmargin
            if (k+1) % PANEL_COLUMNS == 0:
                x = (W - per_row_w)//2 + hmargin
                yy += thumb + vmargin

        y += row_h

    img.save(Path(OUTDIR) / "cats_clusters_panel.png", "PNG")
    print(f"Saved: {Path(OUTDIR) / 'cats_clusters_panel.png'}")

def compose_palette_strip(paths, outfile):
    """
    Makes cats_palette_strip.png — one swatch per image (avg color),
    arranged left->right for a clean, modern “palette” look.
    """
    W,H = PALETTE_STRIP_SIZE
    img = Image.new("RGB", (W,H), (255,255,255))
    draw = ImageDraw.Draw(img)
    n = len(paths)
    sw = W // PALETTE_SWATCHES
    # If > swatches, sample evenly
    indices = np.linspace(0, n-1, num=PALETTE_SWATCHES, dtype=int)

    x = 0
    for i in indices:
        im = safe_open_rgb(paths[i])
        arr = np.array(im).reshape(-1,3)
        color = tuple(np.mean(arr, axis=0).astype(np.uint8).tolist())
        draw.rectangle([x, 0, x+sw, H], fill=color, outline=None)
        x += sw
    # Thin top/bottom rules
    draw.line([0,0,W,0], fill=(0,0,0), width=1)
    draw.line([0,H-1,W,H-1], fill=(0,0,0), width=1)

    img.save(Path(OUTDIR) / "cats_palette_strip.png", "PNG")
    print(f"Saved: {Path(OUTDIR) / 'cats_palette_strip.png'}")

def main():
    paths = load_images(PATTERN)
    print(f"Found {len(paths)} images.")
    N = len(paths)

    # --- Embeddings
    X = None
    if EMBED_MODE.lower() == "clip":
        X = compute_embeddings_clip(paths)
        if X is None:
            X = compute_embeddings_hsv(paths)
    else:
        X = compute_embeddings_hsv(paths)

    # --- Variation map
    Z = layout_umap(X)
    Zj = np.clip(Z + rng.normal(0, 0.01, Z.shape), 0, 1)
    grid_cells = snap_to_grid(Zj, GRID)
    W,H = CANVAS
    # map grid cells to pixel centers
    gx = np.linspace(MARGIN, W-MARGIN, GRID)
    gy = np.linspace(MARGIN, H-MARGIN-80, GRID)
    centers = [(int(gx[cx]), int(gy[cy])) for (cx,cy) in grid_cells]
    var_map = compose_variation_map(paths, grid_cells, GRID, thumb_px=THUMB, canvas=CANVAS, margin=MARGIN, caption=CAPTION)
    out1 = Path(OUTDIR) / "cats_variation_map.png"
    var_map.save(out1, "PNG")
    print(f"Saved: {out1}")

    # --- Clusters panel
    compose_clusters_panel(paths, X, Path(OUTDIR) / "cats_clusters_panel.png")

    # --- Palette strip
    compose_palette_strip(paths, Path(OUTDIR) / "cats_palette_strip.png")

if __name__ == "__main__":
    main()
