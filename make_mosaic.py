# make_mosaic.py
from __future__ import annotations
from pathlib import Path
from typing import List
from PIL import Image, ImageDraw

OUT_DIR = Path("out")
ART_DIR = Path("artifacts")
ART_DIR.mkdir(exist_ok=True)

# ---- Mosaic config ----
GRID_COLS = 10
GRID_ROWS = 10
TILE = 256           # each tile resized to 256×256
PADDING = 6          # gap between tiles
BG_COLOR = (245, 245, 245)

# ---- Strip config (first 10 images)
STRIP_COLS = 5
STRIP_ROWS = 2
STRIP_TILE = 256
STRIP_PADDING = 10
STRIP_BG = (250, 250, 250)

def load_manifest() -> List[str]:
    import json
    mpath = OUT_DIR / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError("manifest.json not found. Run generate_images.py first.")
    data = json.loads(mpath.read_text())
    return data["files"]

def build_grid(image_paths: List[Path], cols: int, rows: int, tile: int, pad: int, bg: tuple, out_path: Path):
    width  = cols * tile + (cols + 1) * pad
    height = rows * tile + (rows + 1) * pad
    canvas = Image.new("RGB", (width, height), bg)

    i = 0
    for r in range(rows):
        for c in range(cols):
            if i >= len(image_paths): break
            x = pad + c * (tile + pad)
            y = pad + r * (tile + pad)
            with Image.open(image_paths[i]) as im:
                im = im.convert("RGB").resize((tile, tile), Image.LANCZOS)
                canvas.paste(im, (x, y))
            i += 1

    canvas.save(out_path)
    print(f"🖼️  saved {out_path}")

def main():
    names = load_manifest()
    paths = [OUT_DIR / n for n in names if (OUT_DIR / n).exists()]

    # 10x10 mosaic of up to first 100 images (generation order preserved)
    grid_100 = paths[: GRID_COLS * GRID_ROWS]
    build_grid(
        image_paths=grid_100,
        cols=GRID_COLS,
        rows=GRID_ROWS,
        tile=TILE,
        pad=PADDING,
        bg=BG_COLOR,
        out_path=ART_DIR / "mosaic_10x10.png",
    )

    # 5x2 strip using first 10 images
    strip_10 = paths[: STRIP_COLS * STRIP_ROWS]
    build_grid(
        image_paths=strip_10,
        cols=STRIP_COLS,
        rows=STRIP_ROWS,
        tile=STRIP_TILE,
        pad=STRIP_PADDING,
        bg=STRIP_BG,
        out_path=ART_DIR / "strip_5x2.png",
    )

if __name__ == "__main__":
    main()
