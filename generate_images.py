# generate_images.py
from __future__ import annotations
from pathlib import Path
from dataclasses import asdict, dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
import base64, json, os, time, sys
from typing import Optional, List
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY not set (check your .env)")
client = OpenAI(api_key=api_key)

# ---- CONFIG ----
TOTAL = 100
CONCURRENCY = 1
MODEL = "gpt-image-1"
PROMPT = "a cute cat"
SIZE = "1024x1024"
QUALITY = "low"        # "low" | "medium" | "high"
MAX_RETRIES = 3

OUT_DIR = Path("out")
OUT_DIR.mkdir(exist_ok=True)

@dataclass
class RunMeta:
    total: int
    model: str
    prompt: str
    size: str
    quality: str
    created_at: float
    files: List[str]

def is_org_unverified_error(e: Exception) -> bool:
    msg = str(e)
    return "must be verified to use the model `gpt-image-1`" in msg

def generate_one(index: int) -> Optional[str]:
    """Generate a single image, save to disk, return filename or None."""
    fname = f"cat_{index:03}.png"
    fpath = OUT_DIR / fname

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = client.images.generate(
                model=MODEL,
                prompt=PROMPT,
                size=SIZE,
                quality=QUALITY,
            )
            b64 = r.data[0].b64_json
            fpath.write_bytes(base64.b64decode(b64))
            print(f"✅ saved {fname}")
            return fname
        except Exception as e:
            if is_org_unverified_error(e):
                print("\n🚫 Your org isn’t verified for gpt-image-1.\n"
                      "Go to platform.openai.com → Settings → Organization → General → Verify Organization.\n"
                      "Then wait ~15 minutes and re-run.\n")
                sys.exit(1)
                
            if attempt == MAX_RETRIES:
                print(f"❌ FAILED #{index}: {e}")
                return None
            backoff = 0.5 * (2 ** (attempt - 1))
            print(f"↻ retry {attempt}/{MAX_RETRIES} for #{index} in {backoff:.1f}s … ({e})")
            time.sleep(backoff)

def main():
    # Dispatch with limited concurrency
    order = list(range(1, TOTAL + 1))
    results: List[Optional[str]] = [None] * TOTAL

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        future_map = {pool.submit(generate_one, i): i for i in order}
        for fut in as_completed(future_map):
            i = future_map[fut]
            try:
                fname = fut.result()
                results[i - 1] = fname
            except Exception as e:
                print(f"Unhandled error on #{i}: {e}")

    # Build manifest in generation order (None means failed)
    files = [f for f in results if f is not None]
    meta = RunMeta(
        total=TOTAL,
        model=MODEL,
        prompt=PROMPT,
        size=SIZE,
        quality=QUALITY,
        created_at=time.time(),
        files=files,
    )
    (OUT_DIR / "manifest.json").write_text(json.dumps(asdict(meta), indent=2))
    print(f"📝 wrote manifest.json with {len(files)}/{TOTAL} files")

if __name__ == "__main__":
    main()
