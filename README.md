# Cat Variation (Substack Demo)

This demo requests the _same_ image prompt 100 times and shows how generative models produce different results.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your key
python generate_images.py
python make_mosaic.py
python visualize_variation.py #edit the top to toggle between the analysis modes
```

## Outputs

![10×10 mosaic](artifacts/mosaic_10x10.png)
![5×2 strip](artifacts/strip_5x2.png)

### License

Code in this repository is released under the [MIT License](./LICENSE).

Generated images and mosaics are shared under the
[Creative Commons Attribution 4.0 International License (CC-BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

© 2025 Rob Allegar — Liminal Blink Consulting
