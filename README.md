# Corner Compare

Print-level analysis and comparison of onchain card corner images (CORNER protocol).

## What It Does

Given CORNER txids (already aligned 900×900 images onchain), this tool:

1. **Fetches** images from WhatsonChain
2. **Extracts black channel** — LAB inversion = ink density map
3. **Detects screen angle** — FFT finds halftone screen angle (printing fingerprint)
4. **Extracts morphology** — per-region Hu moments, stroke width, ink density, NCC
5. **Compares** — pairwise NCC + screen angle + Hu distance across all indexed images

## Regions Analyzed

The 900×900 aligned frame is divided into regions:

| Region | Area | What's there |
|--------|------|-------------|
| `full` | entire frame | Everything |
| `art_border` | 50-520y, 50-850x | Inner decorative frame (print run fingerprint) |
| `code` | 350-500y, 200-700x | Card code text (printing quality) |
| `artwork` | 50-350y, 50-850x | Halftone artwork above code |
| `card_edge` | 650-900y, 0-900x | Physical card edge |

Primary comparison uses `art_border` — the decorative frame is identical across all cards in a set, so variations come from the printing process itself.

## Usage

```bash
# Index all CORNER images from ledger
python3 pipeline.py --index-all

# Process a single txid
python3 pipeline.py <txid>

# Compare a txid against all indexed
python3 pipeline.py <txid> --compare

# Standalone morphology on a local image
python3 morph.py <aligned.png> --output morph.json
```

## How It Differs from ROU Compare

| | ROU Compare | Corner Compare |
|--|------------|----------------|
| **Input** | Raw card photos (unaligned) | Pre-aligned 900×900 from CORNER protocol |
| **Alignment** | kanji-align (finds kanji character) | None needed (already aligned by corner-suite) |
| **Target** | Single kanji character | Card corner (art border + code + edge) |
| **Regions** | Single crop (kanji area) | 5 regions per image |
| **Screen angle** | ✅ Same FFT module | ✅ Same FFT module (reused) |
| **Morphology** | Single region | Multi-region per image |

## Dependencies

- Python 3
- OpenCV (`pip install opencv-python`)
- NumPy (`pip install numpy`)
- SciPy (`pip install scipy`)

## License

MIT
