"""
generate_data.py  —  Tinta Skin Undertone Dataset Generator
Produces skin_undertone_dataset.csv with Fitzpatrick-balanced training data.

Run:  python generate_data.py
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

# ── Fitzpatrick type definitions ──────────────────────────────────────────────
# Each entry: (fitz_type, undertone, r_range, g_range, b_range, weight)
SKIN_SPECS = [
    # ── Type I  (very fair, always burns) ────────────────────────────────────
    (1, "Cool",    (220, 255), (195, 235), (185, 215), 200),
    (1, "Warm",    (225, 255), (200, 240), (175, 205), 200),
    (1, "Neutral", (220, 255), (198, 238), (180, 210), 200),
    # ── Type II  (fair) ───────────────────────────────────────────────────────
    (2, "Cool",    (210, 245), (180, 220), (170, 205), 250),
    (2, "Warm",    (215, 248), (185, 225), (155, 195), 250),
    (2, "Neutral", (210, 245), (182, 222), (162, 200), 250),
    # ── Type III  (medium) ────────────────────────────────────────────────────
    (3, "Cool",    (185, 225), (155, 195), (148, 185), 280),
    (3, "Warm",    (190, 228), (158, 198), (130, 168), 280),
    (3, "Neutral", (185, 225), (156, 196), (138, 176), 280),
    # ── Type IV  (olive / medium-dark) ───────────────────────────────────────
    (4, "Cool",    (155, 198), (125, 168), (118, 158), 280),
    (4, "Warm",    (158, 202), (128, 172), (100, 140), 280),
    (4, "Neutral", (155, 200), (126, 170), (108, 148), 280),
    # ── Type V  (brown) ───────────────────────────────────────────────────────
    (5, "Cool",    (110, 158), (80,  128), (75,  120), 280),
    (5, "Warm",    (115, 162), (82,  132), (60,  108), 280),
    (5, "Neutral", (110, 160), (81,  130), (68,  114), 280),
    # ── Type VI  (deep / darkest) ─────────────────────────────────────────────
    (6, "Cool",    (60,  110), (40,  88),  (38,  85),  250),
    (6, "Warm",    (62,  115), (42,  90),  (28,  72),  250),
    (6, "Neutral", (60,  112), (41,  89),  (33,  78),  250),
]

rows = []
for fitz, undertone, rr, gr, br, n in SKIN_SPECS:
    r_vals = RNG.integers(rr[0], rr[1] + 1, n)
    g_vals = RNG.integers(gr[0], gr[1] + 1, n)
    b_vals = RNG.integers(br[0], br[1] + 1, n)
    for r, g, b in zip(r_vals, g_vals, b_vals):
        # small gaussian jitter for realism
        r = int(np.clip(r + RNG.normal(0, 3), 0, 255))
        g = int(np.clip(g + RNG.normal(0, 3), 0, 255))
        b = int(np.clip(b + RNG.normal(0, 3), 0, 255))
        rows.append({"R": r, "G": g, "B": b,
                     "Fitzpatrick": fitz, "Undertone": undertone})

df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("skin_undertone_dataset.csv", index=False)

# ── Summary ───────────────────────────────────────────────────────────────────
print(f"✅  Generated {len(df):,} samples → skin_undertone_dataset.csv")
print("\nFitzpatrick distribution:")
print(df["Fitzpatrick"].value_counts().sort_index().to_string())
print("\nUndertone distribution:")
print(df["Undertone"].value_counts().to_string())
print("\nFitzpatrick × Undertone balance:")
print(df.groupby(["Fitzpatrick","Undertone"]).size().unstack(fill_value=0).to_string())
