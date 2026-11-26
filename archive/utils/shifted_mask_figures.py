"""Palette and labels shared by shifted-ASM mask figures."""

from matplotlib.colors import BoundaryNorm, ListedColormap


COLORS = {1: "#e6edf4", 2: "#b6cee5", 3: "#9493bd", 4: "#4c96c5", 6: "#f2b04b", 9: "#d94a4a"}
LEVELS = [1, 2, 3, 4, 6, 9]
CMAP = ListedColormap([COLORS[k] for k in LEVELS])
NORM = BoundaryNorm([.5, 1.5, 2.5, 3.5, 5, 7.5, 10.5], len(LEVELS))
MODES = (("hard_boundary_1", "hard", 1, "Hard：境界重み 1"),
         ("hard_boundary_half", "hard", .5, "Hard：境界重み 1/2"),
         ("soft_delta_16", "soft", .5, "Soft：δ = 16"))
