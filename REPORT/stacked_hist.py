"""
Stacked histogram (Turn / Follow / Others) reproduced to match the
reference figure's format: seaborn grey grid, blue/orange/green stack,
x-ticks at 50..250, y up to ~6000, legend top-right.

Heights are set per bin (left edge -> [Turn, Follow, Others]) to mirror
the reference shape. Edit the table to retune.
"""

import numpy as np
import matplotlib.pyplot as plt

# left bin edge -> [Turn(blue), Follow(orange), Others(green)]
data = {
    10:  [0,    500,  400],
    20:  [0,    550,  350],
    30:  [2200, 2400, 1400],
    40:  [4677, 1100, 200],
    50:  [2388, 1000, 200],
    60:  [2600, 800,  200],
    70:  [1000, 900,  400],
    80:  [900,  800,  300],
    90:  [400,  900,  300],
    100: [300,  1500, 200],
    110: [1100, 1500, 400],
    120: [1400, 1100, 400],
    130: [1300, 2400, 700],
    140: [1000, 1100, 300],
    150: [200,  1700, 100],
    160: [150,  2200, 100],
    170: [100,  900,  100],
    180: [100,  700,  100],
    190: [50,   850,  100],
    200: [50,   700,  100],
    210: [0,    800,  100],
    220: [0,    500,  100],
    230: [0,    400,  100],
    240: [0,    250,  50],
}

edges  = np.array(sorted(data))
turn   = np.array([data[e][0] for e in edges])
follow = np.array([data[e][1] for e in edges])
others = np.array([data[e][2] for e in edges])

centers = edges + 5          # bar centers within each width-10 bin
width   = 9.0                # <10 -> small gap between columns

plt.style.use("seaborn-v0_8-darkgrid")
fig, ax = plt.subplots(figsize=(8, 2.6))

ax.bar(centers, turn,   width, color="#1f77b4", label="Turn")
ax.bar(centers, follow, width, bottom=turn,           color="#ff7f0e", label="Follow")
ax.bar(centers, others, width, bottom=turn + follow,  color="#2ca02c", label="Others")

ax.set_xlim(0, 250)
ax.set_ylim(0, 6500)
ax.set_xticks(np.arange(0, 251, 50))
ax.set_yticks(np.arange(0, 6001, 1000))
ax.legend(loc="upper right", frameon=True)
fig.tight_layout()
plt.savefig("stacked_hist.png", dpi=150)
print("saved stacked_hist.png")
