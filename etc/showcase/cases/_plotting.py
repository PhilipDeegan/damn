"""what the cases' plots share: matplotlib without a display, one style"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# the series' colours, in this order (validated for colour vision deficiencies on white, up to 3
#  lines together); maps: one hue light to dark for magnitudes, two hues about a grey 0 for signs
SERIES = ["#257de0", "#f47230", "#00b894"]
MAGNITUDE_MAP = "Blues"
SIGNED_MAP = "RdBu_r"

plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "axes.grid": True,
                     "grid.alpha": 0.3, "grid.color": "#999999", "font.size": 10,
                     "lines.linewidth": 2, "axes.prop_cycle": matplotlib.cycler(color=SERIES),
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, out, name):
    fig.savefig(out / name)
    plt.close(fig)
    return name
