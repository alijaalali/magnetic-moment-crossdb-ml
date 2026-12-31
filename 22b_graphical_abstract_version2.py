import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

FIGDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "17th - MagneticMoment-CrossDB-ML-project", "figures")

DARK = "#1a202c"
MUTED = "#4a5568"


def _crop_discovery():
    im = Image.open(os.path.join(FIGDIR, "fig2_crossdb_transfer_summary.png"))
    w, h = im.size
    crop = im.crop((0, 0, w // 2 - 40, h))
    out = os.path.join(FIGDIR, "_crop_discovery_transfer_r2_v2.png")
    crop.save(out)
    return out


def shadow_card(ax, cx, cy, w, h, facecolor="white", header_color=None, header_h=0.55):
    shadow = FancyBboxPatch((cx - w / 2 + 0.06, cy - h / 2 - 0.06), w, h,
                             boxstyle="round,pad=0,rounding_size=0.12",
                             linewidth=0, facecolor="#00000022", zorder=1)
    ax.add_patch(shadow)
    card = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                           boxstyle="round,pad=0,rounding_size=0.12",
                           linewidth=1.0, edgecolor="#cbd5e0", facecolor=facecolor, zorder=2)
    ax.add_patch(card)
    if header_color:
        top = cy + h / 2
        header_patch = FancyBboxPatch((cx - w / 2, top - header_h), w, header_h,
                                       boxstyle="round,pad=0,rounding_size=0.12",
                                       linewidth=0, facecolor=header_color, zorder=3)
        ax.add_patch(header_patch)
    return cy + h / 2


def header(ax, cx, top, text, color="white"):
    ax.text(cx, top - 0.28, text, fontsize=14, weight="bold", ha="center", va="center",
            color=color, zorder=4)


def body_text(ax, x, y, text, fontsize=9.5, color=DARK, ha="center", weight="normal"):
    ax.text(x, y, text, fontsize=fontsize, color=color, ha=ha, va="center",
            weight=weight, zorder=4, wrap=True)


def divider(ax, cx, y, w, color="#e2e8f0"):
    ax.plot([cx - w / 2 + 0.15, cx + w / 2 - 0.15], [y, y], color=color, lw=1, zorder=4)


def named_box(ax, cx, cy, w, h, name, sub, color):
    box = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                          boxstyle="round,pad=0,rounding_size=0.06",
                          linewidth=1.0, edgecolor="black", facecolor=color, zorder=4)
    ax.add_patch(box)
    ax.text(cx, cy + 0.05, name, fontsize=9.5, weight="bold", ha="center", va="center",
            color="white", zorder=5)
    ax.text(cx, cy - 0.15, sub, fontsize=7.6, ha="center", va="center", color="white", zorder=5)


def node_network_icon(ax, cx, cy, w, h, color="#2166ac"):
    in_y = np.linspace(cy - h * 0.3, cy + h * 0.3, 3)
    hid_y = np.linspace(cy - h * 0.4, cy + h * 0.4, 4)
    out_y = np.linspace(cy - h * 0.15, cy + h * 0.15, 2)
    xin, xhid, xout = cx - w * 0.35, cx, cx + w * 0.35
    for y1 in in_y:
        for y2 in hid_y:
            ax.plot([xin, xhid], [y1, y2], color=color, alpha=0.25, lw=0.8, zorder=4)
    for y1 in hid_y:
        for y2 in out_y:
            ax.plot([xhid, xout], [y1, y2], color=color, alpha=0.25, lw=0.8, zorder=4)
    for y in in_y:
        ax.add_patch(Circle((xin, y), 0.045, facecolor=color, edgecolor="black", lw=0.5, zorder=5))
    for y in hid_y:
        ax.add_patch(Circle((xhid, y), 0.045, facecolor="#fdae61", edgecolor="black", lw=0.5, zorder=5))
    for y in out_y:
        ax.add_patch(Circle((xout, y), 0.055, facecolor="#d6604d", edgecolor="black", lw=0.5, zorder=5))


def inset_image(ax, cx, cy, w, h, path):
    im = plt.imread(path)
    extent = (cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2)
    ax.imshow(im, extent=extent, zorder=4, aspect="auto")
    ax.add_patch(plt.Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False,
                                edgecolor="#cbd5e0", lw=1.0, zorder=5))


def build():
    path_input = os.path.join(FIGDIR, "fig1_dataset_overview.png")
    path_method = os.path.join(FIGDIR, "fig8_multimodel_panel.png")
    path_discovery = _crop_discovery()

    fig = plt.figure(figsize=(16, 11))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 19)
    ax.set_ylim(0, 12.6)
    ax.axis("off")

    ax.text(9.5, 12.0, "Does on-site Hubbard-U treatment break cross-database magnetic-moment ML?",
            fontsize=15.5, weight="bold", ha="center", va="center", color=DARK)

    # ---- Top INPUT band (full width) ----
    band_cy, band_h, band_w = 9.6, 3.8, 17.8
    top = shadow_card(ax, 9.5, band_cy, band_w, band_h, header_color="#2166ac")
    header(ax, 9.5, top, "INPUT")

    col_centers = [3.6, 9.5, 15.4]
    named_box(ax, col_centers[0], top - 0.95, 2.7, 0.55, "Materials Project", "101,021 entries, +U", "#2166ac")
    body_text(ax, col_centers[0], top - 1.65, "Hubbard-$U$ applied to\nselected transition metals", fontsize=8.6)
    body_text(ax, col_centers[0], top - 2.35, "Composition-only Magpie\ndescriptors, no structure used",
              fontsize=8.1, color=MUTED)

    named_box(ax, col_centers[1], top - 0.95, 2.7, 0.55, "JARVIS-DFT", "88,811 entries, no +U", "#b2182b")
    body_text(ax, col_centers[1], top - 1.65, "No $+U$ correction by\ndocumented default", fontsize=8.6)
    body_text(ax, col_centers[1], top - 2.35, "1,031-compound NEMAD set\nused for independent corroboration",
              fontsize=8.1, color=MUTED)

    inset_image(ax, col_centers[2], top - 2.15, 3.2, 2.0, path_input)

    body_text(ax, 9.5, top - 3.4, "189,832 total entries across two independently computed DFT databases",
              fontsize=10.5, weight="bold")

    # ---- Forked arrows ----
    fork_y0 = band_cy - band_h / 2 - 0.05
    lower_cy = 4.425
    lower_h = 5.85
    lower_w = 8.4
    lower_centers = [4.9, 14.1]
    for cx2 in lower_centers:
        arr = FancyArrowPatch((9.5, fork_y0), (cx2, lower_cy + lower_h / 2 + 0.12),
                               arrowstyle="-|>", mutation_scale=22, color="#4a5568", lw=2,
                               connectionstyle="arc3,rad=0.0", zorder=6)
        ax.add_patch(arr)

    # ---- METHOD card (left, wide) ----
    cx = lower_centers[0]
    top_m = shadow_card(ax, cx, lower_cy, lower_w, lower_h, header_color="#d4a017")
    header(ax, cx, top_m, "METHOD")
    node_network_icon(ax, cx - 2.6, top_m - 1.0, 2.1, 1.0)
    body_text(ax, cx + 1.3, top_m - 1.0, "Composition-only GBM,\n26 model families\nbenchmarked, zero-shot\nin both directions", fontsize=8.3, ha="left")
    divider(ax, cx, top_m - 1.65, lower_w)
    body_text(ax, cx, top_m - 2.1, "A composition-grouped bootstrap 95% CI on the excess error\nexcludes zero in both transfer directions",
              fontsize=8.5)
    divider(ax, cx, top_m - 2.75, lower_w)
    inset_image(ax, cx, top_m - 4.25, 6.4, 2.05, path_method)
    divider(ax, cx, top_m - 5.4, lower_w)
    body_text(ax, cx, top_m - 5.75, "Domain-adversarial network, multi-task training, chemistry-targeted labeling, UQ abstention",
              fontsize=8.0, color=MUTED)

    # ---- DISCOVERY card (right, wide) ----
    cx = lower_centers[1]
    top_d = shadow_card(ax, cx, lower_cy, lower_w, lower_h, header_color="#b2182b")
    header(ax, cx, top_d, "DISCOVERY")
    body_text(ax, cx, top_d - 1.0, "$R^2$ collapses from 0.86 in-distribution to 0.01 on zero-shot transfer",
              fontsize=9.0, weight="bold")
    divider(ax, cx, top_d - 1.45, lower_w)
    inset_image(ax, cx, top_d - 2.95, 2.36, 2.6, path_discovery)
    divider(ax, cx, top_d - 4.35, lower_w)
    body_text(ax, cx, top_d - 4.9, "Error concentrates in correlated-electron transition-metal compounds,\nthe class where $+U$ treatment differs. Declining the 50% most uncertain\npredictions cuts retained error by 73%; multi-task training lowers error by 16%",
              fontsize=8.2)
    divider(ax, cx, top_d - 5.55, lower_w)
    body_text(ax, cx, top_d - 5.78, "A target-definition mismatch, not covariate shift, is the diagnosis",
              fontsize=8.8, weight="bold", color="#b2182b")

    # ---- bottom ribbon ----
    ribbon = FancyBboxPatch((0.6, 0.35), 17.8, 0.95, boxstyle="round,pad=0,rounding_size=0.08",
                             linewidth=0, facecolor="#1a365d", zorder=4)
    ax.add_patch(ribbon)
    ax.text(9.5, 0.82, "A target-definition mismatch, not covariate shift, drives"
                       " cross-database magnetic-moment transfer failure", fontsize=12.0,
            weight="bold", ha="center", va="center", color="white", zorder=5)

    ax.add_patch(plt.Rectangle((0.15, 0.15), 18.7, 12.3, fill=False, edgecolor="black", lw=1.5, zorder=1000))

    fig.savefig(os.path.join(FIGDIR, "graphical_abstract_Version2.png"), dpi=280, bbox_inches="tight")
    fig.savefig(os.path.join(FIGDIR, "graphical_abstract_Version2.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("saved graphical_abstract_Version2.png/.pdf")


if __name__ == "__main__":
    build()
