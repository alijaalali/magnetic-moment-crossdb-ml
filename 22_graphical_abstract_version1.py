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
BG = "#eef2f7"
CARD = "#ffffff"

CANVAS_W = 19.0
CANVAS_H = 10.6
CW, GAP = 5.6, 0.95
X0 = (CANVAS_W - 3 * CW - 2 * GAP) / 2


def _crop_discovery():
    im = Image.open(os.path.join(FIGDIR, "fig2_crossdb_transfer_summary.png"))
    w, h = im.size
    crop = im.crop((0, 0, w // 2 - 40, h))
    out = os.path.join(FIGDIR, "_crop_discovery_transfer_r2.png")
    crop.save(out)
    return out


def inset_image(ax, cx, cy, w, path, max_h=None):
    im = plt.imread(path)
    aspect = im.shape[0] / im.shape[1]
    h = w * aspect
    if max_h is not None and h > max_h:
        h = max_h
        w = h / aspect
    ax.imshow(im, extent=(cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2), zorder=4)
    border = plt.Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False,
                            edgecolor="#cbd5e0", linewidth=1.0, zorder=5)
    ax.add_patch(border)
    return h


def shadow_card(ax, cx, cy, w, h, header_color=None, header_h=0.58):
    shadow = FancyBboxPatch((cx - w / 2 + 0.08, cy - h / 2 - 0.08), w, h,
                             boxstyle="round,pad=0,rounding_size=0.2",
                             linewidth=0, facecolor="#9aa7b8", alpha=0.35, zorder=1)
    ax.add_patch(shadow)
    card = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                           boxstyle="round,pad=0,rounding_size=0.2",
                           linewidth=1.2, edgecolor="#d6dde5", facecolor=CARD, zorder=2)
    ax.add_patch(card)
    if header_color:
        top = cy + h / 2
        header_patch = FancyBboxPatch((cx - w / 2, top - header_h), w, header_h,
                                       boxstyle="round,pad=0,rounding_size=0.2",
                                       linewidth=0, facecolor=header_color, zorder=3)
        ax.add_patch(header_patch)
    return cy + h / 2


def header(ax, cx, top, text, color="white"):
    ax.text(cx, top - 0.3, text, fontsize=15, weight="bold", ha="center", va="center",
            color=color, zorder=4)


def body_text(ax, x, y, text, fontsize=9.8, color=DARK, ha="center", weight="normal", style="normal"):
    ax.text(x, y, text, fontsize=fontsize, color=color, ha=ha, va="center",
            weight=weight, style=style, zorder=4, wrap=True)


def divider(ax, cx, y, w, color="#cbd5e0"):
    ax.plot([cx - w / 2 + 0.3, cx + w / 2 - 0.3], [y, y], color=color, lw=1.2, zorder=4)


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
        ax.add_patch(Circle((xin, y), 0.05, facecolor=color, edgecolor="black", lw=0.5, zorder=5))
    for y in hid_y:
        ax.add_patch(Circle((xhid, y), 0.05, facecolor="#fdae61", edgecolor="black", lw=0.5, zorder=5))
    for y in out_y:
        ax.add_patch(Circle((xout, y), 0.06, facecolor="#d6604d", edgecolor="black", lw=0.5, zorder=5))


def named_box(ax, cx, cy, w, h, name, sub, color):
    box = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                          boxstyle="round,pad=0,rounding_size=0.08",
                          linewidth=1.0, edgecolor="black", facecolor=color, zorder=4)
    ax.add_patch(box)
    ax.text(cx, cy + 0.08, name, fontsize=10.5, weight="bold", ha="center", va="center",
            color="white", zorder=5)
    ax.text(cx, cy - 0.17, sub, fontsize=8, ha="center", va="center", color="white", zorder=5)


def build():
    path_input = os.path.join(FIGDIR, "fig1_dataset_overview.png")
    path_method = os.path.join(FIGDIR, "fig8_multimodel_panel.png")
    path_discovery = _crop_discovery()

    fig, ax = plt.subplots(figsize=(CANVAS_W, CANVAS_H))
    ax.set_xlim(0, CANVAS_W)
    ax.set_ylim(0, CANVAS_H)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    ax.text(CANVAS_W / 2, CANVAS_H - 0.55,
            "Does on-site Hubbard-U treatment break cross-database magnetic-moment ML?",
            fontsize=16.5, weight="bold", ha="center", va="center", color=DARK)

    card_h = 7.9
    card_cy = 1.35 + card_h / 2
    centers = [X0 + CW / 2, X0 + CW + GAP + CW / 2, X0 + 2 * (CW + GAP) + CW / 2]

    # ---------------- INPUT card ----------------
    cx = centers[0]
    top = shadow_card(ax, cx, card_cy, CW, card_h, header_color="#2166ac")
    header(ax, cx, top, "INPUT")
    named_box(ax, cx - 1.15, top - 1.15, 2.0, 0.65, "Materials Project", "101,021 entries, +U", "#2166ac")
    named_box(ax, cx + 1.15, top - 1.15, 2.0, 0.65, "JARVIS-DFT", "88,811 entries, no +U", "#b2182b")
    body_text(ax, cx, top - 1.85, "Two independently computed DFT\ndatabases, same property, different\n$+U$ convention",
              fontsize=9, color=MUTED)
    divider(ax, cx, top - 2.35, CW)
    body_text(ax, cx, top - 2.85, "189,832 total entries", fontsize=12.5, weight="bold")
    divider(ax, cx, top - 3.35, CW)
    inset_image(ax, cx, top - 4.7, 4.9, path_input)
    divider(ax, cx, top - 6.55, CW)
    body_text(ax, cx, top - 7.0, "1,031-compound experimental NEMAD\nset used as independent corroboration",
              fontsize=8.8, color=MUTED)

    # ---------------- METHOD card ----------------
    cx = centers[1]
    top = shadow_card(ax, cx, card_cy, CW, card_h, header_color="#d4a017")
    header(ax, cx, top, "METHOD")
    node_network_icon(ax, cx, top - 1.25, 2.8, 1.2)
    body_text(ax, cx, top - 2.1, "Composition-only (Magpie) GBM,\n26 independent model families benchmarked",
              fontsize=9.3)
    divider(ax, cx, top - 2.6, CW)
    body_text(ax, cx, top - 3.1, "Zero-shot transfer tested\nin both directions", fontsize=10, weight="bold")
    divider(ax, cx, top - 3.6, CW)
    inset_image(ax, cx, top - 5.3, 4.9, path_method, max_h=3.3)
    divider(ax, cx, top - 7.0, CW)
    body_text(ax, cx, top - 7.45, "Domain-adversarial network, multi-task\ntraining, targeted labeling, UQ abstention",
              fontsize=8.8, color=MUTED)

    # ---------------- DISCOVERY card ----------------
    cx = centers[2]
    top = shadow_card(ax, cx, card_cy, CW, card_h, header_color="#b2182b")
    header(ax, cx, top, "DISCOVERY")
    body_text(ax, cx, top - 1.15, "$R^2$ collapses from 0.86 in-distribution\nto 0.01 on zero-shot transfer",
              fontsize=9.6, weight="bold")
    body_text(ax, cx, top - 1.95, "Error concentrates in correlated-electron\ntransition-metal compounds, where $+U$\ntreatment differs between the databases",
              fontsize=8.8, color=MUTED)
    divider(ax, cx, top - 2.5, CW)
    body_text(ax, cx, top - 3.0, "Declining the 50% most uncertain\npredictions cuts retained error by 73%",
              fontsize=10, weight="bold")
    divider(ax, cx, top - 3.5, CW)
    inset_image(ax, cx, top - 5.2, 2.85, path_discovery)
    divider(ax, cx, top - 7.0, CW)
    body_text(ax, cx, top - 7.45, "Database-identity-aware multi-task\ntraining lowers error by 16%", fontsize=8.8, color=MUTED)

    # arrows between cards
    for c1, c2 in zip(centers[:-1], centers[1:]):
        arr = FancyArrowPatch((c1 + CW / 2 + 0.12, card_cy), (c2 - CW / 2 - 0.12, card_cy),
                               arrowstyle="-|>", mutation_scale=22, color="#4a5568", lw=2.2, zorder=6)
        ax.add_patch(arr)

    # bottom ribbon
    ribbon_w = centers[2] + CW / 2 - (centers[0] - CW / 2)
    ribbon_x0 = centers[0] - CW / 2
    ribbon = FancyBboxPatch((ribbon_x0, 0.35), ribbon_w, 0.9, boxstyle="round,pad=0,rounding_size=0.1",
                             linewidth=0, facecolor="#1a365d", zorder=4)
    ax.add_patch(ribbon)
    ax.text(CANVAS_W / 2, 0.8, "A target-definition mismatch, not covariate shift, drives"
                               " cross-database magnetic-moment transfer failure", fontsize=12.3,
            weight="bold", ha="center", va="center", color="white", zorder=5)

    ax.add_patch(plt.Rectangle((0.12, 0.12), CANVAS_W - 0.24, CANVAS_H - 0.24,
                                fill=False, edgecolor="black", lw=1.6, zorder=1000))

    fig.savefig(os.path.join(FIGDIR, "graphical_abstract_Version1.png"), dpi=280, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    fig.savefig(os.path.join(FIGDIR, "graphical_abstract_Version1.pdf"), bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print("saved graphical_abstract_Version1.png/.pdf")


if __name__ == "__main__":
    build()
