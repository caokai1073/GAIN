"""Figure 1: GAIN core architecture — additive residual decomposition.
No graph, no pretrain. Two panels: task + model.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Ellipse

# ── Palette ────────────────────────────────────────────────────────────────
CA   = "#C0392B"   # gene A — red
CB   = "#2471A3"   # gene B — blue
CENC = "#1A5276"   # encoder — dark blue
CS   = "#1E8449"   # single head — green
CI   = "#B7770D"   # inter head — amber
CO   = "#6C3483"   # output — purple
CT   = "#1C2833"   # text

def rbox(ax, x, y, w, h, fc="#F8F9FA", ec="#AAAAAA", lw=1.4, r=0.02, zo=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        fc=fc, ec=ec, lw=lw, zorder=zo))

def arr(ax, x0, y0, x1, y1, color=CT, lw=1.6, rad=0.0, zo=3, style="-|>"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                        connectionstyle=f"arc3,rad={rad}"), zorder=zo)

def plus_node(ax, x, y, r=0.036):
    ax.add_patch(plt.Circle((x, y), r, fc="white", ec=CT, lw=2.0, zorder=5))
    ax.text(x, y, "+", ha="center", va="center",
            fontsize=16, color=CT, fontweight="bold", zorder=6)

def feat_box(ax, x, y, w, h, color, label, sublabel=""):
    rbox(ax, x, y, w, h, fc=color+"22", ec=color, lw=2.0, r=0.015, zo=3)
    ax.text(x + w/2, y + h/2 + (0.018 if sublabel else 0),
            label, ha="center", va="center",
            fontsize=10, fontweight="bold", color=color)
    if sublabel:
        ax.text(x + w/2, y + h/2 - 0.022, sublabel, ha="center", va="center",
                fontsize=7.5, color=color, style="italic")

# ── Figure: 2 panels ───────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 6.0), facecolor="white")
ax_a = fig.add_axes([0.01, 0.04, 0.26, 0.92])
ax_b = fig.add_axes([0.29, 0.04, 0.70, 0.92])
for ax in (ax_a, ax_b):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

def plabel(ax, t):
    ax.text(0.02, 0.97, t, transform=ax.transAxes,
            fontsize=15, fontweight="bold", va="top", color=CT)

# ═══════════════════════════════════════════════════════════════════
# PANEL A — Task
# ═══════════════════════════════════════════════════════════════════
plabel(ax_a, "a")
ax_a.text(0.50, 0.955, "Task", ha="center", va="top",
          fontsize=11, fontweight="bold", color=CT)

# Cell
cell = Ellipse((0.50, 0.800), 0.74, 0.255,
               fc="#FEF9E7", ec="#F39C12", lw=2.0, zorder=1)
ax_a.add_patch(cell)
nuc = Ellipse((0.50, 0.800), 0.26, 0.120,
              fc="#FDEBD0", ec="#E67E22", lw=1.4, zorder=2)
ax_a.add_patch(nuc)
ax_a.text(0.50, 0.800, "nucleus", ha="center", va="center",
          fontsize=7, color="#784212", style="italic")
for xi, lbl, col in [(0.23, "gRNA-A", CA), (0.77, "gRNA-B", CB)]:
    ax_a.annotate("", xy=(xi, 0.808), xytext=(xi, 0.887),
                  arrowprops=dict(arrowstyle="-|>", color=col, lw=2.0), zorder=5)
    ax_a.text(xi, 0.910, lbl, ha="center", fontsize=8.5,
              fontweight="bold", color=col)

ax_a.annotate("", xy=(0.50, 0.638), xytext=(0.50, 0.670),
              arrowprops=dict(arrowstyle="-|>", color="#888888", lw=1.4), zorder=4)

# Expression strip
sx0, sy, sw, sh = 0.06, 0.570, 0.88, 0.062
n = 22
rng = np.random.default_rng(7)
vals = np.clip(rng.normal(0, 1, n), -2.2, 2.2)
rdbu = plt.cm.RdBu_r; nc = plt.Normalize(-2.2, 2.2)
for j, v in enumerate(vals):
    ax_a.add_patch(mpatches.Rectangle(
        (sx0 + j*sw/n, sy), sw/n - 0.002, sh,
        fc=rdbu(nc(v)), ec="none", zorder=2))
rbox(ax_a, sx0, sy, sw, sh, fc="none", ec="#AAAAAA", lw=0.8, r=0.005)
ax_a.text(0.50, sy - 0.026, "5,041 genes", ha="center",
          fontsize=7.5, color="#888888")

ax_a.plot([0.05, 0.95], [0.518, 0.518], color="#DDDDDD", lw=1.0, ls="--")
ax_a.text(0.50, 0.502, "Combinatorial screen",
          ha="center", fontsize=9, fontweight="bold", color=CT)

# Matrix
ng = 5; csz = 0.088
mx0, my0 = 0.09, 0.110
genes = ["g₁","g₂","g₃","g₄","g₅"]
for i in range(ng):
    for j in range(ng):
        fc = ("#AED6F1" if i==j
              else "#FADBD8" if abs(i-j)==1
              else "#EBEDEF")
        ax_a.add_patch(mpatches.Rectangle(
            (mx0+j*csz, my0+(ng-1-i)*csz), csz-0.007, csz-0.007,
            fc=fc, ec="#CCCCCC", lw=0.7, zorder=2))
        if i!=j and abs(i-j)>1:
            ax_a.text(mx0+(j+0.5)*csz-0.004,
                      my0+(ng-0.5-i)*csz-0.004,
                      "?", ha="center", va="center",
                      fontsize=7.5, color="#BBBBBB")
for k, g in enumerate(genes):
    ax_a.text(mx0+(k+0.5)*csz-0.004, my0-0.022,
              g, ha="center", fontsize=7.5, color=CT)
    ax_a.text(mx0-0.030, my0+(ng-0.5-k)*csz-0.004,
              g, va="center", ha="right", fontsize=7.5, color=CT)

for ki,(fc,lbl) in enumerate([
        ("#AED6F1","Single"),("#FADBD8","Combo (meas.)"),("#EBEDEF","? Predict")]):
    lx = 0.04 + ki*0.305
    ax_a.add_patch(mpatches.Rectangle((lx,0.024),0.07,0.025,fc=fc,ec="#AAAAAA",lw=0.6))
    ax_a.text(lx+0.077, 0.037, lbl, va="center", fontsize=6.8, color=CT)

# ═══════════════════════════════════════════════════════════════════
# PANEL B — Core model: additive residual decomposition
# ═══════════════════════════════════════════════════════════════════
plabel(ax_b, "b")
ax_b.text(0.50, 0.960, "Additive-Residual Decomposition",
          ha="center", va="top", fontsize=12, fontweight="bold", color=CT)

# ── Input features ─────────────────────────────────────────────────
FW, FH = 0.105, 0.065
FX = 0.040
YA, YB = 0.740, 0.310
feat_box(ax_b, FX, YA-FH/2, FW, FH, CA, "Gene A", "PCA 128-d")
feat_box(ax_b, FX, YB-FH/2, FW, FH, CB, "Gene B", "PCA 128-d")

# ── Shared MLP Encoder ─────────────────────────────────────────────
EX, EW, EH = 0.195, 0.155, 0.520
EY = (YA+YB)/2 - EH/2   # centered between A and B
rbox(ax_b, EX, EY, EW, EH, fc="#EBF5FB", ec=CENC, lw=2.2, r=0.020, zo=2)
ax_b.text(EX+EW/2, EY+EH-0.022, "Shared\nEncoder",
          ha="center", va="top", fontsize=10, fontweight="bold", color=CENC)
ax_b.text(EX+EW/2, EY+EH-0.095, "(MLP, 2 layers)",
          ha="center", va="top", fontsize=8, color=CENC)

# Encoder internal stack
for li,(ly,ltxt) in enumerate([(EY+EH-0.200,"Dense + ReLU"),
                                (EY+EH-0.330,"Dense + ReLU")]):
    rbox(ax_b, EX+0.015, ly, EW-0.030, 0.080,
         fc="#D6EAF8", ec=CENC, lw=0.9, r=0.010, zo=3)
    ax_b.text(EX+EW/2, ly+0.040, ltxt,
              ha="center", va="center", fontsize=8, color=CENC)

# Arrows: input → encoder
arr(ax_b, FX+FW, YA, EX, YA, color=CA, lw=2.0)
arr(ax_b, FX+FW, YB, EX, YB, color=CB, lw=2.0)

# ── Embedding boxes H[A], H[B] ─────────────────────────────────────
HX = EX + EW + 0.030
HW, HH = 0.090, 0.068

for hy, hc, hlbl in [(YA, CA, "H[A]"), (YB, CB, "H[B]")]:
    rbox(ax_b, HX, hy-HH/2, HW, HH,
         fc=hc+"22", ec=hc, lw=1.8, r=0.012, zo=3)
    ax_b.text(HX+HW/2, hy, hlbl, ha="center", va="center",
              fontsize=10, fontweight="bold", color=hc)
    arr(ax_b, EX+EW, hy, HX, hy, color=hc, lw=1.8)

MID_Y = (YA + YB) / 2

# ── Single heads ───────────────────────────────────────────────────
SX = HX + HW + 0.065
SW, SH = 0.115, 0.078

for hy, dlbl in [(YA, "δ̂(A)"), (YB, "δ̂(B)")]:
    rbox(ax_b, SX, hy-SH/2, SW, SH,
         fc=CS+"18", ec=CS, lw=1.8, r=0.014, zo=3)
    ax_b.text(SX+SW/2, hy, "single_head",
              ha="center", va="center", fontsize=9,
              fontweight="bold", color=CS)
    arr(ax_b, HX+HW, hy, SX, hy, color=CS, lw=1.6)
    ax_b.text(SX+SW+0.016, hy, dlbl,
              ha="left", va="center",
              fontsize=12, fontweight="bold", color=CS)

# Seen-gene shortcut: dashed box bypass (horizontal line above/below single_head)
for hy, yoff, rad_ in [(YA, +0.115, 0.45), (YB, -0.115, -0.45)]:
    # dashed arc from H embedding, bypassing single_head, to its output
    ax_b.annotate("", xy=(SX+SW+0.012, hy), xytext=(HX+HW*0.6, hy),
        arrowprops=dict(arrowstyle="->", color=CS, lw=1.5,
                        linestyle="dashed",
                        connectionstyle=f"arc3,rad={rad_}"), zorder=4)
    ax_b.text((HX+HW*0.6 + SX+SW+0.012)/2, hy + yoff,
              "seen in train → use measured δ(g)",
              ha="center", va="center", fontsize=7.5,
              color=CS, style="italic",
              bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))

# ── Inter head ─────────────────────────────────────────────────────
IX = SX; IW, IH = 0.115, 0.090

MX = HX + HW/2 + 0.008
for hy in [YA, YB]:
    ax_b.plot([HX+HW/2, MX, MX, IX],
              [hy, hy, MID_Y, MID_Y],
              color=CI, lw=1.8, zorder=2, solid_capstyle="round")
arr(ax_b, MX+0.001, MID_Y, IX, MID_Y, color=CI, lw=1.6)

rbox(ax_b, IX, MID_Y-IH/2, IW, IH,
     fc=CI+"22", ec=CI, lw=1.8, r=0.014, zo=3)
ax_b.text(IX+IW/2, MID_Y+0.014, "inter_head",
          ha="center", va="center", fontsize=9,
          fontweight="bold", color=CI)
ax_b.text(IX+IW/2, MID_Y-0.022,
          "[H[A]+H[B], H[A]⊙H[B]]",
          ha="center", va="center", fontsize=7,
          color=CI, style="italic")
ax_b.text(SX+SW+0.016, MID_Y, "r(A,B)",
          ha="left", va="center",
          fontsize=12, fontweight="bold", color=CI)
arr(ax_b, SX+IW, MID_Y, SX+SW+0.012, MID_Y, color=CI, lw=1.6)

# ── Summation ──────────────────────────────────────────────────────
# Labels end around SX+SW+0.064 — spine just after
SPINE_X = SX + SW + 0.092
PX      = SPINE_X + 0.048
plus_node(ax_b, PX, MID_Y)

# Vertical spine collecting all three outputs
ax_b.plot([SPINE_X]*2, [YB, YA], color="#AAAAAA", lw=1.6, zorder=2)
# Colored horizontal stubs from label endpoints to spine
STUB_X = SX + SW + 0.074
for gy, col in [(YA, CS), (MID_Y, CI), (YB, CS)]:
    ax_b.plot([STUB_X, SPINE_X], [gy, gy], color=col, lw=2.0, zorder=3)
# Arrow from spine → plus node
ax_b.annotate("", xy=(PX-0.034, MID_Y), xytext=(SPINE_X, MID_Y),
              arrowprops=dict(arrowstyle="-|>", color=CO, lw=2.2), zorder=4)

# Output
OUTX = PX + 0.036
arr(ax_b, OUTX, MID_Y, OUTX+0.062, MID_Y, color=CO, lw=2.8)
ax_b.text(OUTX+0.068, MID_Y+0.034, "Δ̂(A,B)",
          ha="left", va="center",
          fontsize=14, fontweight="bold", color=CO)
ax_b.text(OUTX+0.068, MID_Y-0.032, "∈ ℝ⁵⁰⁴¹",
          ha="left", va="center", fontsize=9, color=CO)

# ── Core equation (center-bottom) ─────────────────────────────────
ax_b.text(0.50, 0.045,
    r"$\hat{\Delta}(A,B)\ =\ \hat{\delta}(A)\ +\ \hat{\delta}(B)\ +\ r(A,B)$",
    ha="center", va="bottom", fontsize=13, color=CT,
    bbox=dict(boxstyle="round,pad=0.40", fc="#F4ECF7", ec=CO, lw=1.8))
ax_b.text(0.50, 0.028,
    "single A       single B       interaction residual",
    ha="center", va="bottom", fontsize=8.5, color="#666666", style="italic")

# ── Save ───────────────────────────────────────────────────────────
plt.savefig("/data/shared/Perturb/gain/figures/figure1_draft.png", dpi=200,
            bbox_inches="tight", facecolor="white")
print("Saved.")
plt.show()
