"""
Principal Component Analysis on Breast Cancer Dataset
Recreated using GSE5325 expression data

Plots included:
1. Relationship between GATA3 and XBP1
2. PCA direction visualization
3. Projection of samples on first principal component
"""

# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
# pyrefly: ignore [missing-import]
import matplotlib

matplotlib.use("Agg")

# --------------------------------------------------
# Load dataset
# --------------------------------------------------

gene_data = pd.read_csv("filtered.tsv/filtered.tsv", sep="\t")
er_status = pd.read_csv("class.tsv", header=None)[0].to_numpy()

print("Dataset shape:", gene_data.shape)
print("Total samples:", len(er_status))

# --------------------------------------------------
# Extract required genes
# --------------------------------------------------

gata3_exp = gene_data[" 4359"].values
xbp1_exp = gene_data[" 4404"].values

# ER groups
positive = er_status == 1
negative = er_status == 0

# --------------------------------------------------
# Figure A : Scatter Plot
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(6,5))

ax.scatter(
    gata3_exp[negative],
    xbp1_exp[negative],
    color="black",
    marker="s",
    s=28,
    label="ER Negative"
)

ax.scatter(
    gata3_exp[positive],
    xbp1_exp[positive],
    color="red",
    marker="s",
    s=28,
    label="ER Positive"
)

ax.set_xlabel("GATA3 Expression", fontsize=12)
ax.set_ylabel("XBP1 Expression", fontsize=12)

ax.legend(frameon=False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig("modified_fig1.png", dpi=150)

# --------------------------------------------------
# PCA Computation
# --------------------------------------------------

matrix_2d = np.column_stack((gata3_exp, xbp1_exp))

mean_centered = matrix_2d - matrix_2d.mean(axis=0)

covariance = np.cov(mean_centered.T)

eig_val, eig_vec = np.linalg.eig(covariance)

order = np.argsort(eig_val)[::-1]

eig_val = eig_val[order]
eig_vec = eig_vec[:, order]

first_pc = eig_vec[:, 0]

# Projection on PC1
pc1_projection = mean_centered @ first_pc

# --------------------------------------------------
# Figure B : PCA Directions
# --------------------------------------------------

fig2, ax2 = plt.subplots(figsize=(6,5))

ax2.scatter(
    gata3_exp[negative],
    xbp1_exp[negative],
    color="black",
    s=25
)

ax2.scatter(
    gata3_exp[positive],
    xbp1_exp[positive],
    color="red",
    s=25
)

center = matrix_2d.mean(axis=0)

scale = 4

pc1_start = center - scale * eig_vec[:,0]
pc1_end = center + scale * eig_vec[:,0]

pc2_start = center - scale * eig_vec[:,1]
pc2_end = center + scale * eig_vec[:,1]

ax2.plot(
    [pc1_start[0], pc1_end[0]],
    [pc1_start[1], pc1_end[1]],
    linewidth=2
)

ax2.plot(
    [pc2_start[0], pc2_end[0]],
    [pc2_start[1], pc2_end[1]],
    linewidth=2
)

ax2.text(pc1_end[0], pc1_end[1], "PC1")
ax2.text(pc2_end[0], pc2_end[1], "PC2")

ax2.set_xlabel("GATA3")
ax2.set_ylabel("XBP1")

plt.tight_layout()
plt.savefig("modified_fig2.png", dpi=150)

# --------------------------------------------------
# Figure C : Projection on PC1
# --------------------------------------------------


fig3, ax3 = plt.subplots(figsize=(7,4))

# Flip PC1 direction if needed
if pc1_projection[positive].mean() < pc1_projection[negative].mean():
    pc1_projection = -pc1_projection

# Y-axis positions
y_map = {
    "ER+": 1,
    "ER-": 2,
    "All": 3
}

# ----- ALL ROW -----
ax3.scatter(
    pc1_projection[negative],
    np.full(sum(negative), y_map["All"]),
    color="black",
    marker="s",
    s=20
)

ax3.scatter(
    pc1_projection[positive],
    np.full(sum(positive), y_map["All"]),
    color="red",
    marker="s",
    s=20
)

# ----- ER- ROW -----
ax3.scatter(
    pc1_projection[negative],
    np.full(sum(negative), y_map["ER-"]),
    color="black",
    marker="s",
    s=20
)

# ----- ER+ ROW -----
ax3.scatter(
    pc1_projection[positive],
    np.full(sum(positive), y_map["ER+"]),
    color="red",
    marker="s",
    s=20
)

# Horizontal separator lines
ax3.axhline(1.5, color="gray", linewidth=1)
ax3.axhline(2.5, color="gray", linewidth=1)

# Labels
ax3.set_yticks([1,2,3])
ax3.set_yticklabels(["ER+", "ER−", "All"], fontsize=12)

ax3.set_xlabel("Projection onto PC1", fontsize=14)

# Style cleanup
ax3.spines["top"].set_visible(False)
ax3.spines["right"].set_visible(False)
ax3.spines["left"].set_visible(False)

ax3.tick_params(left=False)

ax3.set_ylim(0.4, 3.6)

plt.tight_layout()
plt.savefig("modified_fig3.png", dpi=150)

print("Corrected Figure 3 saved.")