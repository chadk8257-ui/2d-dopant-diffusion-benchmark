import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['axes.unicode_minus'] = False

# 1. 2D 히트맵 비교 (Initial vs Euler vs RK4 vs Monte Carlo)
h_init = np.loadtxt("results/heatmap_initial.csv", delimiter=",")
h_euler = np.loadtxt("results/heatmap_euler.csv", delimiter=",")
h_rk4 = np.loadtxt("results/heatmap_rk4.csv", delimiter=",")
h_mc = np.loadtxt("results/heatmap_mc.csv", delimiter=",")

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
titles = [
    "Initial Gaussian (t = 0)",
    "Explicit Euler (t = 0.002)",
    "RK4 Ground Truth (t = 0.002)",
    "Monte Carlo (P = 10^6)"
]
grids = [h_init, h_euler, h_rk4, h_mc]
vmax = h_rk4.max()

for ax, title, g in zip(axes, titles, grids):
    v = h_init.max() if "Initial" in title else vmax
    im = ax.imshow(g, extent=[0, 1, 0, 1], origin="lower", cmap="inferno", vmin=0, vmax=v)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("x (normalized)")
    ax.set_ylabel("y (normalized)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.savefig("results/fig1_heatmaps.png", dpi=300)
plt.close()

# 2. 격자 해상도 스케일링 (Euler vs RK4)
df_grid = pd.read_csv("results/grid_scaling.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

labels = [f"{n}x{n}" for n in df_grid["N"]]
x = np.arange(len(labels))
width = 0.35

bars1 = ax1.bar(x - width/2, df_grid["Euler_ms"], width, label="Explicit Euler", color="#3b82f6")
bars2 = ax1.bar(x + width/2, df_grid["RK4_ms"], width, label="RK4", color="#ef4444")
ax1.set_yscale("log")
ax1.set_xticks(x)
ax1.set_xticklabels(labels)
ax1.set_ylabel("Execution Time (ms, log scale)")
ax1.set_title("Execution Time by Grid Resolution", fontweight="bold")
ax1.legend()
ax1.grid(True, which="both", ls="--", alpha=0.4)

for bar in bars1:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height()*1.15, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)
for bar in bars2:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height()*1.15, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)

ax2.plot(labels, df_grid["Euler_Rel_L2_Error"], marker="o", linewidth=2, color="#10b981", label="Euler Relative L2 Error")
ax2.set_yscale("log")
ax2.set_ylabel("Relative L2 Error vs RK4 (log scale)")
ax2.set_title("Euler Convergence Error by Grid Resolution", fontweight="bold")
ax2.grid(True, which="both", ls="--", alpha=0.4)
for idx, val in enumerate(df_grid["Euler_Rel_L2_Error"]):
    ax2.annotate(f"{val:.2e}", (labels[idx], val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)

plt.tight_layout()
plt.savefig("results/fig2_grid_scaling.png", dpi=300)
plt.close()

# 3. 몬테카를로 입자 수 스케일링
df_mc = pd.read_csv("results/mc_scaling.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

ax1.plot(df_mc["Particles"], df_mc["MC_ms"], marker="s", linewidth=2, color="#8b5cf6", label="Measured Time (ms)")
ax1.set_xscale("log")
ax1.set_yscale("log")
ax1.set_xlabel("Number of Particles (P)")
ax1.set_ylabel("Execution Time (ms)")
ax1.set_title("Monte Carlo Execution Time Scaling O(P)", fontweight="bold")
ax1.grid(True, which="both", ls="--", alpha=0.4)
for p, t in zip(df_mc["Particles"], df_mc["MC_ms"]):
    ax1.annotate(f"{t:.1f} ms", (p, t), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

ax2.plot(df_mc["Particles"], df_mc["MC_Rel_L2_Error"], marker="^", linewidth=2, color="#f59e0b", label="Measured Relative Error")
# 이론적 1/sqrt(P) 기준선
ref_line = df_mc["MC_Rel_L2_Error"].iloc[0] * np.sqrt(df_mc["Particles"].iloc[0] / df_mc["Particles"])
ax2.plot(df_mc["Particles"], ref_line, linestyle="--", color="gray", label="Theoretical O(1 / sqrt(P))")
ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_xlabel("Number of Particles (P)")
ax2.set_ylabel("Relative L2 Error vs RK4")
ax2.set_title("Monte Carlo Statistical Error Decay", fontweight="bold")
ax2.legend()
ax2.grid(True, which="both", ls="--", alpha=0.4)

plt.tight_layout()
plt.savefig("results/fig3_mc_scaling.png", dpi=300)
plt.close()

# 4. 수치적 안정성 (CFL 수에 따른 발산 임계점)
df_stab = pd.read_csv("results/stability.csv")
fig, ax = plt.subplots(figsize=(9, 4.5))

cfl = df_stab["CFL_Number"]
e_status = 1 - df_stab["Euler_Diverged"]  # 1 = Stable, 0 = Diverged
r_status = 1 - df_stab["RK4_Diverged"]

ax.step(cfl, e_status + 0.03, where="mid", linewidth=2.5, color="#3b82f6", label="Explicit Euler (Diverges at CFL >= 1.15)")
ax.step(cfl, r_status - 0.03, where="mid", linewidth=2.5, color="#ef4444", label="RK4 (Diverges at CFL >= 1.50)")
ax.axvline(1.0, color="#3b82f6", linestyle=":", alpha=0.7, label="Theoretical 2D Euler Limit (CFL = 1.00)")
ax.axvline(1.39, color="#ef4444", linestyle=":", alpha=0.7, label="Theoretical 2D RK4 Limit (CFL ≈ 1.39)")

ax.set_yticks([0, 1])
ax.set_yticklabels(["DIVERGED\n(Overflow)", "STABLE\n(Converged)"], fontweight="bold")
ax.set_xlabel("Courant-Friedrichs-Lewy (CFL) Number = 4 * D * dt / dx^2")
ax.set_title("Numerical Stability Comparison Across Time Step Sizes (500 Steps)", fontweight="bold")
ax.set_ylim(-0.2, 1.25)
ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.45), fontsize=8.5)
ax.grid(True, ls="--", alpha=0.4)

plt.tight_layout()
plt.savefig("results/fig4_stability.png", dpi=300)
plt.close()
print("All 4 figures saved successfully in results/!")
