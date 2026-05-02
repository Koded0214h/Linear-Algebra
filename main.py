"""
================================================================================
  LinSolve: Linear Systems Analysis Toolkit
  Author: Koded
  
  A dual-implementation linear algebra analysis tool demonstrating:
    - Gaussian Elimination with full step tracking
    - LU Decomposition
    - Eigenanalysis with geometric interpretation
    - Condition number & numerical stability assessment
    - Least Squares regression for overdetermined systems
    - Side-by-side visualization dashboard
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
import warnings
warnings.filterwarnings("ignore")

# ── Color palette (matches R version) ───────────────────────────────────────
COLORS = {
    "bg":       "#0d0d0d",
    "panel":    "#161616",
    "grid":     "#2a2a2a",
    "green":    "#3FA945",
    "orange":   "#E05A2B",
    "blue":     "#4A9EE0",
    "purple":   "#9B6DFF",
    "white":    "#F0F0F0",
    "muted":    "#888888",
}

# ════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — Gaussian Elimination (with full step audit trail)
# ════════════════════════════════════════════════════════════════════════════

def gaussian_elimination(A: np.ndarray, b: np.ndarray, verbose: bool = True):
    """
    Solves Ax = b via Gaussian elimination with partial pivoting.
    Returns solution vector x and a log of every row operation performed.
    """
    n = len(b)
    Ab = np.hstack([A.astype(float), b.astype(float).reshape(-1, 1)])
    steps = []

    if verbose:
        print("\n┌─ Gaussian Elimination ─────────────────────────────────────┐")
        print("  Augmented matrix [A | b]:")
        _print_matrix(Ab)

    for col in range(n):
        # Partial pivoting
        max_row = np.argmax(np.abs(Ab[col:, col])) + col
        if max_row != col:
            Ab[[col, max_row]] = Ab[[max_row, col]]
            steps.append(f"Swap R{col+1} ↔ R{max_row+1}")
            if verbose:
                print(f"\n  Swap R{col+1} ↔ R{max_row+1}")
                _print_matrix(Ab)

        for row in range(col + 1, n):
            if Ab[col, col] == 0:
                continue
            factor = Ab[row, col] / Ab[col, col]
            Ab[row] -= factor * Ab[col]
            op = f"R{row+1} = R{row+1} - ({factor:.4g})·R{col+1}"
            steps.append(op)
            if verbose:
                print(f"\n  {op}")
                _print_matrix(Ab)

    # Back substitution
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (Ab[i, -1] - np.dot(Ab[i, i+1:n], x[i+1:n])) / Ab[i, i]

    if verbose:
        print(f"\n  Solution: x = {x}")
        print("└────────────────────────────────────────────────────────────┘\n")

    return x, steps


def _print_matrix(M):
    for row in M:
        formatted = "  [ " + "  ".join(f"{v:8.4f}" for v in row) + " ]"
        print(formatted)


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — LU Decomposition
# ════════════════════════════════════════════════════════════════════════════

def lu_decompose(A: np.ndarray):
    """
    Manual LU decomposition (Doolittle's method, no pivoting).
    Returns L and U such that A = L @ U.
    """
    n = A.shape[0]
    L = np.eye(n)
    U = A.astype(float).copy()

    for col in range(n):
        for row in range(col + 1, n):
            if U[col, col] == 0:
                raise ValueError("Zero pivot encountered — use pivoting.")
            factor = U[row, col] / U[col, col]
            L[row, col] = factor
            U[row] -= factor * U[col]

    return L, U


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — Eigenanalysis
# ════════════════════════════════════════════════════════════════════════════

def eigenanalysis(A: np.ndarray):
    """Full eigendecomposition with stability and orthogonality checks."""
    eigenvalues, eigenvectors = np.linalg.eig(A)
    spectral_radius = np.max(np.abs(eigenvalues))
    trace_check     = np.isclose(np.sum(eigenvalues), np.trace(A))
    det_check       = np.isclose(np.prod(eigenvalues), np.linalg.det(A))

    return {
        "eigenvalues":      eigenvalues,
        "eigenvectors":     eigenvectors,
        "spectral_radius":  spectral_radius,
        "trace_check":      trace_check,
        "det_check":        det_check,
    }


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — Condition Number & Stability
# ════════════════════════════════════════════════════════════════════════════

def stability_report(A: np.ndarray):
    cond = np.linalg.cond(A)
    rank = np.linalg.matrix_rank(A)
    det  = np.linalg.det(A)

    if cond < 100:
        status = "WELL-CONDITIONED  ✓"
    elif cond < 10_000:
        status = "MODERATELY ILL-CONDITIONED  ⚠"
    else:
        status = "ILL-CONDITIONED  ✗"

    return {"condition_number": cond, "rank": rank, "det": det, "status": status}


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — Least Squares (overdetermined system)
# ════════════════════════════════════════════════════════════════════════════

def least_squares_fit(x_data: np.ndarray, y_data: np.ndarray, degree: int = 1):
    """
    Fits a polynomial of given degree to data using least squares (normal equations).
    Returns coefficients and residual norm.
    """
    # Build Vandermonde matrix
    A = np.vander(x_data, degree + 1, increasing=True)
    # Normal equations: (A^T A) x = A^T b
    ATA = A.T @ A
    ATb = A.T @ y_data
    coeffs = np.linalg.solve(ATA, ATb)
    residuals = y_data - A @ coeffs
    return coeffs, np.linalg.norm(residuals), A


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — Visualization Dashboard
# ════════════════════════════════════════════════════════════════════════════

def build_dashboard(A, b, solution, eigen_data, stability, ls_data):
    fig = plt.figure(figsize=(16, 10), facecolor=COLORS["bg"])
    fig.suptitle(
        "LinSolve  —  Linear Systems Analysis Dashboard",
        color=COLORS["white"], fontsize=15, fontweight="bold",
        x=0.5, y=0.97
    )

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35,
                           left=0.07, right=0.96, top=0.91, bottom=0.07)

    # ── Panel 1: Linear equations intersection ──────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    _style_ax(ax1, "System of Equations  (2 variables)")
    x_vals = np.linspace(-1, 8, 400)
    y1 = (b[0] - A[0, 0] * x_vals) / A[0, 1]
    y2 = (b[1] - A[1, 0] * x_vals) / A[1, 1]
    ax1.plot(x_vals, y1, color=COLORS["green"],  lw=2, label=f"{A[0,0]}x + {A[0,1]}y = {b[0]}")
    ax1.plot(x_vals, y2, color=COLORS["orange"], lw=2, label=f"{A[1,0]}x + {A[1,1]}y = {b[1]}")
    ax1.scatter(*solution[:2], color=COLORS["white"], zorder=6, s=70)
    ax1.annotate(f"  ({solution[0]:.1f}, {solution[1]:.1f})",
                 xy=solution[:2], color=COLORS["white"], fontsize=8)
    ax1.set_xlim(-1, 8); ax1.set_ylim(-1, 8)
    ax1.legend(fontsize=7, facecolor=COLORS["panel"], edgecolor=COLORS["grid"],
               labelcolor=COLORS["white"])

    # ── Panel 2: Eigenvectors as arrows ─────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    _style_ax(ax2, "Eigenvector Geometry")
    evecs = eigen_data["eigenvectors"].real
    evals = eigen_data["eigenvalues"].real
    evec_colors = [COLORS["purple"], COLORS["blue"]]
    for i in range(min(2, evecs.shape[1])):
        v = evecs[:, i] * evals[i]
        ax2.annotate("", xy=(v[0], v[1]), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="->", color=evec_colors[i], lw=2))
        ax2.text(v[0] * 1.1, v[1] * 1.1,
                 f"λ={evals[i]:.2f}", color=evec_colors[i], fontsize=8)
    ax2.axhline(0, color=COLORS["grid"], lw=0.8)
    ax2.axvline(0, color=COLORS["grid"], lw=0.8)
    lim = max(abs(evals)) * 1.4
    ax2.set_xlim(-lim, lim); ax2.set_ylim(-lim, lim)
    ax2.set_aspect("equal")

    # ── Panel 3: Condition number bar ────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    _style_ax(ax3, "Numerical Stability")
    cond = stability["condition_number"]
    log_cond = np.log10(cond)
    thresholds = [2, 4, 8]
    bar_colors = [COLORS["green"], "#E0C42B", COLORS["orange"], "#CC2222"]
    zone = sum(log_cond > t for t in thresholds)
    bar = ax3.barh(["Condition\nNumber"], [log_cond],
                   color=bar_colors[zone], height=0.4)
    ax3.set_xlim(0, 10)
    ax3.set_xlabel("log₁₀(κ)", color=COLORS["muted"], fontsize=8)
    for t, lbl in zip(thresholds, ["Fine", "Caution", "Danger"]):
        ax3.axvline(t, color=COLORS["grid"], lw=1, linestyle="--")
        ax3.text(t + 0.1, 0.28, lbl, color=COLORS["muted"], fontsize=7)
    ax3.text(0.5, -0.32,
             f"κ = {cond:.2f}  —  {stability['status']}",
             transform=ax3.transAxes, ha="center",
             color=COLORS["white"], fontsize=8)
    ax3.set_yticks([])

    # ── Panel 4: Least squares fit ───────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0:2])
    _style_ax(ax4, "Least Squares Regression  (Overdetermined System)")
    x_data, y_data, coeffs, residual_norm, _ = ls_data
    x_fit = np.linspace(x_data.min() - 0.5, x_data.max() + 0.5, 300)
    y_fit = sum(coeffs[i] * x_fit**i for i in range(len(coeffs)))
    ax4.scatter(x_data, y_data, color=COLORS["orange"], zorder=5, s=50, label="Observations")
    ax4.plot(x_fit, y_fit, color=COLORS["green"], lw=2,
             label=f"Fit: y = {coeffs[0]:.2f} + {coeffs[1]:.2f}x + {coeffs[2]:.2f}x²")
    for xi, yi in zip(x_data, y_data):
        y_pred = sum(coeffs[i] * xi**i for i in range(len(coeffs)))
        ax4.plot([xi, xi], [yi, y_pred], color=COLORS["muted"], lw=0.8, linestyle=":")
    ax4.legend(fontsize=8, facecolor=COLORS["panel"], edgecolor=COLORS["grid"],
               labelcolor=COLORS["white"])
    ax4.text(0.98, 0.05, f"‖residuals‖ = {residual_norm:.4f}",
             transform=ax4.transAxes, ha="right", color=COLORS["muted"], fontsize=8)

    # ── Panel 5: Stats summary card ──────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.set_facecolor(COLORS["panel"])
    ax5.set_xticks([]); ax5.set_yticks([])
    for spine in ax5.spines.values():
        spine.set_edgecolor(COLORS["grid"])

    lines = [
        ("MATRIX SUMMARY", COLORS["green"],  True),
        ("", COLORS["white"], False),
        (f"det(A)  =  {np.linalg.det(A):.4f}", COLORS["white"], False),
        (f"rank(A) =  {stability['rank']}", COLORS["white"], False),
        (f"trace   =  {np.trace(A):.4f}", COLORS["white"], False),
        ("", COLORS["white"], False),
        ("EIGENVALUES", COLORS["purple"], True),
        ("", COLORS["white"], False),
        *[(f"λ{i+1} = {v:.4f}", COLORS["blue"], False)
          for i, v in enumerate(eigen_data["eigenvalues"].real)],
        ("", COLORS["white"], False),
        ("SOLUTION", COLORS["orange"], True),
        ("", COLORS["white"], False),
        *[(f"x{i+1} = {v:.4f}", COLORS["white"], False)
          for i, v in enumerate(solution)],
    ]

    y_pos = 0.95
    for text, color, bold in lines:
        ax5.text(0.1, y_pos, text, transform=ax5.transAxes,
                 color=color, fontsize=8.5,
                 fontweight="bold" if bold else "normal",
                 verticalalignment="top", family="monospace")
        y_pos -= 0.065

    ax5.set_title("Analysis Report", color=COLORS["white"], fontsize=9, pad=6)

    plt.savefig("linsolve_dashboard.png", dpi=150, bbox_inches="tight",
                facecolor=COLORS["bg"])
    print("  Dashboard saved → linsolve_dashboard.png")


def _style_ax(ax, title):
    ax.set_facecolor(COLORS["panel"])
    ax.set_title(title, color=COLORS["white"], fontsize=8.5, pad=6)
    ax.tick_params(colors=COLORS["muted"], labelsize=7)
    ax.grid(True, color=COLORS["grid"], linestyle="--", alpha=0.5)
    for spine in ax.spines.values():
        spine.set_edgecolor(COLORS["grid"])
    ax.xaxis.label.set_color(COLORS["muted"])
    ax.yaxis.label.set_color(COLORS["muted"])


# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 64)
    print("  LinSolve — Linear Systems Analysis Toolkit (Python/NumPy)")
    print("=" * 64)

    # ── Problem Definition ───────────────────────────────────────────────────
    # 3-variable system
    #  2x +  y -  z = 8
    # -3x - y + 2z = -11
    # -2x + y + 2z = -3

    A = np.array([
        [ 2,  1, -1],
        [-3, -1,  2],
        [-2,  1,  2],
    ], dtype=float)

    b = np.array([8, -11, -3], dtype=float)

    print(f"\nMatrix A:\n{A}")
    print(f"\nVector b: {b}")

    # ── 1. Gaussian Elimination ──────────────────────────────────────────────
    solution, steps = gaussian_elimination(A, b, verbose=True)

    # ── 2. LU Decomposition ──────────────────────────────────────────────────
    print("┌─ LU Decomposition ─────────────────────────────────────────┐")
    L, U = lu_decompose(A)
    print("  L (lower triangular):\n", L)
    print("  U (upper triangular):\n", U)
    recon_err = np.linalg.norm(A - L @ U)
    print(f"  Reconstruction error ‖A - LU‖ = {recon_err:.2e}")
    print("└────────────────────────────────────────────────────────────┘\n")

    # ── 3. Eigenanalysis ─────────────────────────────────────────────────────
    print("┌─ Eigenanalysis ─────────────────────────────────────────────┐")
    eigen = eigenanalysis(A)
    print(f"  Eigenvalues:     {eigen['eigenvalues'].real}")
    print(f"  Spectral radius: {eigen['spectral_radius']:.4f}")
    print(f"  Trace check:     {eigen['trace_check']}")
    print(f"  Det check:       {eigen['det_check']}")
    print("└────────────────────────────────────────────────────────────┘\n")

    # ── 4. Stability ─────────────────────────────────────────────────────────
    print("┌─ Numerical Stability ───────────────────────────────────────┐")
    stability = stability_report(A)
    print(f"  Condition number: {stability['condition_number']:.4f}")
    print(f"  Rank:             {stability['rank']}")
    print(f"  Status:           {stability['status']}")
    print("└────────────────────────────────────────────────────────────┘\n")

    # ── 5. Least Squares ─────────────────────────────────────────────────────
    print("┌─ Least Squares Regression ──────────────────────────────────┐")
    np.random.seed(42)
    x_data = np.linspace(0, 10, 15)
    y_data = 2.1 + 0.8 * x_data - 0.05 * x_data**2 + np.random.normal(0, 0.4, 15)
    coeffs, res_norm, _ = least_squares_fit(x_data, y_data, degree=2)
    print(f"  Fitted polynomial: y = {coeffs[0]:.4f} + {coeffs[1]:.4f}x + {coeffs[2]:.4f}x²")
    print(f"  Residual norm: {res_norm:.6f}")
    print("└────────────────────────────────────────────────────────────┘\n")

    # ── 6. Dashboard ─────────────────────────────────────────────────────────
    print("┌─ Building Dashboard ────────────────────────────────────────┐")
    # Use 2x2 sub-system for 2D plots (panels 1 & 2)
    A2 = A[:2, :2]
    b2 = b[:2]
    sol2 = solution[:2]
    eigen2 = eigenanalysis(A2)
    stab2  = stability_report(A2)
    build_dashboard(A2, b2, sol2, eigen2, stab2,
                    (x_data, y_data, coeffs, res_norm, None))
    print("└────────────────────────────────────────────────────────────┘\n")

    print("=" * 64)
    print("  All analyses complete.")
    print("=" * 64)
