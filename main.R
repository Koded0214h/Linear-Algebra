# ================================================================================
#   LinSolve: Linear Systems Analysis Toolkit
#   Author: Koded
#
#   A dual-implementation linear algebra analysis tool demonstrating:
#     - Gaussian Elimination with verbose step tracking (matlib)
#     - LU Decomposition
#     - Eigenanalysis with geometric interpretation
#     - Condition number & numerical stability assessment
#     - Least Squares regression for overdetermined systems
#     - Multi-panel visualization dashboard
# ================================================================================

suppressPackageStartupMessages({
  library(matlib)
  library(MASS)       # for fractions display
})

# ── Color palette (matches Python version) ────────────────────────────────────
COL <- list(
  bg     = "#0d0d0d",
  panel  = "#161616",
  green  = "#3FA945",
  orange = "#E05A2B",
  blue   = "#4A9EE0",
  purple = "#9B6DFF",
  white  = "#F0F0F0",
  muted  = "#888888"
)

sep  <- function() cat(strrep("─", 64), "\n")
hdr  <- function(s) { cat("\n┌─", s, strrep("─", max(0, 61 - nchar(s))), "┐\n") }
ftr  <- function() cat("└", strrep("─", 62), "┘\n\n")

cat(strrep("═", 64), "\n")
cat("  LinSolve — Linear Systems Analysis Toolkit (R / matlib)\n")
cat(strrep("═", 64), "\n\n")


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — Problem Definition (3-variable system)
# ════════════════════════════════════════════════════════════════════════════

A <- matrix(c(
  2,  1, -1,
  -3, -1,  2,
  -2,  1,  2
), nrow = 3, byrow = TRUE)

b <- c(8, -11, -3)

cat("Matrix A:\n");  print(A)
cat("\nVector b:", b, "\n")

hdr("Symbolic Form")
showEqn(A, b)
ftr()


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — Gaussian Elimination (matlib verbose mode)
# ════════════════════════════════════════════════════════════════════════════

hdr("Gaussian Elimination  (matlib — verbose + fractions)")
gaussianElimination(A, b, verbose = TRUE, fractions = TRUE)
solution <- solve(A, b)
cat("\n  Solution: x =", solution[1], " y =", solution[2], " z =", solution[3], "\n")
cat("  Verification  A %*% x =", as.vector(A %*% solution),
    "| expected:", b, "\n")
ftr()


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — LU Decomposition  (matlib)
# ════════════════════════════════════════════════════════════════════════════

hdr("LU Decomposition  (matlib)")
lu_result <- LU(A)
cat("  L (lower triangular):\n");  print(lu_result$L)
cat("  U (upper triangular):\n");  print(lu_result$U)
recon_err <- norm(A - lu_result$L %*% lu_result$U, type = "F")
cat("  Reconstruction error  ‖A - LU‖ =", format(recon_err, scientific = TRUE), "\n")
ftr()


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — Matrix Inverse  (matlib verbose)
# ════════════════════════════════════════════════════════════════════════════

hdr("Matrix Inverse  (matlib — Gaussian elimination method)")
inv(A, verbose = TRUE, fractions = TRUE)
ftr()


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — Eigenanalysis
# ════════════════════════════════════════════════════════════════════════════

hdr("Eigenanalysis")
eig      <- eigen(A)
evals    <- eig$values
evecs    <- eig$vectors
spec_rad <- max(Mod(evals))

cat("  Eigenvalues:     ", round(Re(evals), 6), "\n")
cat("  Spectral radius: ", round(spec_rad, 6),  "\n")
cat("  Trace check (sum(λ) == tr(A)):", isTRUE(all.equal(sum(Re(evals)), tr(A))), "\n")
cat("  Det check  (prod(λ) == det(A)):", isTRUE(all.equal(prod(Re(evals)), Det(A))), "\n")
cat("\n  Eigenvectors (columns):\n");  print(round(Re(evecs), 6))
ftr()


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — Numerical Stability
# ════════════════════════════════════════════════════════════════════════════

hdr("Numerical Stability")
cond_num <- kappa(A, exact = TRUE)
rnk      <- R(A)   # matlib rank function
det_val  <- Det(A)

status <- if (cond_num < 100)    "WELL-CONDITIONED  ✓" else
  if (cond_num < 10000) "MODERATELY ILL-CONDITIONED  ⚠" else
    "ILL-CONDITIONED  ✗"

cat("  Condition number κ(A):", round(cond_num, 4), "\n")
cat("  Rank(A):              ", rnk,               "\n")
cat("  det(A):               ", round(det_val, 4), "\n")
cat("  Status:               ", status,            "\n")
ftr()


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 7 — Least Squares (normal equations via matlib)
# ════════════════════════════════════════════════════════════════════════════

hdr("Least Squares Regression  (Normal Equations: A'Ax = A'b)")
set.seed(42)
x_data <- seq(0, 10, length.out = 15)
y_data <- 2.1 + 0.8 * x_data - 0.05 * x_data^2 + rnorm(15, 0, 0.4)

# Build Vandermonde / design matrix (degree 2 polynomial)
X_mat <- cbind(1, x_data, x_data^2)
colnames(X_mat) <- c("1", "x", "x^2")

cat("  Design matrix X (first 5 rows):\n")
print(round(X_mat[1:5, ], 4))

# Normal equations
AtA  <- t(X_mat) %*% X_mat
Atb  <- t(X_mat) %*% y_data
coeffs <- solve(AtA, Atb)

cat("\n  Normal equations  (X'X)β = X'y\n")
showEqn(AtA, Atb)
cat("\n  Fitted coefficients:\n")
cat("    β₀ (intercept) =", round(coeffs[1], 4), "\n")
cat("    β₁ (linear)    =", round(coeffs[2], 4), "\n")
cat("    β₂ (quadratic) =", round(coeffs[3], 4), "\n")

residuals  <- y_data - X_mat %*% coeffs
res_norm   <- norm(residuals, type = "2")
cat("  Residual norm ‖r‖ =", round(res_norm, 6), "\n")
ftr()


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 8 — Multi-panel Dashboard (PNG output)
# ════════════════════════════════════════════════════════════════════════════

hdr("Building Visualization Dashboard")

png("linsolve_dashboard_R.png", width = 1600, height = 1000, res = 120,
    bg = COL$bg)

# Dark theme settings applied globally for all plots
par(bg = COL$panel,           # panel background
    col.axis = COL$muted,     # axis tick labels
    col.lab  = COL$muted,     # axis titles
    col.main = COL$white,     # plot titles
    fg       = COL$muted,     # foreground (axes, box)
    cex.main = 0.9,
    cex.axis = 0.7)

layout(matrix(c(1, 2, 3,
                4, 4, 5), nrow = 2, byrow = TRUE))
par(mar = c(4, 4, 3, 1), oma = c(1, 1, 3, 1))

# ── Panel 1: Linear equations (2D subsystem) ─────────────────────────────
A2 <- A[1:2, 1:2];  b2 <- b[1:2]
sol2 <- solve(A2, b2)
x_seq <- seq(-1, 8, length.out = 300)
y1 <- (b2[1] - A2[1,1] * x_seq) / A2[1,2]
y2 <- (b2[2] - A2[2,1] * x_seq) / A2[2,2]

plot(x_seq, y1, type = "l", col = COL$green, lwd = 2.5,
     xlim = c(-1, 8), ylim = c(-1, 8),
     xlab = "x", ylab = "y",
     main = "System of Equations (2D view)",
     panel.first = grid(col = "#2a2a2a", lty = 2))
lines(x_seq, y2, col = COL$orange, lwd = 2.5)
points(sol2[1], sol2[2], pch = 19, col = COL$white, cex = 1.4)
text(sol2[1] + 0.4, sol2[2] + 0.4,
     paste0("(", round(sol2[1],1), ", ", round(sol2[2],1), ")"),
     col = COL$white, cex = 0.75)
legend("topright",
       legend = c("2x + y = 8", "-3x - y = -11"),
       col = c(COL$green, COL$orange), lwd = 2, bty = "n",
       text.col = COL$white, cex = 0.75)

# ── Panel 2: Eigenvectors ────────────────────────────────────────────────
eig2  <- eigen(A2)
ev2   <- Re(eig2$values)
evec2 <- Re(eig2$vectors)
lim   <- max(abs(ev2)) * 1.5

plot(0, 0, type = "n", xlim = c(-lim, lim), ylim = c(-lim, lim),
     xlab = "", ylab = "", asp = 1,
     main = "Eigenvector Geometry",
     panel.first = grid(col = "#2a2a2a", lty = 2))
abline(h = 0, col = COL$muted, lwd = 0.8)
abline(v = 0, col = COL$muted, lwd = 0.8)
arrow_cols <- c(COL$purple, COL$blue)
for (i in 1:2) {
  v <- evec2[, i] * ev2[i]
  arrows(0, 0, v[1], v[2], col = arrow_cols[i], lwd = 2.5, length = 0.12)
  text(v[1] * 1.18, v[2] * 1.18,
       paste0("λ=", round(ev2[i], 2)),
       col = arrow_cols[i], cex = 0.8)
}

# ── Panel 3: Condition number gauge ──────────────────────────────────────
log_cond <- log10(cond_num)
barplot(log_cond,
        col  = if (log_cond < 2) COL$green else if (log_cond < 4) "#E0C42B" else COL$orange,
        xlim = c(0, 10), horiz = TRUE, axes = FALSE,
        main = "Numerical Stability")
axis(1, at = c(0, 2, 4, 8), labels = c("0","2","4","8"),
     col.axis = COL$muted, cex.axis = 0.7)
abline(v = c(2, 4, 8), col = "#2a2a2a", lty = 2, lwd = 1)
mtext(paste0("κ = ", round(cond_num, 2), "  —  ", status),
      side = 1, line = 2.5, col = COL$white, cex = 0.7)

# ── Panel 4: Least squares fit ───────────────────────────────────────────
x_fit  <- seq(min(x_data) - 0.5, max(x_data) + 0.5, length.out = 300)
y_fit  <- coeffs[1] + coeffs[2] * x_fit + coeffs[3] * x_fit^2

plot(x_data, y_data, pch = 19, col = COL$orange, cex = 1.1,
     xlab = "x", ylab = "y",
     main = "Least Squares Regression  (Normal Equations: X'Xβ = X'y)",
     panel.first = grid(col = "#2a2a2a", lty = 2))
lines(x_fit, y_fit, col = COL$green, lwd = 2.5)
for (i in seq_along(x_data)) {
  y_pred <- coeffs[1] + coeffs[2] * x_data[i] + coeffs[3] * x_data[i]^2
  segments(x_data[i], y_data[i], x_data[i], y_pred,
           col = COL$muted, lwd = 0.8, lty = 3)
}
fit_lbl <- paste0("y = ", round(coeffs[1],2), " + ",
                  round(coeffs[2],2), "x + ",
                  round(coeffs[3],2), "x²")
legend("topleft", legend = c("Observations", fit_lbl),
       col = c(COL$orange, COL$green), pch = c(19, NA),
       lty = c(NA, 1), lwd = 2, bty = "n",
       text.col = COL$white, cex = 0.78)
mtext(paste0("‖residuals‖ = ", round(res_norm, 4)),
      side = 1, line = -1.5, adj = 1, col = COL$muted, cex = 0.7)

# ── Panel 5: Stats summary card ──────────────────────────────────────────
plot.new()
title(main = "Analysis Report", col.main = COL$white, cex.main = 1.0)
lines_list <- list(
  list("MATRIX SUMMARY",   COL$green,  1.0),
  list("",                 COL$white,  0.5),
  list(paste("det(A)  = ", round(det_val,4)),   COL$white,  0.85),
  list(paste("rank(A) = ", rnk),                COL$white,  0.85),
  list(paste("trace   = ", round(sum(diag(A)),4)), COL$white, 0.85),
  list("",                 COL$white,  0.5),
  list("EIGENVALUES",      COL$purple, 1.0),
  list("",                 COL$white,  0.5),
  list(paste("λ1 =", round(Re(evals[1]),4)),  COL$blue, 0.85),
  list(paste("λ2 =", round(Re(evals[2]),4)),  COL$blue, 0.85),
  list(paste("λ3 =", round(Re(evals[3]),4)),  COL$blue, 0.85),
  list("",                 COL$white,  0.5),
  list("SOLUTION",         COL$orange, 1.0),
  list("",                 COL$white,  0.5),
  list(paste("x1 =", round(solution[1],4)),   COL$white, 0.85),
  list(paste("x2 =", round(solution[2],4)),   COL$white, 0.85),
  list(paste("x3 =", round(solution[3],4)),   COL$white, 0.85)
)

y_pos <- 0.97   # <--- FIXED: initialize y_pos
for (ln in lines_list) {
  text(0.08, y_pos, ln[[1]], col = ln[[2]], cex = ln[[3]],
       adj = 0, family = "mono")
  y_pos <- y_pos - 0.058
}

# ── Overall title ────────────────────────────────────────────────────────
mtext("LinSolve  —  Linear Systems Analysis Dashboard  (R / matlib)",
      outer = TRUE, col = COL$white, cex = 1.1, font = 2, line = 1)

dev.off()

cat("  Dashboard saved → linsolve_dashboard_R.png\n")
ftr()

cat(strrep("═", 64), "\n")
cat("  All analyses complete.\n")
cat(strrep("═", 64), "\n")