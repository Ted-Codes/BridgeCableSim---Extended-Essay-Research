import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# =========================
# BRIDGE CONSTANTS
# =========================

L = 1280.0        # Main span: horizontal distance between towers (m)
f = 143.5         # Cable sag: tower height above the lowest point of the cable (m)
q = 48700.0       # Cable's own weight per metre of cable (N/m)

# =========================
# DECK LOAD CONDITIONS
# =========================
# w = load per HORIZONTAL metre carried by the cable (N/m).
# The cable's own weight (q) is added separately inside the model, so w should
# NOT already include the weight of the cable itself.

loads = {
    "Empty": 696820,
    "Normal Traffic": 696933,
    "Rush Hour": 701342,
    "Bridgewalk": 808976
}

# Deck loads for the "RMSE vs deck load" graph (w = 0 is a pure catenary)
sweep_loads = np.linspace(0, 1_000_000, 41)

# Position along the main span (odd number of points so x = 0 is included)
x = np.linspace(-L/2, L/2, 2001)


# =========================
# STEP 1: CATENARY MODEL (cable's own weight only)
# =========================
#   y_c(x) = a * (cosh(x/a) - 1)
#
# Find the catenary parameter a so the cable reaches the sag f at the towers:
#   f = a * (cosh(L/(2a)) - 1)

def catenary_sag_error(a):
    return a * (np.cosh(L / (2 * a)) - 1) - f

a = brentq(catenary_sag_error, 100, 10000)

y_catenary = a * (np.cosh(x / a) - 1)

# Cable length of this catenary:  S = 2a * sinh(L/(2a))   (about 1322 m)
# The cable is treated as inextensible, so S is the same for every deck load.
S = 2 * a * np.sinh(L / (2 * a))


# =========================
# STEP 2: COMBINED-LOAD MODEL (cable weight + deck load)
# =========================
#   H * y'' = w + q * sqrt(1 + y'^2)
#
# Split into first-order equations (v = y'):
#   dy/dx = v
#   dv/dx = (w + q * sqrt(1 + v^2)) / H
#   ds/dx = sqrt(1 + v^2)          (s = cable length measured from the lowest point)
#
# Start at the lowest point (x = 0, y = 0, v = 0, s = 0) and step out to the
# tower at x = L/2. The cable is symmetric, so the left half is a mirror image.

def cable_equations(xx, state, H, w):
    y, v, s = state
    root = np.sqrt(1 + v**2)
    return [v, (w + q * root) / H, root]


def integrate_cable(H, w, dense=False):
    return solve_ivp(
        cable_equations, (0, L/2), [0.0, 0.0, 0.0], args=(H, w),
        method="DOP853", rtol=1e-10, atol=1e-10, dense_output=dense
    )


def cable_length_error(H, w):
    sol = integrate_cable(H, w)
    total_length = 2 * sol.y[2, -1]          # left half + right half
    return total_length - S


def solve_combined_model(w):
    # Guess H -> solve the ODE -> compare the cable length with S -> adjust H.
    # brentq automates this until the length matches S.
    H_guess = (w + q) * L**2 / (8 * f)
    H = brentq(cable_length_error, 0.2 * H_guess, 5 * H_guess,
               args=(w,), xtol=1e-9 * H_guess, rtol=1e-12)

    # Re-solve with the correct H and read off the cable height at every x
    sol = integrate_cable(H, w, dense=True)
    y_model = sol.sol(np.abs(x))[0]          # |x| uses the left/right symmetry
    return H, y_model


# =========================
# STEP 3: COMPARE THE MODELS FOR EACH DECK LOAD
# =========================

def rmse(y1, y2):
    return np.sqrt(np.mean((y1 - y2)**2))


def evaluate_load(w):
    H, y_model = solve_combined_model(w)
    sag_model = y_model[-1]                      # model height at the tower

    # Parabola from the discussion:  y_p = w x^2 / (2H)
    # (deck load only, using the same H as the combined-load model)
    y_parabola = w * x**2 / (2 * H)

    # Shape-only parabola: forced to have the same sag as the model,
    # so any difference left over is purely a difference in SHAPE
    y_parabola_fit = sag_model * (2 * x / L)**2

    return {
        "w": w,
        "H": H,
        "sag": sag_model,
        "y_model": y_model,
        "y_parabola": y_parabola,
        "y_parabola_fit": y_parabola_fit,
        "rmse_parabola": rmse(y_parabola, y_model),
        "rmse_shape": rmse(y_parabola_fit, y_model),
        "rmse_catenary": rmse(y_catenary, y_model),
    }


# Your four load conditions
results = {name: evaluate_load(w) for name, w in loads.items()}

# Sweep of deck loads (for the RMSE vs deck load graph)
sweep = [evaluate_load(w) for w in sweep_loads]

# Sanity check: with no deck load (w = 0) the model must reduce to the catenary
H0, y_model0 = solve_combined_model(0)


# =========================
# GRAPH 1:
# CABLE SHAPES FOR EACH LOAD
# =========================

rows = int(np.ceil(len(results) / 2))
fig, axes = plt.subplots(rows, 2, figsize=(13, 5 * rows),
                         sharex=True, sharey=True, squeeze=False)

for ax, (name, r) in zip(axes.flat, results.items()):
    ax.plot(x, y_catenary, label="Catenary (cable weight only)")
    ax.plot(x, r["y_parabola"], "k--", label=r"Parabola $y = wx^2/2H$")
    ax.plot(x, r["y_model"], label="Combined-load model")
    ax.set_title(f"{name}  (w = {r['w']:,.0f} N/m)")
    ax.grid(True, alpha=0.3)
    ax.legend()

for ax in axes[-1, :]:
    ax.set_xlabel("Horizontal Position Along Main Span (m)")
for ax in axes[:, 0]:
    ax.set_ylabel("Vertical Cable Position (m)")

fig.suptitle("Golden Gate Bridge Main Cable: Parabola, Catenary and Combined-Load Model")
fig.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()


# =========================
# GRAPH 2:
# DIFFERENCE BETWEEN PARABOLA AND COMBINED-LOAD MODEL
# =========================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharex=True)

for name, r in results.items():
    ax1.plot(x, r["y_parabola"] - r["y_model"], linewidth=2, label=name)
    ax2.plot(x, r["y_parabola_fit"] - r["y_model"], linewidth=2, label=name)

ax1.set_title(r"Parabola $y = wx^2/2H$ minus combined-load model")
ax2.set_title("Parabola with the model's sag minus combined-load model (shape only)")

for ax in (ax1, ax2):
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Horizontal Position Along Main Span (m)")
    ax.set_ylabel("Vertical Difference (m)")
    ax.grid(True, alpha=0.3)
    ax.legend()

fig.tight_layout()
plt.show()


# =========================
# GRAPH 3:
# RMSE VS DECK LOAD
# =========================

sweep_w = np.array([r["w"] for r in sweep]) / 1e3        # kN per metre
case_w = [r["w"] / 1e3 for r in results.values()]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharex=True)

ax1.plot(sweep_w, [r["rmse_parabola"] for r in sweep], linewidth=2,
         label=r"Parabola $y = wx^2/2H$ vs model")
ax1.set_title("RMSE: parabola vs combined-load model")

ax2.plot(sweep_w, [r["rmse_shape"] for r in sweep], linewidth=2,
         label="Parabola (model's sag) vs model")
ax2.plot(sweep_w, [r["rmse_catenary"] for r in sweep], linewidth=2,
         label="Catenary vs model")
ax2.set_title("RMSE: shape-only comparisons")

for ax in (ax1, ax2):
    ax.axvspan(min(case_w), max(case_w), color="gray", alpha=0.3,
               label="Your four load conditions")
    ax.set_xlabel("Deck load w (kN per horizontal metre)")
    ax.set_ylabel("RMSE (m)")
    ax.grid(True, alpha=0.3)
    ax.legend()

fig.tight_layout()
plt.show()


# =========================
# RESULTS
# =========================

print("\nMODEL SETUP")
print("-" * 40)
print(f"Catenary parameter a: {a:.2f} m")
print(f"Cable length S:       {S:.2f} m")
print(f"Check (w = 0): H/q = {H0 / q:.2f} m  vs  a = {a:.2f} m")
print(f"Check (w = 0): max |model - catenary| = {np.max(np.abs(y_model0 - y_catenary)):.2e} m")


def report(label, y_other, y_model):
    difference = y_other - y_model
    rmse_value = np.sqrt(np.mean(difference**2))
    print(f"\n  {label}")
    print(f"    RMSE: {rmse_value:.4f} m")
    print(f"    Maximum Difference: {np.max(np.abs(difference)):.4f} m")
    print(f"    Percent Deviation: {(rmse_value / f) * 100:.4f}%")


print("\nRMSE RESULTS")
print("-" * 40)

for name, r in results.items():
    print(f"\n{name}  (w = {r['w']:,.0f} N/m)")
    print(f"  Horizontal tension H: {r['H'] / 1e6:.1f} MN")
    print(f"  Model sag at tower:   {r['sag']:.3f} m")
    report("Parabola y = wx^2/2H  vs  combined-load model", r["y_parabola"], r["y_model"])
    report("Parabola with model's sag  vs  combined-load model (shape only)", r["y_parabola_fit"], r["y_model"])
    report("Catenary  vs  combined-load model", y_catenary, r["y_model"])

