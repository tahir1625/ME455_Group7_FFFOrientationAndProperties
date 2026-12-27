import warnings
warnings.filterwarnings("ignore", message=".*parameter as float was deprecated.*")

import io
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import ipywidgets as widgets
from IPython.display import display

# =============================================================================
# 1. ORTHOTROPIC MATERIAL DATABASE (IN-PLANE TENSILE)
#    Reference: 100% infill, 0.20 mm layer height, ideal bonding (b = 1.0)
#    Units: E, G in GPa | X, Y, S in MPa | ef in %
# =============================================================================
MATERIALS = {
    "PLA": {
        "E1": 3.50, "E2": 2.40, "G12": 1.25, "nu12": 0.36,
        "X": 60.0, "Y": 38.0, "S": 26.0,
        "ef1": 3.5, "ef2": 2.2,
        "color": "#2563eb",
        "note": "Stiff, semi-brittle bio-polymer; strong along filaments, sensitive to transverse inter-bead debonding."
    },
    "ABS": {
        "E1": 2.30, "E2": 1.65, "G12": 0.85, "nu12": 0.38,
        "X": 42.0, "Y": 26.0, "S": 20.0,
        "ef1": 6.0, "ef2": 3.5,
        "color": "#d97706",
        "note": "Tougher and more ductile than PLA, but prone to weak inter-bead fusion without a heated chamber."
    },
    "PETG": {
        "E1": 2.15, "E2": 1.75, "G12": 0.78, "nu12": 0.37,
        "X": 50.0, "Y": 36.0, "S": 24.0,
        "ef1": 7.5, "ef2": 4.5,
        "color": "#059669",
        "note": "Strong inter-bead adhesion yields lower anisotropy than PLA/ABS with good impact resistance."
    },
    "PA12 (Nylon)": {
        "E1": 1.80, "E2": 1.45, "G12": 0.65, "nu12": 0.40,
        "X": 48.0, "Y": 34.0, "S": 23.0,
        "ef1": 15.0, "ef2": 9.0,
        "color": "#7c3aed",
        "note": "High ductility and fatigue resistance; moisture absorption lowers modulus but increases toughness."
    },
}

# =============================================================================
# 2. IN-PLANE ORTHOTROPIC MECHANICS & TSAI-HILL FAILURE ENGINE
# =============================================================================
def apply_manufacturing_factors(base, infill_pct, bond, layer_h):
    rho = infill_pct / 100.0
    f_infill_E = rho ** 1.60
    f_infill_S = rho ** 1.30

    f_h_trans = float(np.clip(1.0 - 0.55 * (layer_h - 0.20), 0.78, 1.08))
    f_h_long = float(np.clip(1.0 - 0.25 * (layer_h - 0.20), 0.90, 1.04))

    f_bond_long = 0.85 + 0.15 * bond
    f_bond_trans = 0.35 + 0.65 * bond

    return {
        "E1": base["E1"] * f_infill_E * f_h_long * f_bond_long,
        "E2": base["E2"] * f_infill_E * f_h_trans * f_bond_trans,
        "G12": base["G12"] * f_infill_E * f_h_trans * f_bond_trans,
        "nu12": base["nu12"],
        "X": base["X"] * f_infill_S * f_h_long * f_bond_long,
        "Y": base["Y"] * f_infill_S * f_h_trans * f_bond_trans,
        "S": base["S"] * f_infill_S * f_h_trans * f_bond_trans,
        "ef1": base["ef1"] * (0.80 + 0.20 * bond),
        "ef2": base["ef2"] * (0.50 + 0.50 * bond),
    }


def _tsai_hill_uniaxial(theta_rad, X, Y, S):
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    term = (c**4) / (X**2) + (1.0 / (S**2) - 1.0 / (X**2)) * (c**2) * (s**2) + (s**4) / (Y**2)
    return float(1.0 / np.sqrt(max(term, 1e-12)))


def compute_effective_properties(p, raster_deg, load_deg):
    dtheta_deg = (load_deg - raster_deg) % 180.0
    theta = np.deg2rad(dtheta_deg)
    c, s = np.cos(theta), np.sin(theta)

    E1, E2, G12, nu12 = p["E1"], p["E2"], p["G12"], p["nu12"]
    X, Y, S = p["X"], p["Y"], p["S"]

    inv_E = (c**4) / E1 + (1.0 / G12 - 2.0 * nu12 / E1) * (c**2) * (s**2) + (s**4) / E2
    E_eff = float(1.0 / inv_E)
    uts_eff = _tsai_hill_uniaxial(theta, X, Y, S)

    ef_calc = p["ef1"] * (c**2) + p["ef2"] * (s**2)
    elastic_strain_pct = (uts_eff / (E_eff * 1000.0)) * 100.0
    ef_eff = float(max(ef_calc, elastic_strain_pct * 1.18))

    eff_angle = min(dtheta_deg, 180.0 - dtheta_deg)
    if eff_angle <= 20:
        mode = "Axial Filament Fracture"
        desc = "Load aligns with extruded polymer chains, maximizing stiffness and tensile strength."
    elif eff_angle <= 65:
        mode = "Inter-Bead Shear Splitting"
        desc = "Off-axis loading resolves high shear along filament boundaries, causing diagonal splitting."
    else:
        mode = "Transverse Inter-Bead Debonding"
        desc = "Load pulls directly across adjacent raster welds and air-gap voids, causing brittle separation."

    return {
        "E_eff": E_eff,
        "uts": uts_eff,
        "ef": ef_eff,
        "dtheta": dtheta_deg,
        "failure_mode": mode,
        "mode_desc": desc,
        "anisotropy_ratio": E1 / E2,
    }


def generate_stress_strain(E_gpa, uts_mpa, ef_pct, n_pts=100):
    E_mpa = E_gpa * 1000.0
    eps_f = ef_pct / 100.0
    sig_y = 0.72 * uts_mpa
    eps_y = sig_y / E_mpa
    eps = np.linspace(0.0, eps_f, n_pts)
    sig = np.zeros_like(eps)
    for i, e in enumerate(eps):
        if e <= eps_y:
            sig[i] = E_mpa * e
        else:
            t = (e - eps_y) / max(eps_f - eps_y, 1e-6)
            if t <= 0.88:
                sig[i] = sig_y + (uts_mpa - sig_y) * (np.sin(0.5 * np.pi * (t / 0.88)) ** 0.75)
            else:
                sig[i] = uts_mpa - 0.06 * uts_mpa * (((t - 0.88) / 0.12) ** 1.5)
    return eps * 100.0, sig


# =============================================================================
# 3. COMPACT IPYWIDGETS CONTROLS
# =============================================================================
style_lbl = {"description_width": "140px"}
w_layout = widgets.Layout(width="98%")

w_mat = widgets.Dropdown(
    options=list(MATERIALS.keys()), value="PLA", description="Material:",
    style={"description_width": "65px"}, layout=widgets.Layout(width="210px")
)

w_raster = widgets.IntSlider(value=0, min=0, max=180, step=5, description="Raster Angle θr (°):", style=style_lbl, layout=w_layout, continuous_update=False)
w_load = widgets.IntSlider(value=0, min=0, max=180, step=5, description="Loading Angle θL (°):", style=style_lbl, layout=w_layout, continuous_update=False)

w_infill = widgets.IntSlider(value=100, min=20, max=100, step=5, description="Infill Density (%):", style=style_lbl, layout=w_layout, continuous_update=False)
w_bond = widgets.FloatSlider(value=0.90, min=0.30, max=1.00, step=0.05, description="Bonding Quality:", style=style_lbl, layout=w_layout, continuous_update=False)
w_layer = widgets.FloatSlider(value=0.20, min=0.10, max=0.40, step=0.05, description="Layer Height (mm):", style=style_lbl, layout=w_layout, continuous_update=False)

# Preset buttons
btn_lay = widgets.Layout(width="132px")
b_0 = widgets.Button(description="0° Longitudinal", layout=btn_lay)
b_45 = widgets.Button(description="45° Off-Axis", layout=btn_lay)
b_90 = widgets.Button(description="90° Transverse", layout=btn_lay)

def apply_preset(raster, load):
    w_raster.value = raster
    w_load.value = load

b_0.on_click(lambda _: apply_preset(0, 0))
b_45.on_click(lambda _: apply_preset(45, 0))
b_90.on_click(lambda _: apply_preset(90, 0))

kpi_html = widgets.HTML()
plot_img = widgets.Image(format="png", layout=widgets.Layout(width="100%"))
interp_html = widgets.HTML()

# Equations & Reference Material Table Accordion (collapsed by default)
rows_html = ""
for name, m in MATERIALS.items():
    rows_html += (
        f"<tr><td style='padding:4px 8px; font-weight:600;'>{name}</td>"
        f"<td style='padding:4px 8px;'>{m['E1']:.2f}</td><td style='padding:4px 8px;'>{m['E2']:.2f}</td>"
        f"<td style='padding:4px 8px;'>{m['G12']:.2f}</td><td style='padding:4px 8px;'>{m['nu12']:.2f}</td>"
        f"<td style='padding:4px 8px;'>{m['X']:.0f}</td><td style='padding:4px 8px;'>{m['Y']:.0f}</td>"
        f"<td style='padding:4px 8px;'>{m['S']:.0f}</td><td style='padding:4px 8px;'>{m['ef1']:.1f}%</td>"
        f"<td style='padding:4px 8px;'>{m['ef2']:.1f}%</td></tr>"
    )

eq_html = widgets.HTML(f"""
<div style="font-family:sans-serif; font-size:12.5px; color:#1e293b; line-height:1.5;">
  <b>Governing Simplified Directional Models (Unidirectional In-Plane Tension):</b>
  <ul style="margin:4px 0 8px 18px;">
    <li><b>In-Plane Orthotropic Compliance:</b> 1/E<sub>eff</sub>(Δθ) = cos<sup>4</sup>(Δθ)/E<sub>1</sub> + (1/G<sub>12</sub> − 2ν<sub>12</sub>/E<sub>1</sub>)cos<sup>2</sup>(Δθ)sin<sup>2</sup>(Δθ) + sin<sup>4</sup>(Δθ)/E<sub>2</sub></li>
    <li><b>Tsai–Hill Failure Criterion:</b> σ<sub>UTS</sub>(Δθ) = [cos<sup>4</sup>(Δθ)/X<sup>2</sup> + (1/S<sup>2</sup> − 1/X<sup>2</sup>)cos<sup>2</sup>(Δθ)sin<sup>2</sup>(Δθ) + sin<sup>4</sup>(Δθ)/Y<sup>2</sup>]<sup>−1/2</sup></li>
    <li><b>Infill &amp; Process Scaling:</b> E ∝ ρ<sup>1.6</sup>, &nbsp; σ ∝ ρ<sup>1.3</sup>; Bonding Quality and Layer Height scale transverse/shear welds more strongly than axial filaments.</li>
  </ul>
  <b>Reference Material Properties (100% Infill, 0.20 mm Layer Height, Ideal Bonding):</b>
  <table style="width:100%; border-collapse:collapse; margin-top:6px; font-size:12px; text-align:left;">
    <thead>
      <tr style="background:#f1f5f9; border-bottom:1px solid #cbd5e1;">
        <th style="padding:4px 8px;">Material</th><th style="padding:4px 8px;">E₁ (GPa)</th>
        <th style="padding:4px 8px;">E₂ (GPa)</th><th style="padding:4px 8px;">G₁₂ (GPa)</th>
        <th style="padding:4px 8px;">ν₁₂</th><th style="padding:4px 8px;">X (MPa)</th>
        <th style="padding:4px 8px;">Y (MPa)</th><th style="padding:4px 8px;">S (MPa)</th>
        <th style="padding:4px 8px;">εf₁</th><th style="padding:4px 8px;">εf₂</th>
      </tr>
    </thead>
    <tbody>{rows_html}</tbody>
  </table>
</div>
""")
eq_accordion = widgets.Accordion(children=[eq_html], selected_index=None)
eq_accordion.set_title(0, "Mathematical Model, Assumptions & Reference Material Table")

# =============================================================================
# 4. LIVE IN-PLACE RENDERING (NO FLICKER, NO WARNINGS)
# =============================================================================
def update_dashboard(_=None):
    mat_name = w_mat.value
    raster_deg, load_deg = w_raster.value, w_load.value
    infill_pct, bond_qual, layer_h = w_infill.value, w_bond.value, w_layer.value

    base = MATERIALS[mat_name]
    p = apply_manufacturing_factors(base, infill_pct, bond_qual, layer_h)
    res = compute_effective_properties(p, raster_deg, load_deg)

    ref_0 = compute_effective_properties(p, 0, 0)
    ref_45 = compute_effective_properties(p, 45, 0)
    ref_90 = compute_effective_properties(p, 90, 0)

    # 1. Update KPI strip
    kpi_html.value = f"""
    <div style="display:flex; gap:10px; margin:6px 0 4px 0; font-family:sans-serif;">
      <div style="flex:1; background:#ffffff; border:1px solid #cbd5e1; border-radius:8px; padding:8px 12px;">
        <div style="font-size:11px; color:#64748b; font-weight:600;">EFFECTIVE MODULUS (E_eff)</div>
        <div style="font-size:20px; color:#0f172a; font-weight:700;">{res['E_eff']:.2f} GPa
          <span style="font-size:12px; color:#2563eb; font-weight:600;">({res['E_eff']/p['E1']*100:.0f}% E₁)</span>
        </div>
      </div>
      <div style="flex:1; background:#ffffff; border:1px solid #cbd5e1; border-radius:8px; padding:8px 12px;">
        <div style="font-size:11px; color:#64748b; font-weight:600;">TENSILE STRENGTH (σ_UTS)</div>
        <div style="font-size:20px; color:#0f172a; font-weight:700;">{res['uts']:.1f} MPa
          <span style="font-size:12px; color:#d97706; font-weight:600;">({res['uts']/p['X']*100:.0f}% X)</span>
        </div>
      </div>
      <div style="flex:1; background:#ffffff; border:1px solid #cbd5e1; border-radius:8px; padding:8px 12px;">
        <div style="font-size:11px; color:#64748b; font-weight:600;">FRACTURE STRAIN &amp; ANISOTROPY</div>
        <div style="font-size:20px; color:#0f172a; font-weight:700;">{res['ef']:.2f}%
          <span style="font-size:12px; color:#475569; font-weight:600;">(E₁/E₂ = {res['anisotropy_ratio']:.2f}×)</span>
        </div>
      </div>
      <div style="flex:1.15; background:#f8fafc; border-left:4px solid #2563eb; border-top:1px solid #cbd5e1; border-right:1px solid #cbd5e1; border-bottom:1px solid #cbd5e1; border-radius:8px; padding:8px 12px;">
        <div style="font-size:11px; color:#2563eb; font-weight:700;">PREDICTED FAILURE MODE</div>
        <div style="font-size:14px; color:#0f172a; font-weight:700; margin-top:2px;">{res['failure_mode']}</div>
      </div>
    </div>
    """

    # 2. Render 3-panel Matplotlib figure into PNG buffer
    plt.rcParams.update({
        "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#cbd5e1", "font.size": 8.5
    })
    fig = plt.figure(figsize=(12.0, 3.65), dpi=105)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.2, 0.95], wspace=0.28)

    # Panel 1: Microstructure & Specimen
    ax1 = fig.add_subplot(gs[0])
    ax1.set_xlim(-1.45, 1.45); ax1.set_ylim(-1.45, 1.45)
    ax1.set_aspect("equal"); ax1.axis("off")
    ax1.set_title(f"Raster & Loading (Δθ = {res['dtheta']:.0f}°)", fontsize=9.5, fontweight="bold")

    clip_rect = patches.FancyBboxPatch(
        (-0.72, -0.72), 1.44, 1.44,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor="#f8fafc", edgecolor="#334155", linewidth=1.6, zorder=2
    )
    ax1.add_patch(clip_rect)

    spacing = np.interp(infill_pct, [20, 100], [0.28, 0.11])
    lw_bead = np.interp(layer_h, [0.10, 0.40], [2.2, 4.2]) * np.interp(infill_pct, [20, 100], [0.65, 1.0])

    ang = np.deg2rad(raster_deg)
    dx, dy = np.cos(ang), np.sin(ang)
    nx, ny = -dy, dx
    for d in np.arange(-1.4, 1.45, spacing):
        line, = ax1.plot([d * nx - 1.6 * dx, d * nx + 1.6 * dx],
                         [d * ny - 1.6 * dy, d * ny + 1.6 * dy],
                         color=base["color"], alpha=0.85, lw=lw_bead, zorder=3)
        line.set_clip_path(clip_rect)

    l_rad = np.deg2rad(load_deg)
    lx, ly = np.cos(l_rad), np.sin(l_rad)
    for sign in (+1, -1):
        ax1.annotate("", xy=(sign * 1.35 * lx, sign * 1.35 * ly),
                     xytext=(sign * 0.82 * lx, sign * 0.82 * ly),
                     arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color="#dc2626", lw=2.4),
                     zorder=5)
    ax1.text(1.36 * lx, 1.36 * ly, " F", color="#dc2626", fontweight="bold", fontsize=9.5, ha="center", va="center")

    # Panel 2: Stress-Strain Curve
    ax2 = fig.add_subplot(gs[1])
    e_cur, s_cur = generate_stress_strain(res["E_eff"], res["uts"], res["ef"])
    e_0, s_0 = generate_stress_strain(ref_0["E_eff"], ref_0["uts"], ref_0["ef"])
    e_45, s_45 = generate_stress_strain(ref_45["E_eff"], ref_45["uts"], ref_45["ef"])
    e_90, s_90 = generate_stress_strain(ref_90["E_eff"], ref_90["uts"], ref_90["ef"])

    ax2.plot(e_0, s_0, ls="--", lw=1.2, color="#94a3b8", label="0° Ref")
    ax2.plot(e_45, s_45, ls="-.", lw=1.2, color="#f59e0b", label="45° Ref")
    ax2.plot(e_90, s_90, ls=":", lw=1.3, color="#64748b", label="90° Ref")
    ax2.plot(e_cur, s_cur, lw=2.5, color=base["color"], label="Current")
    ax2.scatter([e_cur[-1]], [s_cur[-1]], color="#dc2626", s=34, zorder=5)

    ax2.set_title("Representative Stress–Strain Curve", fontsize=9.5, fontweight="bold")
    ax2.set_xlabel("Axial Strain, ε (%)")
    ax2.set_ylabel("Stress, σ (MPa)")
    ax2.set_xlim(0, max(e_0[-1], e_cur[-1]) * 1.12)
    ax2.set_ylim(0, max(s_0.max(), s_cur.max()) * 1.18)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="best", fontsize=7.5, frameon=True)

    # Panel 3: Polar Anisotropy
    ax3 = fig.add_subplot(gs[2], projection="polar")
    angs = np.linspace(0, 360, 181)
    rads = np.deg2rad(angs)
    E_pol = [compute_effective_properties(p, 0.0, a)["E_eff"] / p["E1"] for a in angs]
    S_pol = [compute_effective_properties(p, 0.0, a)["uts"] / p["X"] for a in angs]

    ax3.plot(rads, E_pol, color="#2563eb", lw=1.9, label="E(θ)/E₁")
    ax3.fill(rads, E_pol, color="#2563eb", alpha=0.10)
    ax3.plot(rads, S_pol, color="#d97706", lw=1.6, ls="--", label="σ_UTS/X")
    cur_rad = np.deg2rad(res["dtheta"])
    ax3.plot([cur_rad, cur_rad], [0, 1.05], color="#dc2626", lw=1.9, label=f"Δθ={res['dtheta']:.0f}°")
    ax3.scatter([cur_rad], [res["E_eff"] / p["E1"]], color="#dc2626", s=30, zorder=5)

    ax3.set_title("Polar Anisotropy", fontsize=9.5, fontweight="bold", pad=10)
    ax3.set_ylim(0, 1.08)
    ax3.set_yticks([0.25, 0.50, 0.75, 1.0])
    ax3.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=3, fontsize=7.2, frameon=False)

    fig.subplots_adjust(left=0.03, right=0.97, top=0.82, bottom=0.19, wspace=0.28)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=105)
    plt.close(fig)
    plot_img.value = buf.getvalue()

    # 3. Update Engineering Interpretation Banner
    interp_html.value = f"""
    <div style="background:#f8fafc; border-left:4px solid #2563eb; border-top:1px solid #cbd5e1;
                border-right:1px solid #cbd5e1; border-bottom:1px solid #cbd5e1; border-radius:8px;
                padding:8px 14px; margin:4px 0 6px 0; font-family:sans-serif; font-size:12.5px; color:#1e293b; line-height:1.45;">
      <b>Engineering Interpretation ({res['failure_mode']}):</b> {res['mode_desc']}<br>
      <b>Material ({mat_name}):</b> {base['note']} &nbsp;|&nbsp;
      <b>Process Impact:</b> At <b>{infill_pct}% infill</b>, <b>{layer_h:.2f} mm</b> layer height, and <b>{bond_qual:.2f}</b> bonding quality,
      transverse (90°) strength is <b>{(p['Y']/p['X'])*100:.0f}%</b> of longitudinal (0°) strength.
    </div>
    """


# Bind all widgets
for w in [w_mat, w_raster, w_load, w_infill, w_bond, w_layer]:
    w.observe(update_dashboard, names="value")

row_top = widgets.HBox(
    [w_mat, widgets.HTML("<b style='font-size:12px; color:#475569; margin-left:12px;'>Presets:</b>"), b_0, b_45, b_90],
    layout=widgets.Layout(align_items="center", gap="8px", flex_wrap="wrap")
)
sliders_left = widgets.VBox([w_raster, w_load], layout=widgets.Layout(width="49%"))
sliders_right = widgets.VBox([w_infill, w_bond, w_layer], layout=widgets.Layout(width="49%"))

controls_box = widgets.VBox(
    [
        row_top,
        widgets.HBox([sliders_left, sliders_right], layout=widgets.Layout(justify_content="space-between", align_items="center"))
    ],
    layout=widgets.Layout(border="1px solid #cbd5e1", border_radius="8px", padding="8px 12px", background_color="#f8fafc", gap="6px")
)

display(controls_box, kpi_html, plot_img, interp_html, eq_accordion)
update_dashboard()
