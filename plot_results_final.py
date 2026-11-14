# Code by Rylan Stutters - github.com/RylanDS7

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import matplotlib.patches as patches
import scipy.constants
from simpeg import utils

mu0 = scipy.constants.mu_0

run_num = "013"
data_path = f"simPEG_data/{run_num}/"
analytic_path = "analytic_data/pub_analytic_data/"

# load and parse analytic data
Adata = np.zeros([24, 15, 15, 20])

appresA = np.load(analytic_path+'appres.npy')
impA = np.load(analytic_path+'imp.npy')
phaseA = np.load(analytic_path+'phase.npy')

Adata[:, :, :, 0] = impA[:, :, :, 0, 0].real # impedence_xx
Adata[:, :, :, 1] = impA[:, :, :, 0, 0].imag # impedence_xx
Adata[:, :, :, 2] = impA[:, :, :, 0, 1].real # impedance_xy
Adata[:, :, :, 3] = impA[:, :, :, 0, 1].imag # impedance_xy
Adata[:, :, :, 4] = impA[:, :, :, 1, 0].real # impedence_yx       
Adata[:, :, :, 5] = impA[:, :, :, 1, 0].imag # impedence_yx         
Adata[:, :, :, 6] = impA[:, :, :, 1, 1].real # impedance_yy
Adata[:, :, :, 7] = impA[:, :, :, 1, 1].imag # impedance_yy

Adata[:, :, :, 8] = impA[:, :, :, 2, 0].real # tipper_zx       
Adata[:, :, :, 9] = impA[:, :, :, 2, 0].imag # tipper_zx          
Adata[:, :, :, 10] = impA[:, :, :, 2, 1].real # tipper_zy  
Adata[:, :, :, 11] = impA[:, :, :, 2, 1].imag # tipper_zy 

Adata[:, :, :, 12] = appresA[:, :, :, 0, 0] # rho_xx
Adata[:, :, :, 13] = appresA[:, :, :, 0, 1] # rho_xy
Adata[:, :, :, 14] = appresA[:, :, :, 1, 0] # rho_yx
Adata[:, :, :, 15] = appresA[:, :, :, 1, 1] # rho_yy
Adata[:, :, :, 16] = phaseA[:, :, :, 0, 0] # phase_xx
Adata[:, :, :, 17] = phaseA[:, :, :, 0, 1] # phase_xy
Adata[:, :, :, 18] = phaseA[:, :, :, 1, 0] + 180 # phase_yx
Adata[:, :, :, 19] = phaseA[:, :, :, 1, 1] # phase_yy


# load and parse simPEG data
dpred = np.load(data_path+'dpredVA.npy')
freqs = np.load(data_path+'freqsVA.npy')
rx_locs = np.load(data_path+'rx_locsVA.npy')

dpred = dpred.reshape(len(freqs), 20, len(rx_locs))
data = np.zeros_like(dpred)

data[:, 0, :] = dpred[:, 6, :] # Zxx -> Zyy
data[:, 1, :] = dpred[:, 7, :]

data[:, 2, :] = dpred[:, 4, :] # Zxy -> Zyx
data[:, 3, :] = dpred[:, 5, :]

data[:, 4, :] = dpred[:, 2, :] # Zyx -> Zxy
data[:, 5, :] = dpred[:, 3, :]

data[:, 6, :] = dpred[:, 0, :] # Zyy -> Zxx
data[:, 7, :] = dpred[:, 1, :]

data[:, 8, :] = -dpred[:, 10, :] # Tzx -> -Tzy
data[:, 9, :] = -dpred[:, 11, :]

data[:, 10, :] = -dpred[:, 8, :] # Tzy -> -Tzx
data[:, 11, :] = -dpred[:, 9, :]

data[:, 12, :] = dpred[:, 15, :] # rhoxx -> rhoyy
data[:, 13, :] = dpred[:, 14, :] # rhoxy -> rhoyx
data[:, 14, :] = dpred[:, 13, :] # rhoyx -> rhoxy
data[:, 15, :] = dpred[:, 12, :] # rhoyy -> rhoxx

data[:, 16, :] = dpred[:, 19, :] # phasexx -> phaseyy
data[:, 17, :] = dpred[:, 18, :] # phasexy -> phaseyx
data[:, 18, :] = dpred[:, 17, :] # phaseyx -> phasexy
data[:, 19, :] = dpred[:, 16, :] # phaseyy -> phasexx

data = data.reshape(len(freqs), 20, 15, 15) # reshape for xy rx locs
data = data.transpose(0, 1, 3, 2)   # rotate coordinates into z down convention

n_profiles = 15        # number of profiles (lines)
n_per_profile = 15     # receivers per profile
spacing = 250.0        # m, both along-profile and between profiles

x = (np.arange(n_per_profile) - (n_per_profile - 1) / 2) * spacing

plot_freqs_ind = np.arange(len(freqs))


# ======================
# Impedance percent residuals at (0,0) table
# ======================

# Component indices: 2=Zxy real, 3=Zxy imag, 4=Zyx real, 5=Zyx imag
comps = {"ZxyR": 2, "ZxyI": 3, "ZyxR": 4, "ZyxI": 5}

rows = []
for cname, c in comps.items():
    sim = data[:, c, 7, 7]       # simPEG: (freq, comp, ix, iy)
    ana = Adata[:, 7, 7, c]      # analytic: (freq, ix, iy, comp)
    pct = 100.0 * (sim - ana) / np.abs(ana)
    rows.append(pct)

table = pd.DataFrame(np.array(rows).T, columns=list(comps.keys()))
table.insert(0, "Freq (Hz)", freqs)

# Display
pd.set_option("display.float_format", lambda v: f"{v:.3f}")
print(f"Percent residuals (simPEG - analytic) / |analytic| * 100 at receiver (x={x[7]:.0f}, y={x[7]:.0f}) m\n")
print(table.to_string(index=False))


# ======================
# Global style (applies to all figures below)
# ======================

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
    "lines.linewidth": 2.0,
    "lines.markersize": 7,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 100,
})

SUPTITLE_KW = dict(fontsize=22, fontweight="bold")
LEG_KW = dict(loc="best", framealpha=0.9)
SAVE_KW = dict(dpi=150, bbox_inches="tight")

C_SIM, C_ANA, C_CALC = "tab:blue", "tab:orange", "tab:green"


# ======================
# Impedance percent residuals vs frequency at receiver (0,0)
# ======================

comps = {"Re($Z_{xy}$)": 2, "Im($Z_{xy}$)": 3, "Re($Z_{yx}$)": 4, "Im($Z_{yx}$)": 5}
colors = ["tab:blue", "tab:red", "tab:green", "tab:purple"]
markers = ["o", "s", "^", "D"]

fig, ax = plt.subplots(figsize=(14, 9))

for (name, c), col, mk in zip(comps.items(), colors, markers):
    sim = data[:, c, 7, 7]
    ana = Adata[:, 7, 7, c]
    pct = 100.0 * (sim - ana) / np.abs(ana)
    ax.plot(freqs, pct, linestyle='-', marker=mk, markersize=8, color=col, label=name)

ax.axhline(0, color='k', linewidth=1, alpha=0.6)    # zero-residual reference
ax.set_xscale('log')
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('Percent Residual (%)')
ax.grid(True, which='both', alpha=0.3)
ax.legend(ncol=2, loc='best', framealpha=0.9)
ax.set_title(f'Impedance Percent Residuals vs Frequency at Receiver (x={x[7]:.0f}, y={x[7]:.0f}) m',
             fontsize=20, fontweight='bold', pad=12)

fig.tight_layout()
fig.savefig(f"figure_out/{run_num}/impedance_residuals_vs_freq.png", **SAVE_KW)
plt.close(fig)

# ======================
# Impedances for individual freqs
# ======================

labels = ['Real Impedance xy', 'Imag Impedance xy',
          'Real Impedance yx', 'Imag Impedance yx']

for j in plot_freqs_ind:
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharex=True)
    axes = axes.flatten()

    for i, (ax, label) in enumerate(zip(axes, labels)):
        ax.plot(x, data[j, i+2, :, 7], 'o-', color=C_SIM, markersize=5, label="Simulated")
        ax.plot(x, Adata[j, :, 7, i+2], '--', color=C_ANA, marker='x', markersize=7, label="Analytic")
        if i % 2 == 0:  # Real Impedance plotting
            ax.set_ylabel('Real Impedance (Ω)')
        else:           # Imag Impedance plotting
            ax.set_ylabel('Imag Impedance (Ω)')

        ax.set_title(label, pad=10)
        ax.ticklabel_format(axis='y', style='sci', scilimits=(-3, 3))
        ax.grid(True, which='both', alpha=0.3)
        ax.legend(**LEG_KW)

    for ax in axes[4:]:            # x label only on the bottom row
        ax.set_xlabel('Northing (m)')

    fig.suptitle(f'Impedance along Cut at y=0 for {freqs[j]} Hz', **SUPTITLE_KW)
    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=2.5, w_pad=2.5)
    fig.align_ylabels(axes)
    fig.savefig(f"figure_out/{run_num}/compare{freqs[j]}Hz.png", **SAVE_KW)
    plt.close(fig)


# ======================
# App rho and phase for individual freqs
# ======================

labels = ['App Resistivity xy', 'Phase xy', 'App Resistivity yx', 'Phase yx']
ylabels = ['Apparent Resistivity (Ω·m)', 'Phase (°)', 'Apparent Resistivity (Ω·m)', 'Phase (°)']

for j in plot_freqs_ind:
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharex=True)
    axes = axes.flatten()

    # Three series per panel, distinguished by color AND line/marker style
    calc_kw = dict(color=C_CALC, linestyle='-',  marker='.', markersize=9)
    sim_kw  = dict(color=C_SIM,  linestyle='None', marker='o', markersize=7,
                   markerfacecolor='none', markeredgewidth=1.8)
    ana_kw  = dict(color=C_ANA,  linestyle='--', marker='x', markersize=7)

    axes[0].plot(x, data[j, 13, :, 7], 'o-', color=C_SIM, markersize=5, label="Simulated")
    axes[0].plot(x, np.abs(Adata[j, :, 7, 2] + Adata[j, :, 7, 3]*1j)**2 / (mu0 * 2 * np.pi * freqs[j]), '--', color=C_ANA, marker='x', markersize=7, label="Analytic")

    axes[1].plot(x, data[j, 17, :, 7], 'o-', color=C_SIM, markersize=5, label="Simulated")
    axes[1].plot(x, np.angle(Adata[j, :, 7, 2] + Adata[j, :, 7, 3]*1j, deg=True), '--', color=C_ANA, marker='x', markersize=7, label="Analytic")

    axes[2].plot(x, data[j, 14, :, 7], 'o-', color=C_SIM, markersize=5, label="Simulated")
    axes[2].plot(x, np.abs(Adata[j, :, 7, 4] + Adata[j, :, 7, 5]*1j)**2 / (mu0 * 2 * np.pi * freqs[j]), '--', color=C_ANA, marker='x', markersize=7, label="Analytic")

    axes[3].plot(x, data[j, 18, :, 7], 'o-', color=C_SIM, markersize=5, label="Simulated")
    axes[3].plot(x, np.angle(Adata[j, :, 7, 4] + Adata[j, :, 7, 5]*1j, deg=True), '--', color=C_ANA, marker='x', markersize=7, label="Analytic")

    for ax, title, yl in zip(axes, labels, ylabels):
        ax.set_title(title, pad=10)
        ax.set_ylabel(yl)
        ax.grid(True, which='both', alpha=0.3)
        ax.legend(**LEG_KW)

    for ax in axes[2:]:            # x label only on the bottom row
        ax.set_xlabel('Northing (m)')

    fig.suptitle(f'Apparent Resistivity and Phase along Cut at y=0 for {freqs[j]} Hz', **SUPTITLE_KW)
    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=2.5, w_pad=2.5)
    fig.align_ylabels(axes)
    fig.savefig(f"figure_out/{run_num}/compareRho{freqs[j]}Hz.png", **SAVE_KW)
    plt.close(fig)


# ======================
# Impedance percent residuals for individual freqs
# ======================

labels = ['Real Impedance xy', 'Imag Impedance xy', 'Real Impedance yx', 'Imag Impedance yx']

for j in plot_freqs_ind:
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharex=True)
    axes = axes.flatten()

    for i, (ax, label) in enumerate(zip(axes, labels)):
        ax.plot(x, 100 * (data[j, i+2, :, 7] - Adata[j, :, 7, i+2]) / Adata[j, :, 7, i+2],
                'o-', color=C_SIM, markersize=6)
        ax.axhline(0, color='k', linewidth=1, alpha=0.6)   # zero-residual reference line
        ax.set_ylabel('Percent Difference (%)')
        ax.set_title(label, pad=10)
        ax.grid(True, which='both', alpha=0.3)

    for ax in axes[2:]:            # x label only on the bottom row
        ax.set_xlabel('Northing (m)')

    fig.suptitle(f'Impedance Percent Residuals along Cut at y=0 for {freqs[j]} Hz', **SUPTITLE_KW)
    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=2.5, w_pad=2.5)
    fig.align_ylabels(axes)
    fig.savefig(f"figure_out/{run_num}/residuals{freqs[j]}Hz.png", **SAVE_KW)
    plt.close(fig)