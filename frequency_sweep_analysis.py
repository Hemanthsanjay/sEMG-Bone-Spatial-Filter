import numpy as np
import matplotlib.pyplot as plt
from impedance_solver import solv

epsilon_0 = 8.854e-12  
tissues = {
    'Normal': {
        'freq': [100, 500, 1000, 10000, 100000, 1000000],  
        'sig': [0.00256, 0.00246, 0.00263, 0.01434, 0.13407, 0.88275], 
        'epsi': [360361.5, 96471, 45269.7, 5871.5, 355.5, 44]
    },
    'Tumor': {
        'freq': [100, 500, 1000, 10000, 100000, 1000000],  
        'sig': [0.009375, 0.01109, 0.01355, 0.03055, 0.38701, 2.364],  
        'epsi': [4846300, 1160402, 437278, 49707, 4139, 453.7]
    }
}

fem = solv(length=0.01, width=0.01, nx=20, ny=20)

results = {}
for tissue_name, params in tissues.items():
    print(f"\nSimulating {tissue_name}...")
    impedances = []
    phases = []

    for i, freq in enumerate(params['freq']):
        sigma = params['sig'][i]
        epsilon = params['epsi'][i] * epsilon_0

        V, Z, I = fem.solve(sigma, epsilon, freq, voltage=1.0)
        impedances.append(np.abs(Z))
        phases.append(np.angle(Z, deg=True))

        print(f"  {freq/1000:>8.1f} kHz: |Z| = {np.abs(Z):.2e} Ω, ∠Z = {np.angle(Z, deg=True):>6.2f}°")

    results[tissue_name] = {
        'frequencies': params['freq'],
        'impedances': impedances,
        'phases': phases
    }

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

for tissue_name, data in results.items():
    ax1.loglog(data['frequencies'], data['impedances'], 'o-', linewidth=2, 
               markersize=8, label=tissue_name)

ax1.set_xlabel('Frequency (Hz)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Impedance Magnitude |Z| (Ω)', fontsize=12, fontweight='bold')
ax1.set_title('Tissue Impedance: Magnitude vs Frequency', fontsize=14, fontweight='bold')
ax1.grid(True, which='both', alpha=0.3)
ax1.legend(fontsize=11)

for tissue_name, data in results.items():
    ax2.semilogx(data['frequencies'], data['phases'], 'o-', linewidth=2, 
                 markersize=8, label=tissue_name)

ax2.set_xlabel('Frequency (Hz)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Impedance Phase ∠Z (degrees)', fontsize=12, fontweight='bold')
ax2.set_title('Tissue Impedance: Phase vs Frequency', fontsize=14, fontweight='bold')
ax2.grid(True, which='both', alpha=0.3)
ax2.legend(fontsize=11)

plt.tight_layout()
plt.savefig('impedance_bode_plot.png', dpi=300, bbox_inches='tight')
print("\nimpedance_bode_plot.png saved")

fig2, (ax3, ax4) = plt.subplots(2, 1, figsize=(12, 10))

freqs = results['Normal']['frequencies']
Z_normal = np.array(results['Normal']['impedances'])
Z_tumor = np.array(results['Tumor']['impedances'])
ratios = Z_normal / Z_tumor

ax3.semilogx(freqs, ratios, 'ro-', linewidth=2, markersize=10)
ax3.set_xlabel('Frequency (Hz)', fontsize=12, fontweight='bold')
ax3.set_ylabel('Impedance Ratio (Normal/Tumor)', fontsize=12, fontweight='bold')
ax3.set_title('Tissue Discrimination: Normal-to-Tumor Impedance Ratio', 
              fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.axhline(y=1, color='k', linestyle='--', alpha=0.5, label='Equal impedance')
ax3.legend(fontsize=11)

sigma_ratio = np.array(tissues['Tumor']['sig']) / np.array(tissues['Normal']['sig'])
eps_ratio = np.array(tissues['Tumor']['epsi']) / np.array(tissues['Normal']['epsi'])

ax4.loglog(freqs, sigma_ratio, 's-', linewidth=2, markersize=8, label='Conductivity Ratio')
ax4.loglog(freqs, eps_ratio, '^-', linewidth=2, markersize=8, label='Permittivity Ratio')
ax4.set_xlabel('Frequency (Hz)', fontsize=12, fontweight='bold')
ax4.set_ylabel('Property Ratio (Tumor/Normal)', fontsize=12, fontweight='bold')
ax4.set_title('Electrical Property Ratios vs Frequency', fontsize=14, fontweight='bold')
ax4.grid(True, which='both', alpha=0.3)
ax4.legend(fontsize=11)
ax4.axhline(y=1, color='k', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('tissue_property_analysis.png', dpi=300, bbox_inches='tight')
print("tissue_property_analysis saved")
plt.show()
