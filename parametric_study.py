import numpy as np
import matplotlib.pyplot as plt
from impedance_solver import solv

epsilon_0 = 8.854e-12  
frequency = 1000  
specimen_size = 0.01  

fem = solv(length=specimen_size, width=specimen_size, nx=20, ny=20)


print("CONDUCTIVITY SWEEP")


sigma_values = np.logspace(-4, 0, 20) 
epsilon_r_fixed = 50000
epsilon_fixed = epsilon_r_fixed * epsilon_0

Z_vs_sigma = []
phase_vs_sigma = []

print(f"\nFixed: ε_r = {epsilon_r_fixed}, f = {frequency} Hz\n")

for sigma in sigma_values:
    V, Z, I = fem.solve(sigma, epsilon_fixed, frequency, voltage=1.0)
    Z_vs_sigma.append(np.abs(Z))
    phase_vs_sigma.append(np.angle(Z, deg=True))

print(f"Simulated {len(sigma_values)} conductivity values")


print("PERMITTIVITY SWEEP")


epsilon_r_values = np.logspace(1, 6, 20)  
sigma_fixed = 0.01  

Z_vs_epsilon = []
phase_vs_epsilon = []

print(f"\nFixed: σ = {sigma_fixed} S/m, f = {frequency} Hz\n")

for epsilon_r in epsilon_r_values:
    epsilon = epsilon_r * epsilon_0
    V, Z, I = fem.solve(sigma_fixed, epsilon, frequency, voltage=1.0)
    Z_vs_epsilon.append(np.abs(Z))
    phase_vs_epsilon.append(np.angle(Z, deg=True))

print(f"Simulated {len(epsilon_r_values)} permittivity values")

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))

ax1.loglog(sigma_values, Z_vs_sigma, 'b-', linewidth=2)
ax1.set_xlabel('Conductivity σ (S/m)', fontsize=11, fontweight='bold')
ax1.set_ylabel('Impedance Magnitude |Z| (Ω)', fontsize=11, fontweight='bold')
ax1.set_title(f'Impedance vs Conductivity (ε_r={epsilon_r_fixed}, f={frequency}Hz)', 
              fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)

ax2.semilogx(sigma_values, phase_vs_sigma, 'r-', linewidth=2)
ax2.set_xlabel('Conductivity σ (S/m)', fontsize=11, fontweight='bold')
ax2.set_ylabel('Phase ∠Z (degrees)', fontsize=11, fontweight='bold')
ax2.set_title(f'Phase vs Conductivity (ε_r={epsilon_r_fixed}, f={frequency}Hz)', 
              fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)

ax3.loglog(epsilon_r_values, Z_vs_epsilon, 'b-', linewidth=2)
ax3.set_xlabel('Relative Permittivity ε_r', fontsize=11, fontweight='bold')
ax3.set_ylabel('Impedance Magnitude |Z| (Ω)', fontsize=11, fontweight='bold')
ax3.set_title(f'Impedance vs Permittivity (σ={sigma_fixed}S/m, f={frequency}Hz)', 
              fontsize=12, fontweight='bold')
ax3.grid(True, alpha=0.3)

ax4.semilogx(epsilon_r_values, phase_vs_epsilon, 'r-', linewidth=2)
ax4.set_xlabel('Relative Permittivity ε_r', fontsize=11, fontweight='bold')
ax4.set_ylabel('Phase ∠Z (degrees)', fontsize=11, fontweight='bold')
ax4.set_title(f'Phase vs Permittivity (σ={sigma_fixed}S/m, f={frequency}Hz)', 
              fontsize=12, fontweight='bold')
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('parametric_study.png', dpi=300, bbox_inches='tight')
print("\nparametric_study.png saved")
plt.show()
