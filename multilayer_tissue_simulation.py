import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from impedance_solver import solv

epsilon_0 = 8.854e-12 
class MultilayerTissueSimulator:
    def __init__(self, width=0.01, electrode_thickness=0.001, 
                 tissue_thickness=0.008, nx=30, ny=50):
        self.width = width
        self.electrode_thickness = electrode_thickness
        self.tissue_thickness = tissue_thickness
        self.total_height = 2 * electrode_thickness + tissue_thickness
        self.fem = solv(width, self.total_height, nx, ny)
        self.sigma_electrode = 1.5e7  
        self.epsilon_electrode = epsilon_0

    def setup_materials(self, sigma_tissue, epsilon_tissue):
        sigma_array = np.zeros(self.fem.n_elements)
        epsilon_array = np.zeros(self.fem.n_elements)

        for e_id, element in enumerate(self.fem.elements):
            element_nodes = self.fem.nodes[element]
            y_center = np.mean(element_nodes[:, 1])

            if y_center < self.electrode_thickness:
                sigma_array[e_id] = self.sigma_electrode
                epsilon_array[e_id] = self.epsilon_electrode
            elif y_center > (self.electrode_thickness + self.tissue_thickness):
                sigma_array[e_id] = self.sigma_electrode
                epsilon_array[e_id] = self.epsilon_electrode
            else:
                sigma_array[e_id] = sigma_tissue
                epsilon_array[e_id] = epsilon_tissue

        return sigma_array, epsilon_array

    def simulate(self, sigma_tissue, epsilon_tissue, frequency):
        sigma_array, epsilon_array = self.setup_materials(sigma_tissue, epsilon_tissue)
        V, Z, I = self.fem.solve(sigma_array, epsilon_array, frequency, voltage=1.0)
        return V, Z, I, sigma_array, epsilon_array


print("IMPEDANCE SIMULATION")


sim = MultilayerTissueSimulator(width=0.01, electrode_thickness=0.001, 
                                tissue_thickness=0.008, nx=30, ny=50)


tissue_types = {
    'Normal Tissue (1 kHz)': {
        'sigma': 0.00263,
        'epsilon_r': 45269.7,
        'color': 'blue'
    },
    'Tumor Tissue (1 kHz)': {
        'sigma': 0.01355,
        'epsilon_r': 437278,
        'color': 'red'
    }
}

frequencies = [100, 500, 1000, 10000, 100000, 1000000]  # Hz

results = {}

for tissue_name, params in tissue_types.items():
    print(f"{tissue_name}:")
    impedances = []
    phases = []

    for freq in frequencies:
        epsilon = params['epsilon_r'] * epsilon_0
        V, Z, I, sigma_arr, eps_arr = sim.simulate(params['sigma'], epsilon, freq)

        impedances.append(np.abs(Z))
        phases.append(np.angle(Z, deg=True))

        print(f"  {freq/1000:>8.1f} kHz: |Z| = {np.abs(Z):.2e} Ω, ∠Z = {np.angle(Z, deg=True):>6.2f}°")

    results[tissue_name] = {
        'frequencies': frequencies,
        'impedances': impedances,
        'phases': phases,
        'color': params['color']
    }

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

for tissue_name, data in results.items():
    ax1.loglog(data['frequencies'], data['impedances'], 'o-', 
              color=data['color'], linewidth=2, markersize=8, label=tissue_name)

ax1.set_xlabel('Frequency (Hz)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Impedance Magnitude |Z| (Ω)', fontsize=12, fontweight='bold')
ax1.set_title('Multilayer Configuration: Impedance vs Frequency', fontsize=14, fontweight='bold')
ax1.grid(True, which='both', alpha=0.3)
ax1.legend(fontsize=11)

for tissue_name, data in results.items():
    ax2.semilogx(data['frequencies'], data['phases'], 'o-', 
                color=data['color'], linewidth=2, markersize=8, label=tissue_name)

ax2.set_xlabel('Frequency (Hz)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Phase ∠Z (degrees)', fontsize=12, fontweight='bold')
ax2.set_title('Multilayer Configuration: Phase vs Frequency', fontsize=14, fontweight='bold')
ax2.grid(True, which='both', alpha=0.3)
ax2.legend(fontsize=11)

plt.tight_layout()
plt.savefig('multilayer_impedance_results.png', dpi=300, bbox_inches='tight')
print("\nmultilayer_impedance_results.png saved")
plt.show()
