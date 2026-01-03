import numpy as np
from impedance_solver import solv

epsilon_0 = 8.854e-12  # F/m

def run_custom_simulation():
    print("CUSTOM TISSUE IMPEDANCE SIMULATION")
    print("\nEnter tissue electrical properties and simulation parameters:")
    print("(Press Enter to use default values shown in brackets)\n")

    try:
        sigma_input = input("Conductivity σ (S/m) [0.01]: ").strip()
        sigma = float(sigma_input) if sigma_input else 0.01

        epsilon_r_input = input("Relative permittivity ε_r [50000]: ").strip()
        epsilon_r = float(epsilon_r_input) if epsilon_r_input else 50000

        freq_input = input("Frequency (Hz) [1000]: ").strip()
        frequency = float(freq_input) if freq_input else 1000

        length_input = input("Specimen length (mm) [10]: ").strip()
        length = float(length_input) / 1000 if length_input else 0.01

        width_input = input("Specimen width (mm) [10]: ").strip()
        width = float(width_input) / 1000 if width_input else 0.01

        voltage_input = input("Applied voltage (V) [1.0]: ").strip()
        voltage = float(voltage_input) if voltage_input else 1.0

        nx_input = input("Mesh elements in x [20]: ").strip()
        nx = int(nx_input) if nx_input else 20

        ny_input = input("Mesh elements in y [20]: ").strip()
        ny = int(ny_input) if ny_input else 20

    except ValueError:
        print("\nError: Invalid input. Using default values.")
        sigma = 0.01
        epsilon_r = 50000
        frequency = 1000
        length = 0.01
        width = 0.01
        voltage = 1.0
        nx = 20
        ny = 20

    epsilon = epsilon_r * epsilon_0

    print("\n" + "=" * 70)
    print("SIMULATION PARAMETERS")
    print("=" * 70)
    print(f"Conductivity (σ):           {sigma:.6e} S/m")
    print(f"Relative Permittivity (ε_r): {epsilon_r:.6e}")
    print(f"Permittivity (ε):           {epsilon:.6e} F/m")
    print(f"Frequency (f):              {frequency:.2f} Hz ({frequency/1000:.2f} kHz)")
    print(f"Angular Frequency (ω):      {2*np.pi*frequency:.6e} rad/s")
    print(f"Specimen dimensions:        {length*1000:.2f} × {width*1000:.2f} mm")
    print(f"Applied voltage:            {voltage:.2f} V")
    print(f"Mesh resolution:            {nx} × {ny} elements")
    print(f"Total nodes:                {(nx+1)*(ny+1)}")

    omega = 2 * np.pi * frequency
    sigma_complex = sigma + 1j * omega * epsilon
    print(f"\nComplex conductivity:       {sigma:.3e} + j{omega*epsilon:.3e} S/m")
    print(f"                            = {np.abs(sigma_complex):.3e} ∠{np.angle(sigma_complex, deg=True):.2f}°")

    print("\n" + "=" * 70)
    print("RUNNING FEM SIMULATION...")
    print("=" * 70)

    fem = solv(length, width, nx, ny)
    V, Z, I = fem.solve(sigma, epsilon, frequency, voltage=voltage)

    print("\n" + "=" * 70)
    print("SIMULATION RESULTS")
    print("=" * 70)

    Z_magnitude = np.abs(Z)
    Z_phase = np.angle(Z, deg=True)
    I_magnitude = np.abs(I)
    I_phase = np.angle(I, deg=True)

    print(f"\nImpedance (Z):")
    print(f"  Magnitude:  |Z| = {Z_magnitude:.6e} Ω")
    print(f"  Phase:      ∠Z  = {Z_phase:.4f}°")
    print(f"  Rectangular:     {Z.real:.4e} + j{Z.imag:.4e} Ω")

    print(f"\nCurrent (I):")
    print(f"  Magnitude:  |I| = {I_magnitude:.6e} A")
    print(f"  Phase:      ∠I  = {I_phase:.4f}°")
    print(f"  Rectangular:     {I.real:.4e} + j{I.imag:.4e} A")

    resistance = Z.real
    reactance = Z.imag
    conductance = 1/Z_magnitude if Z_magnitude > 0 else 0

    print(f"\nDerived Properties:")
    print(f"  Resistance (R):   {resistance:.6e} Ω")
    print(f"  Reactance (X):    {reactance:.6e} Ω")
    print(f"  Conductance (G):  {conductance:.6e} S")
    print(f"  Power Factor:     {np.cos(Z_phase * np.pi/180):.4f}")

    print("\n" + "=" * 70)

    again = input("\nRun another simulation? (y/n): ").strip().lower()
    if again == 'y':
        print("\n")
        run_custom_simulation()
    else:
        print("\nclosed")

if __name__ == "__main__":
    run_custom_simulation()
