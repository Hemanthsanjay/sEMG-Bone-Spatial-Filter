import numpy as np
from scipy.special import k0
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os, warnings
warnings.filterwarnings("ignore")


FS        = 2048          
CV        = 4.0            
RHO0      = 10.0           
SIGMA_ML  = 0.5            
SIGMA_MT  = 0.1            
SIGMA_B   = 0.02           
SCALE     = np.sqrt(SIGMA_ML / SIGMA_MT)  
IZ_Z      = 0.0            
TENDON    = 62.0           
SD_Z1     = TENDON / 2.0   
SD_Z2     = SD_Z1 + 5.0   
X_BONE    = RHO0                                          
R_COEFF   = (SIGMA_MT - SIGMA_B)/(SIGMA_MT + SIGMA_B)    
DP_X      = np.linspace(-20, 20, 9)   
NZ        = 512
Z_MAX     = TENDON * 2.0
Z_ARR     = np.linspace(-Z_MAX, Z_MAX, NZ)
DZ        = Z_ARR[1] - Z_ARR[0]
KZ_ARR    = np.fft.fftfreq(NZ, d=DZ / (2*np.pi))  



def rosenfalck_vm(xi: np.ndarray) -> np.ndarray:
    
    return np.where(xi >= 0, 96.0 * xi**3 * np.exp(-xi) - 90.0, -90.0)


def transmembrane_current(z: np.ndarray, t_ms: float,
                           zi: float = IZ_Z) -> np.ndarray:
    dz = z[1] - z[0]

    u_R   = z - zi - CV * t_ms
    xi_R  = np.maximum(0.0, -u_R)
    top_R = (z >= zi) & (z <= zi + TENDON)
    dpsi_R = np.gradient(rosenfalck_vm(xi_R) * top_R, dz)

    u_L   = -z + zi - CV * t_ms
    xi_L  = np.maximum(0.0, -u_L)
    top_L = (z >= zi - TENDON) & (z <= zi)
    dpsi_L = np.gradient(rosenfalck_vm(xi_L) * top_L, dz)

    return dpsi_R - dpsi_L


def H_SD_vectorised(kz_arr: np.ndarray,
                    x_det: float, x_src: float, depth_src: float,
                    use_bone: bool = True) -> np.ndarray:
    r_d = np.sqrt((x_det - x_src)**2 + depth_src**2)
    r_i = np.sqrt((x_det - (2*X_BONE - x_src))**2 + depth_src**2)

    u   = np.abs(kz_arr) * SCALE           
    ud  = u * r_d
    H_m = np.where(ud > 1e-10,
                   k0(np.where(ud > 1e-10, ud, 1.0)) / (2.0 * SIGMA_MT),
                   0.0)

    if use_bone and r_i > 0:
        ui  = u * r_i
        H_i = np.where(ui > 1e-10,
                       R_COEFF * k0(np.where(ui > 1e-10, ui, 1.0))
                       / (2.0 * SIGMA_MT),
                       0.0)
        H_m = H_m + H_i

    sd_filt = np.exp(1j * kz_arr * SD_Z1) - np.exp(1j * kz_arr * SD_Z2)
    return H_m * sd_filt


def compute_muap(x_det: float, x_src: float, depth_src: float,
                 zi_offset: float = 0.0, n_fibres: int = 100,
                 use_bone: bool = True, n_time: int = 192) -> np.ndarray:
   
    zi    = IZ_Z + zi_offset
    t_arr = np.arange(n_time) / FS * 1e3       
    H_sd  = H_SD_vectorised(KZ_ARR, x_det, x_src, depth_src, use_bone)
    dkz   = KZ_ARR[1] - KZ_ARR[0]
    muap  = np.zeros(n_time)
    for ti, t_ms in enumerate(t_arr):
        i_zt         = transmembrane_current(Z_ARR, t_ms, zi=zi)
        I_hat        = np.fft.fft(i_zt) * DZ
        muap[ti]     = np.real(np.sum(H_sd * I_hat)) * dkz / (2*np.pi)
    muap *= n_fibres / 100.0
    return muap


def symmetric_mu_positions(n_mu: int = 40,
                            x_range=(-10.0, 10.0),
                            depth_range=(2.0, 16.0)):
    np.random.seed(42)
    half = n_mu // 2

    x_half     = np.random.uniform(*x_range,    half)
    depth_half = np.random.uniform(*depth_range, half)
    zi_half    = np.random.uniform(-5, 5,        half)
    nfib_half  = np.clip(np.random.exponential(50, half).astype(int)+10, 10, 200)

    x_all     = np.concatenate([ x_half,     -x_half])
    depth_all = np.concatenate([ depth_half,  depth_half])   
    zi_all    = np.concatenate([ zi_half,    -zi_half])      
    nfib_all  = np.concatenate([ nfib_half,   nfib_half])    

    return {'x': x_all, 'depth': depth_all,
            'zi_off': zi_all, 'n_fib': nfib_all}


def discharge_times(n_mu: int = 40, dur: float = 2.0,
                    min_r=8.0, max_r=35.0, cv_ipi=0.2):
    np.random.seed(7)
    rates = np.linspace(min_r, max_r, n_mu)
    times = []
    for r in rates:
        t, ts = 0.0, []
        ipi_mean = 1.0 / r
        while t < dur:
            ipi = max(np.random.normal(ipi_mean, cv_ipi * ipi_mean), 5e-3)
            t  += ipi
            if t < dur:
                ts.append(t)
        times.append(np.array(ts))
    return times


def simulate_emg(mus, dur=2.0, use_bone=True, n_time_muap=192):
    n_mu    = len(mus['x'])
    N_total = int(dur * FS)
    d_times = discharge_times(n_mu=n_mu, dur=dur)
    signals = np.zeros((9, N_total))

    for dp_idx, dp_x in enumerate(DP_X):
        print(f"   DP{dp_idx+1:1d} (x={dp_x:+5.0f} mm) ...", end="", flush=True)
        for mu_i in range(n_mu):
            muap = compute_muap(
                x_det     = dp_x,
                x_src     = mus['x'][mu_i],
                depth_src = mus['depth'][mu_i],
                zi_offset = mus['zi_off'][mu_i],
                n_fibres  = int(mus['n_fib'][mu_i]),
                use_bone  = use_bone,
                n_time    = n_time_muap
            )
            mlen = len(muap)
            for t_fire in d_times[mu_i]:
                idx0 = int(t_fire * FS)
                idx1 = min(idx0 + mlen, N_total)
                signals[dp_idx, idx0:idx1] += muap[:idx1-idx0]
        print(" done")

    return signals


from scipy.signal import butter, filtfilt

def rms_centroid(signals: np.ndarray):
    rms      = np.sqrt(np.mean(signals**2, axis=1))
    dp_nums  = np.arange(1, 10, dtype=float)
    return np.sum(dp_nums * rms)/(np.sum(rms)+1e-30), rms


def bandpass_emg(sig: np.ndarray, lo=10.0, hi=400.0, fs=FS, order=2) -> np.ndarray:
    b, a = butter(order, [lo/(fs/2), hi/(fs/2)], btype='band')
    if sig.ndim == 1:
        return filtfilt(b, a, sig)
    return np.array([filtfilt(b, a, row) for row in sig])
    rms     = np.sqrt(np.mean(signals**2, axis=1))
    dp_nums = np.arange(1, 10, dtype=float)
    return np.sum(dp_nums * rms)/(np.sum(rms)+1e-30), rms


def run_validation_checks(sig_m, sig_b, c_m, c_b):
    print("VALIDATION")

    checks = []

    vm_peak = rosenfalck_vm(np.array([3.0]))[0]
    ok = abs(vm_peak - 39.0) < 0.5
    print(f"\n[V1] Eq.16 Rosenfalck peak at ξ=3 mm")
    print(f"     Got: {vm_peak:.2f} mV   Expected: 39.0 mV   {'✓' if ok else '✗'}")
    checks.append(ok)

    ok = abs(c_m - 5.0) < 0.15
    print(f"\n[V2] Muscle-only RMS centroid ≈ 5.0 (symmetric baseline)")
    print(f"     Got: {c_m:.4f}   Tolerance: ±0.15   {'✓' if ok else '✗'}")
    checks.append(ok)

    ok = c_b > 5.1
    print(f"\n[V3] Bone/muscle centroid > 5.1  (paper's Fig.5b)")
    print(f"     Got: {c_b:.4f}   {'✓' if ok else '✗'}")
    checks.append(ok)

    shift = c_b - c_m
    ok = shift > 0
    print(f"\n[V4] Centroid shift > 0  (bone causes rightward shift)")
    print(f"     Shift: {shift:+.4f}   {'✓' if ok else '✗'}")
    checks.append(ok)

    rms4_m = np.sqrt(np.mean(sig_m[3]**2))
    rms4_b = np.sqrt(np.mean(sig_b[3]**2))
    ratio4 = rms4_b / (rms4_m + 1e-30)
    ok = 0.85 < ratio4 < 1.15
    print(f"\n[V5] DP4 RMS ratio (bone/muscle ÷ muscle-only) ≈ 1.0")
    print(f"     Ratio: {ratio4:.3f}   Tolerance: 0.85–1.15   {'✓' if ok else '✗'}")
    checks.append(ok)

    rms6_m = np.sqrt(np.mean(sig_m[5]**2))
    rms6_b = np.sqrt(np.mean(sig_b[5]**2))
    ratio6 = rms6_b / (rms6_m + 1e-30)
    ok = ratio6 > 1.05
    print(f"\n[V6] DP6 RMS ratio (bone/muscle ÷ muscle-only) > 1.05")
    print(f"     Ratio: {ratio6:.3f}   {'✓' if ok else '✗'}")
    checks.append(ok)

    H_test = H_SD_vectorised(np.array([0.0]), 0.0, 5.0, 8.0, use_bone=False)
    dc_at_zero = np.abs(H_test[0])
    ok = dc_at_zero < 1e-12
    print(f"\n[V7] SD transfer function H_SD(kz=0) = 0  (DC blocked)")
    print(f"     |H_SD(0)| = {dc_at_zero:.2e}   {'✓' if ok else '✗'}")
    checks.append(ok)

    z    = Z_ARR
    t1, t2, dt_cv = 4.0, 9.0, 5.0    
    i1 = transmembrane_current(z, t1)
    i2 = transmembrane_current(z, t2)
   
    def wavefront_z(iz, zz):
        iz_n = iz / (np.abs(iz).max() + 1e-30)
        for j in range(len(zz)):
            if zz[j] > 0 and iz_n[j] > 0.05:
                return zz[j]
        return 0.0
    p1 = wavefront_z(i1, z)
    p2 = wavefront_z(i2, z)
    cv_measured = abs(p2 - p1) / dt_cv
    ok = abs(cv_measured - CV) < 1.0
    print(f"\n[V8] Conduction velocity from wavefront propagation")
    print(f"     Wavefront at t={t1}ms: z={p1:.1f} mm,  t={t2}ms: z={p2:.1f} mm")
    print(f"     Measured: {cv_measured:.2f} mm/ms   Expected: {CV:.1f} mm/ms   {'✓' if ok else '✗'}")
    checks.append(ok)

    passed = sum(checks)
    total  = len(checks)
    print(f"  {passed}/{total} checks passed", "SIMULATION VALID" if passed == total else "REVIEW FAILURES")
    return checks


def plot_results(sig_m, sig_b, c_m, c_b, rms_m, rms_b):
    dp_nums  = np.arange(1, 10)
    dp_lbls  = [f"DP{i}" for i in dp_nums]
    norm     = max(rms_b.max(), rms_m.max())
    rms_m_n  = rms_m / norm
    rms_b_n  = rms_b / norm
    c_mu, c_bn = '#4fc3f7', '#ff7043'
    t_s      = np.arange(sig_m.shape[1]) / FS

    fig = plt.figure(figsize=(16, 13))
    fig.patch.set_facecolor('#0d1117')
    gs  = gridspec.GridSpec(3, 2, figure=fig,
                             height_ratios=[1.5, 1.2, 1.1],
                             hspace=0.55, wspace=0.38)

    for col, dp_i, dp_name, desc in [
        (0, 3, 'DP4', 'Away from bone — both models nearly identical'),
        (1, 5, 'DP6', 'Toward bone — bone/muscle is larger')
    ]:
        ax = fig.add_subplot(gs[0, col])
        ax.set_facecolor('#161b22')
        win   = slice(0, int(0.8 * FS))
        t_plt = t_s[win] * 1e3   # ms

        sm = sig_m[dp_i, win]
        sb = sig_b[dp_i, win]
        sc = max(np.abs(sb).max(), np.abs(sm).max(), 1e-30)

        ax.plot(t_plt, sm/sc, color=c_mu, lw=0.8, ls='--',
                alpha=0.9, label='Muscle-only')
        ax.plot(t_plt, sb/sc, color=c_bn, lw=0.8,
                alpha=0.9, label='Bone/muscle')

        r_m = np.sqrt(np.mean(sm**2))
        r_b = np.sqrt(np.mean(sb**2))
        ratio = r_b / (r_m + 1e-30)
        ax.text(0.98, 0.04, f'RMS ratio = {ratio:.2f}',
                transform=ax.transAxes, ha='right', color='#c9d1d9',
                fontsize=8, bbox=dict(fc='#21262d', ec='none', pad=2))

        ax.set_xlim(t_plt[0], t_plt[-1])
        ax.set_xlabel('Time (ms)', color='#c9d1d9', fontsize=9)
        ax.set_ylabel('Normalised amplitude', color='#c9d1d9', fontsize=9)
        ax.set_title(f'Fig 5(a) — {dp_name}\n{desc}',
                     color='white', fontsize=9.5, fontweight='bold')
        ax.tick_params(colors='#8b949e', labelsize=8)
        ax.spines[:].set_color('#30363d')
        leg = ax.legend(fontsize=8, facecolor='#161b22', edgecolor='#30363d',
                        labelcolor='#c9d1d9', loc='lower right')

    ax_r = fig.add_subplot(gs[1, :])
    ax_r.set_facecolor('#161b22')

    ax_r.plot(dp_nums, rms_m_n, 'o--', color=c_mu, lw=2, ms=7,
              label=f'Muscle-only  (centroid = {c_m:.3f})')
    ax_r.plot(dp_nums, rms_b_n, 's-',  color=c_bn, lw=2, ms=7,
              label=f'Bone/muscle  (centroid = {c_b:.3f})')

    ax_r.axvline(c_m, color=c_mu, ls=':', lw=1.5, alpha=0.8)
    ax_r.axvline(c_b, color=c_bn, ls=':', lw=1.5, alpha=0.8)
    ax_r.axvspan(5.5, 9.5, alpha=0.07, color=c_bn)
    ax_r.text(7.2, rms_b_n.max()*0.45, '← Bone side',
              color=c_bn, fontsize=9, alpha=0.8)

    for dp_i, name in enumerate(dp_lbls):
        ax_r.annotate('', xy=(dp_i+1, rms_b_n[dp_i]),
                      xytext=(dp_i+1, rms_m_n[dp_i]),
                      arrowprops=dict(arrowstyle='->', color='#81c995',
                                      lw=1.0, alpha=0.6))

    ax_r.set_xlabel('Detection Point', color='#c9d1d9', fontsize=10)
    ax_r.set_ylabel('Normalised RMS', color='#c9d1d9', fontsize=10)
    ax_r.set_title('Fig 5(b) — RMS Across 9-Channel Transversal Array\n'
                   'Arrows show bone enhancement; centroid shift = '
                   f'{c_b-c_m:+.3f} DP units',
                   color='white', fontsize=10, fontweight='bold')
    ax_r.set_xticks(dp_nums)
    ax_r.set_xticklabels(dp_lbls, fontsize=9)
    ax_r.tick_params(colors='#8b949e')
    ax_r.spines[:].set_color('#30363d')
    ax_r.legend(fontsize=9, facecolor='#161b22', edgecolor='#30363d',
                labelcolor='#c9d1d9', loc='upper left')

    ax_s = fig.add_subplot(gs[2, 0])
    ax_s.set_facecolor('#161b22')
    for t_ms, col, lbl in [(3,'#4fc3f7','t=3ms'),(8,'#81c995','t=8ms'),
                            (16,'#ff7043','t=16ms')]:
        i = transmembrane_current(Z_ARR, t_ms)
        mx = np.abs(i).max()
        ax_s.plot(Z_ARR, i/(mx+1e-30), color=col, lw=1.4, label=lbl)
    ax_s.axvline(0,     color='#8b949e', ls='--', lw=0.8, label='IZ')
    ax_s.axvline(62,    color='#58a6ff', ls=':',  lw=0.8, label='Tendon')
    ax_s.set_xlim(-80, 80)
    ax_s.set_xlabel('z (mm)', color='#c9d1d9', fontsize=9)
    ax_s.set_ylabel('Norm. i(z,t)', color='#c9d1d9', fontsize=9)
    ax_s.set_title('Eq. 16 — Transmembrane Current\n'
                   'Triphasic, propagates at CV=4 mm/ms ✓',
                   color='white', fontsize=9.5, fontweight='bold')
    ax_s.tick_params(colors='#8b949e', labelsize=8)
    ax_s.spines[:].set_color('#30363d')
    ax_s.legend(fontsize=7.5, facecolor='#161b22', edgecolor='#30363d',
                labelcolor='#c9d1d9', ncol=3)

    ax_b = fig.add_subplot(gs[2, 1])
    ax_b.set_facecolor('#161b22')
    bars = ax_b.bar(['Muscle-only\n(symmetric)', 'Bone/muscle\n(bone side)'],
                    [c_m, c_b], color=[c_mu, c_bn], width=0.55,
                    edgecolor='#30363d', linewidth=1.2, zorder=3)
    ax_b.axhline(5.0, color='#8b949e', ls='--', lw=1.2,
                 label='Symmetric centre = 5.0')
    ax_b.axhline(5.1, color='#81c995', ls=':', lw=1.0,
                 label='Paper minimum (>5.1)')
    for bar, val in zip(bars, [c_m, c_b]):
        ax_b.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.04,
                  f'{val:.3f}', ha='center', color='#c9d1d9',
                  fontsize=12, fontweight='bold', zorder=4)
    ax_b.set_ylim(min(c_m, 4.7)-0.1, max(c_b, 5.3)+0.4)
    ax_b.set_ylabel('Centroid (DP index 1–9)', color='#c9d1d9', fontsize=9)
    ax_b.set_title(f'RMS Centroid — Validation Metric\nShift = {c_b-c_m:+.3f} DP units',
                   color='white', fontsize=9.5, fontweight='bold')
    ax_b.tick_params(colors='#8b949e')
    ax_b.spines[:].set_color('#30363d')
    ax_b.legend(fontsize=7.5, facecolor='#161b22', edgecolor='#30363d',
                labelcolor='#c9d1d9')

    fig.suptitle(
        'Surface EMG Simulation',
        color='white', fontsize=12, fontweight='bold', y=1.01)
    return fig


def run():
    print(" Surface EMG Simulation ")
    N_MU_HALF = 20       
    DUR       = 2.0      
    N_MUAP    = 192      

    print(f"\nMU count : {N_MU_HALF*2}  ({N_MU_HALF} mirrored pairs)")
    print(f"Duration : {DUR} s  |  MUAP template: {N_MUAP} samples "
          f"({N_MUAP/FS*1e3:.0f} ms)\n")

    mus = symmetric_mu_positions(n_mu=N_MU_HALF * 2)

    print("[1/2] Muscle-only:")
    sig_m = simulate_emg(mus, dur=DUR, use_bone=False, n_time_muap=N_MUAP)

    print("\n[2/2] Bone/muscle:")
    sig_b = simulate_emg(mus, dur=DUR, use_bone=True,  n_time_muap=N_MUAP)

    
    print("\nApplying 10–400 Hz bandpass filter ")
    sig_m = bandpass_emg(sig_m)
    sig_b = bandpass_emg(sig_b)

    c_m, rms_m = rms_centroid(sig_m)
    c_b, rms_b = rms_centroid(sig_b)

    run_validation_checks(sig_m, sig_b, c_m, c_b)

    print("Generating figure")
    fig = plot_results(sig_m, sig_b, c_m, c_b, rms_m, rms_b)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'emg_bone_muscle_results.png')
    fig.savefig(out, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved → {out}")


if __name__ == "__main__":
    run()
