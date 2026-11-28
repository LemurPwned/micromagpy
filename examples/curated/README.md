# Curated examples

Micromagnetic counterparts of the [cmtj curated examples](https://github.com/LemurPwned/cmtj/tree/master/curated-examples),
grouped by topic. Every example has its own folder (e.g.
[`dynamics/fmr_basic/`](dynamics/fmr_basic)) with the script, its figures, a
README that explains the physics and `timings.json` (wall times). Run a script
from anywhere, e.g. `python dynamics/fmr_basic/fmr_basic.py`; outputs land next
to it.

Scripts marked **JAX** use the optional JAX backend
([`micromagpy/jax_backend.py`](../../micromagpy/jax_backend.py)) to integrate
hundreds of independent simulations in one batch, which is fast on a GPU
(`pip install "micromagpy[cuda]"` for NVIDIA). All examples now use JAX; the
hysteresis, magnetoresistance, FMR, STO, SOT-loop and noise examples were
ported from the former numba path, whose wall times are kept in brackets.

## [`noise/`](noise/README.md)

| example | cmtj counterpart | what it shows |
| --- | --- | --- |
| [`noise_spectra.py`](noise/noise_spectra/README.md) | `cmtj.models.noise` plots | PSD (with fitted exponent), autocorrelation and traces of every 1/f generator |
| [`seeded_noise_demo.py`](noise/seeded_noise_demo/README.md) **JAX** | `seeded-noise-demo.py` | same seed gives a bit-identical thermal + 1/f trajectory |
| [`domain_noise.py`](noise/domain_noise/README.md) **JAX** | (new) | thermal <m> noise of an element made of N bars with dispersed PMA / IMA anisotropy; spectra vs N and sigma, GIFs of m_x, m_y, m_z |
| [`noise_spectrogram.py`](noise/noise_spectrogram/README.md) **JAX** | (new) | spectra driven only by thermal + 1/f grain noise vs field; the thermal FMR line follows Kittel, the 1/f band sinks under the thermal floor as the field stiffens m |

## [`dynamics/`](dynamics/README.md)

| example | cmtj counterpart | what it shows |
| --- | --- | --- |
| [`fmr_basic.py`](dynamics/fmr_basic/README.md) **JAX** | `fmr-basic.py` | pulse-excited FMR field scan of a PMA element with hysteresis (relax + RK45) |
| [`sto.py`](dynamics/sto/README.md) **JAX** | `sto.py` | STT oscillator: trajectory and f(j) vs the macrospin law f = gamma0 aJ P / (4 pi alpha) |
| [`iec_coupling.py`](dynamics/iec_coupling/README.md) **JAX** | `iec-coupling.py` | two antiferromagnetically coupled PMA layers (`Stack` with IEC) driven by an oscillating field |
| [`iec_sync.py`](dynamics/iec_sync/README.md) **JAX** | (new) | ferromagnetic IEC locks the precession of two PMA layers with different Ku |

## [`switching/`](switching/README.md)

| example | cmtj counterpart | what it shows |
| --- | --- | --- |
| [`switching_hysteresis.py`](switching/switching_hysteresis/README.md) **JAX** | `switching-hysteresis.py` | field-driven M(H) loop of an in-plane disk, coercive field vs Stoner-Wohlfarth |
| [`sot_switching.py`](switching/sot_switching/README.md) **JAX** | `cims-hysteresis.py` | SOT switching loops of a PMA element; polarity reverses with H_x, field-like torque lowers the switching current |
| [`sot_phase_diagram.py`](switching/sot_phase_diagram/README.md) **JAX** | `cims-stability-stability-diagram.py` | switching probability over (H_x, j) at 300 K from thermal replicas |
| [`p_bit.py`](switching/p_bit/README.md) **JAX** | `p-bit.py` | telegraph noise of a low-barrier PMA disk and the p-bit sigmoid <m_z>(H) = tanh(mu0 Ms V H / kT) |
| [`saf_hysteresis.py`](switching/saf_hysteresis/README.md) **JAX** | `sb-hysteresis-fast.py` | in-plane loops of a Co/Ru/Co SAF disk (bilinear + biquadratic IEC) at three field angles |
| [`ahe_loops.py`](switching/ahe_loops/README.md) **JAX** | `ahe_loops.py` | out-of-plane AHE loops of Co/Pt/Co for four Pt thicknesses |

## [`transport/`](transport/README.md)

| example | cmtj counterpart | what it shows |
| --- | --- | --- |
| [`magnetoresistance.py`](transport/magnetoresistance/README.md) **JAX** | `harmonic-hall.py` | Rxx / Rxy field sweeps (AMR, SMR, AHE, planar Hall) of a PMA Hall bar |
| [`spin_diode.py`](transport/spin_diode/README.md) **JAX** | `vsd-basic-field-scan.py` | spin-diode mixing voltage vs field at several frequencies, resonance vs the Kittel law |

Not ported: `afm-resonance.py` needs two-sublattice coupling, which
micromagpy does not model yet; `vsd-basic-freq-scan.py` is covered by
`spin_diode.py`.

## Macrospin comparison

[`compare/`](compare/README.md) runs cmtj on the device of each ported example and puts the macrospin next to the micromagnetic result: hysteresis, magnetoresistance, FMR, STO, SOT switching, the SOT phase diagram, the p-bit and the spin diode. It shows where a macrospin is enough and where the mesh matters.

## Timings

Wall times from each example's `timings.json`. JAX runs on the Mac M5 Pro CPU or the NVIDIA GB10 (DGX Spark). The former numba times are kept in brackets (noise examples on a 4-core container, the others on the M5 Pro with one thread).

| Example | Mesh | Work | Backend | Wall time |
|---|---|---|---|---|
| noise/noise_spectra | – | 2²⁰ samples × 6 generators | numpy | 2.5 s |
| noise/seeded_noise_demo | 16×16×1 | 15 000 Heun steps | JAX f64, Mac CPU (numba) | 2.0 s (3.4 s) |
| noise/noise_spectrogram | 16×16×1 | 11 fields × 320 000 Heun steps (vmap) | JAX f64, Mac CPU (numba) | 259 s (857 s) |
| noise/domain_noise (GIFs) | 32×8×1 | 100 frames, per case | JAX f64, Mac CPU (numba) | 2.6–3.4 s (12–16 s) |
| noise/domain_noise (sweeps) | 32×8×1 | 36 runs × 6 ns, per case | JAX f64, Mac CPU (numba) | 134–182 s (583–609 s) |
| dynamics/fmr_basic | 16×16×1 | 100 fields, 800k RK45 steps | JAX f64, Mac CPU / GB10 (numba 1 thread) | 156 / 286 s (803 s) |
| dynamics/sto | 16×16×1 | 25 currents × 6 ns (vmap) | JAX f64, GB10 (8 currents: Mac CPU 17 s, numba 90 s) | 8.7 s |
| dynamics/iec_coupling | 2 layers × 16×16 | 30 ns, 119k RK45 steps | JAX f64, Mac CPU | 112 s |
| dynamics/iec_sync | 2 layers × 8×8 | 27 runs × 5 ns (vmap) | JAX f64, Mac CPU | 39 s |
| switching/sot_switching | 16×16×1 | 3 loops × 261 pulses (vmap) | JAX f64, Mac CPU / GB10 (numba 1 thread) | 548 / 251 s (3093 s) |
| switching/switching_hysteresis | 10×10×1 | 480 relaxed points | JAX f64, Mac CPU / GB10 (numba 1 thread) | 4.0 / 14.5 s (22 s) |
| switching/p_bit | 4×4×1 | 168 trajectories × 10⁶ steps | JAX f64, GB10 | 107 s (numba est. 7.4×10⁴ s) |
| switching/sot_phase_diagram | 16×16×1 | 20 000 runs × 20 000 steps | JAX f32, GB10 | 1049 s |
| switching/saf_hysteresis | 2 layers × 40×40 | 240 relaxed points (vmap) | JAX f64, Mac CPU | 1046 s |
| switching/ahe_loops | 2 layers × 16×16 | 4 samples × 60 relaxed points | JAX f64, Mac CPU | 39 s |
| transport/magnetoresistance | 32×32×1 | 400 relaxed points | JAX f64, Mac CPU / GB10 (numba 1 thread) | 71 / 42 s (89 s) |
| transport/spin_diode | 32×32×1 | 600 runs × 200 000 RK4 steps | JAX f32, GB10 | 1409 s |
