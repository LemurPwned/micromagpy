# Noise-driven spectra vs field (thermal + 1/f grains)

Script: [`noise_spectrogram.py`](noise_spectrogram.py) · new example · wall time 259 s (JAX float64, Mac M5 Pro CPU, all fields in one vmap; numba 857 s)

The same PMA element as in [`fmr_basic`](../../dynamics/fmr_basic/README.md) is driven only by noise, with no pulse:
- a 300 K white thermal field;
- an independent 1/f field per grain, with 10 Voronoi grains at 20 kA/m rms each.

At each field (0–500 kA/m) the state is relaxed, then integrated with stochastic Heun for 16 ns at dt = 50 fs. The figure shows the Welch PSD of ⟨m_x⟩.

![noise spectrogram](noise-spectrogram.png)

What the spectra show:
- **Thermal FMR:** the thermally excited FMR line follows the Kittel relation.
- **1/f band at zero field:** below FMR the spectrum follows roughly 1/f, but the fitted exponent at H = 0 depends strongly on the noise realisation. The band reaches down to 10 MHz, so its slowest components are as long as the 16 ns run, and they can tilt the soft zero-field state. Five realisations at H = 0 gave α = 0.82, 0.74, 1.23, 0.03 and 0.53. In the 0.03 one, ⟨m_z⟩ fell to 0.44 and the FMR line dropped to 1.1 GHz, inside the fit band. The run in the figure is of that kind (α = −0.84, FMR at 2–3 GHz).
- **1/f band at higher field:** as the field stiffens m, the response to the 1/f fields falls (susceptibility ~ 1/(H + H_k,eff)²) and the 1/f band sinks under the thermal floor. Above ~50 kA/m the fitted low-frequency exponents are therefore noise.
