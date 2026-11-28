# Noise examples

Part of the [curated examples](../README.md). Every example has its own folder
with the script, its figures and a README that explains the physics; scripts
write their outputs next to themselves. Run e.g.
`python noise/noise_spectra/noise_spectra.py` from `examples/curated/`.

| example | cmtj counterpart | what it shows |
| --- | --- | --- |
| [`noise_spectra`](noise_spectra/README.md) ([script](noise_spectra/noise_spectra.py)) | `cmtj.models.noise` plots | PSD (with fitted exponent), autocorrelation and traces of every 1/f generator |
| [`seeded_noise_demo`](seeded_noise_demo/README.md) ([script](seeded_noise_demo/seeded_noise_demo.py)) **JAX** | `seeded-noise-demo.py` | same seed gives a bit-identical thermal + 1/f trajectory |
| [`domain_noise`](domain_noise/README.md) ([script](domain_noise/domain_noise.py)) **JAX** | (new) | thermal <m> noise of an element made of N bars with dispersed PMA / IMA anisotropy; spectra vs N and sigma, GIFs of m_x, m_y, m_z |
| [`noise_spectrogram`](noise_spectrogram/README.md) ([script](noise_spectrogram/noise_spectrogram.py)) **JAX** | (new) | spectra driven only by thermal + 1/f grain noise vs field; the thermal FMR line follows Kittel, the 1/f band sinks under the thermal floor as the field stiffens m |

## Timings

| Example | Mesh | Work | Backend | Wall time |
|---|---|---|---|---|
| noise_spectra | – | 2²⁰ samples × 6 generators | numpy | 2.5 s |
| seeded_noise_demo | 16×16×1 | 15 000 Heun steps | JAX f64, Mac CPU (numba) | 2.0 s (3.4 s) |
| noise_spectrogram | 16×16×1 | 11 fields × 320 000 Heun steps (vmap) | JAX f64, Mac CPU (numba) | 259 s (857 s) |
| domain_noise (GIFs) | 32×8×1 | 100 frames, per case | JAX f64, Mac CPU (numba) | 2.6–3.4 s (12–16 s) |
| domain_noise (sweeps) | 32×8×1 | 36 runs × 6 ns, per case | JAX f64, Mac CPU (numba) | 134–182 s (583–609 s) |
