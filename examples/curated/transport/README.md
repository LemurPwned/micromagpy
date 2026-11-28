# Transport examples

Part of the [curated examples](../README.md). Every example has its own folder
with the script, its figures and a README that explains the physics; scripts
write their outputs next to themselves. Run e.g.
`python transport/magnetoresistance/magnetoresistance.py` from `examples/curated/`.

| example | cmtj counterpart | what it shows |
| --- | --- | --- |
| [`magnetoresistance`](magnetoresistance/README.md) ([script](magnetoresistance/magnetoresistance.py)) **JAX** | `harmonic-hall.py` | Rxx / Rxy field sweeps (AMR, SMR, AHE, planar Hall) of a PMA Hall bar |
| [`spin_diode`](spin_diode/README.md) ([script](spin_diode/spin_diode.py)) **JAX** | `vsd-basic-field-scan.py` | spin-diode mixing voltage vs field at several frequencies, resonance vs the Kittel law |

## Timings

| Example | Mesh | Work | Backend | Wall time |
|---|---|---|---|---|
| magnetoresistance | 32×32×1 | 400 relaxed points | JAX f64, Mac CPU / GB10 (numba 1 thread) | 71 / 42 s (89 s) |
| spin_diode | 32×32×1 | 600 runs × 200 000 RK4 steps | JAX f32, GB10 | 1409 s |
