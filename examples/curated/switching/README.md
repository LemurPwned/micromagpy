# Switching examples

Part of the [curated examples](../README.md). Every example has its own folder
with the script, its figures and a README that explains the physics; scripts
write their outputs next to themselves. Run e.g.
`python switching/switching_hysteresis/switching_hysteresis.py` from `examples/curated/`.

| example | cmtj counterpart | what it shows |
| --- | --- | --- |
| [`switching_hysteresis`](switching_hysteresis/README.md) ([script](switching_hysteresis/switching_hysteresis.py)) **JAX** | `switching-hysteresis.py` | field-driven M(H) loop of an in-plane disk, coercive field vs Stoner-Wohlfarth |
| [`sot_switching`](sot_switching/README.md) ([script](sot_switching/sot_switching.py)) **JAX** | `cims-hysteresis.py` | SOT switching loops of a PMA element; polarity reverses with H_x, field-like torque lowers the switching current |
| [`sot_phase_diagram`](sot_phase_diagram/README.md) ([script](sot_phase_diagram/sot_phase_diagram.py)) **JAX** | `cims-stability-stability-diagram.py` | switching probability over (H_x, j) at 300 K from thermal replicas |
| [`p_bit`](p_bit/README.md) ([script](p_bit/p_bit.py)) **JAX** | `p-bit.py` | telegraph noise of a low-barrier PMA disk and the p-bit sigmoid <m_z>(H) = tanh(mu0 Ms V H / kT) |
| [`saf_hysteresis`](saf_hysteresis/README.md) ([script](saf_hysteresis/saf_hysteresis.py)) **JAX** | `sb-hysteresis-fast.py` | in-plane loops of a Co/Ru/Co SAF disk (bilinear + biquadratic IEC) at three field angles |
| [`ahe_loops`](ahe_loops/README.md) ([script](ahe_loops/ahe_loops.py)) **JAX** | `ahe_loops.py` | out-of-plane AHE loops of Co/Pt/Co for four Pt thicknesses |

## Timings

| Example | Mesh | Work | Backend | Wall time |
|---|---|---|---|---|
| sot_switching | 16×16×1 | 3 loops × 261 pulses (vmap) | JAX f64, Mac CPU / GB10 (numba 1 thread) | 548 / 251 s (3093 s) |
| switching_hysteresis | 10×10×1 | 480 relaxed points | JAX f64, Mac CPU / GB10 (numba 1 thread) | 4.0 / 14.5 s (22 s) |
| p_bit | 4×4×1 | 168 trajectories × 10⁶ steps | JAX f64, GB10 | 107 s (numba est. 7.4×10⁴ s) |
| sot_phase_diagram | 16×16×1 | 20 000 runs × 20 000 steps | JAX f32, GB10 | 1049 s |
| saf_hysteresis | 2 layers × 40×40 | 240 relaxed points (vmap) | JAX f64, Mac CPU | 1046 s |
| ahe_loops | 2 layers × 16×16 | 4 samples × 60 relaxed points | JAX f64, Mac CPU | 39 s |
