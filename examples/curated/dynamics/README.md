# Dynamics examples

Part of the [curated examples](../README.md). Every example has its own folder
with the script, its figures and a README that explains the physics; scripts
write their outputs next to themselves. Run e.g.
`python dynamics/fmr_basic/fmr_basic.py` from `examples/curated/`.

| example | cmtj counterpart | what it shows |
| --- | --- | --- |
| [`fmr_basic`](fmr_basic/README.md) ([script](fmr_basic/fmr_basic.py)) **JAX** | `fmr-basic.py` | pulse-excited FMR field scan of a PMA element with hysteresis (relax + RK45) |
| [`sto`](sto/README.md) ([script](sto/sto.py)) **JAX** | `sto.py` | STT oscillator: trajectory and f(j) vs the macrospin law f = gamma0 aJ P / (4 pi alpha) |
| [`iec_coupling`](iec_coupling/README.md) ([script](iec_coupling/iec_coupling.py)) **JAX** | `iec-coupling.py` | two antiferromagnetically coupled PMA layers (`Stack` with IEC) driven by an oscillating field |
| [`iec_sync`](iec_sync/README.md) ([script](iec_sync/iec_sync.py)) **JAX** | (new) | ferromagnetic IEC locks the precession of two PMA layers with different Ku |

## Timings

| Example | Mesh | Work | Backend | Wall time |
|---|---|---|---|---|
| fmr_basic | 16×16×1 | 100 fields, 800k RK45 steps | JAX f64, Mac CPU / GB10 (numba 1 thread) | 156 / 286 s (803 s) |
| sto | 16×16×1 | 25 currents × 6 ns (vmap) | JAX f64, GB10 (8 currents: Mac CPU 17 s, numba 90 s) | 8.7 s |
| iec_coupling | 2 layers × 16×16 | 30 ns, 119k RK45 steps | JAX f64, Mac CPU | 112 s |
| iec_sync | 2 layers × 8×8 | 27 runs × 5 ns (vmap) | JAX f64, Mac CPU | 39 s |
