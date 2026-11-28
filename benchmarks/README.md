# Benchmarks

All numbers come from the scripts in this folder; raw results are in
[`figures/`](figures). Machines: Apple M5 Pro (18 cores) and NVIDIA DGX Spark
(GB10 GPU, 20-core Grace CPU).

| script | what it measures |
| --- | --- |
| [`mumax_compare.py`](mumax_compare.py) | micromagpy vs mumax3 on standard problems and an RK4 step scan (GPU) |
| [`benchmark.py`](benchmark.py) | one `h_eff` + Euler step: original NumPy vs the current kernels vs JAX |
| [`benchmark_jax.py`](benchmark_jax.py) | JAX vs the former numba path: one Heun step and a batch of 64 thermal runs |

## vs mumax3

[`mumax_compare.py`](mumax_compare.py)
runs both codes on the same GB10; mumax3 3.12 runs from
[`mumax3/Dockerfile`](mumax3/Dockerfile)
(CUDA 13, amd64/arm64). Times are the simulation only: no demag tensor, no
compile (micromagpy) and no kernel setup (mumax3). Both use Dormand-Prince
with error 1e-5 per step on SP4 and FMR.

| problem | mumax3 (f32) | micromagpy f64 | micromagpy f32 |
| --- | --- | --- | --- |
| SP4, 128x32x1: relax | 1.42 s | 0.65 s | |
| SP4: 1 ns, field 1 | 0.98 s | 0.65 s | |
| FMR standard problem, 24x24x2: 20 ns | 19.0 s | 11.5 s | |
| RK4 step, 128x128x1 | 0.42 ms | 0.63 ms | 0.16 ms |
| RK4 step, 512x512x1 | 1.9 ms | 10.4 ms | 2.8 ms |
| RK4 step, 1024x1024x1 | 11.2 ms | 49 ms | 18 ms |
| RK4 step, 2048x2048x1 | 76 ms | 200 ms | 79 ms |

The SP4 traces agree to 0.006 in <m> and the FMR spectra peak in the same
0.05 GHz bins. Large meshes are bound by memory traffic of the FFT
convolution, where mumax3's in-place cuFFT and fused kernel multiply make
fewer passes than XLA's out-of-place FFTs and transposes.

![mumax3 comparison](figures/mumax_NVIDIA_GB10.png)

Run it with `python benchmarks/mumax_compare.py` on a machine with Docker and
an NVIDIA GPU; it uses the image `lemurpwned/mumax3:3.12-cuda13` (built from
[`mumax3/Dockerfile`](mumax3/Dockerfile)).

### Setup cost

Not in the times above. On the GB10, 2048x2048x1: the Newell tensor takes
12.3 s and XLA compiles in about 0.8 s. The tensor is cached on disk
(`MICROMAGPY_CACHE`, default `<tmp>/micromagpy-demag`, meshes with at least
2**18 padded cells), so a second `make_field` on the same mesh takes 1.2 s
instead of 13.8 s (1024x1024x1: 0.7 s instead of 4.1 s).

## Step kernels

From [`benchmark.py`](benchmark.py):
one step is `h_eff` (demag, exchange) plus one Euler LLG update. JAX steps are
timed inside a `lax.scan`, as `jax_backend.run` integrates. Results are in
`benchmarks/figures/benchmark_mac.json` (Apple M5 Pro, 18 cores) and
`benchmark_dgx.json` (NVIDIA DGX Spark, GB10 GPU):

| mesh | original NumPy | numba (removed) | JAX f64, M5 Pro CPU | JAX f64, GB10 | JAX f32, GB10 | demag tensor, original | demag tensor, numba |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100x25x1 | 1.14 ms | 0.48 ms (2x) | 0.166 ms (7x) | 0.092 ms (12x) | 0.039 ms (29x) | 11.5 s | 2 ms |
| 256x256x1 | 37.21 ms | 1.33 ms (28x) | 1.525 ms (24x) | 0.732 ms (51x) | 0.123 ms (303x) | not run | 24 ms |
| 64x64x16 | 87.48 ms | 2.33 ms (38x) | 2.774 ms (32x) | 1.511 ms (58x) | 0.35 ms (250x) | not run | 25 ms |

Times per step on the M5 Pro unless marked GB10; speed-ups are relative to the original NumPy on the M5 Pro. Demag tensor times on the M5 Pro; the vectorised NumPy version that replaced numba takes 6 ms for 100x25x1 and 0.1 s for 64x64x16.

![benchmark](figures/benchmark.png)

## JAX vs numba

From [`benchmark_jax.py`](benchmark_jax.py)
(time per Heun step of one simulation, and 64 thermal runs of a 16x16x1 mesh,
2000 steps each, e.g. a field sweep; measured against the former numba path).
Machines: Apple M5 Pro (18 cores), NVIDIA DGX Spark (GB10 GPU, 20-core Grace CPU):

| mesh | numba, M5 Pro | numba, Grace | JAX f64, GB10 | JAX f32, GB10 |
| --- | --- | --- | --- | --- |
| 100x25x1 | 2.25 ms | 1.24 ms | 0.18 ms | 0.069 ms |
| 256x256x1 | 7.9 ms | 18.4 ms | 1.41 ms | 0.24 ms |
| 64x64x16 | 16.3 ms | 24.3 ms | 3.06 ms | 0.73 ms |
| 512x512x1 | 27.9 ms | 30.9 ms | 7.6 ms | 1.97 ms |
| 1024x1024x1 | 95.6 ms | 96.3 ms | 35.6 ms | 12.2 ms |
| 64 x 16x16x1 thermal runs | 221 s (11.5 s in a 1-thread process pool) | 35.5 s | 0.69 s | 0.20 s |

On a CPU the JAX backend ranged from 1.3x slower (1024x1024, float64) to 3x
faster (small meshes, no per-step Python overhead) than numba for one
simulation, and 6-40x faster for batches of small meshes.
On the GPU, float32 is 3-6x faster than float64 (the GB10 has little FP64
throughput).

![benchmark_jax](figures/benchmark_jax.png)
