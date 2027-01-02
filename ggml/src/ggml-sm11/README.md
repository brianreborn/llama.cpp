# ggml-sm11 (G84 / CUDA 6.5 PTX)

Driver-API backend for GeForce 8/9 (`sm_11`): loads `kernels_sm11.ptx` (+ `kernels_sm11_quant.ptx` when installed) via `cuModuleLoadDataEx`, no `nvcc` at link time.

## Build

CMake: `-DGGML_SM11=ON`. The backend links only `${CMAKE_DL_LIBS}` — **not** `-lcuda` / `-lcudart`. That is intentional for the familia bootstrap (`GPU=sm11`, `FAMILIA_BACKEND=sm11`).

## Runtime: `libcuda` and **nv-sglrun** (FreeBSD)

On **FreeBSD** with the native NVIDIA 340.x stack, `libcuda.so.1` is typically a **Linux compat** driver consumer. Whether you **link** CUDA at build time (full `GGML_CUDA`) or **dlopen** it at runtime (ggml-sm11), the **process usually must run under the Linuxulator shim**:

```sh
# Explicit (recommended in production / graph serve)
export SM11_LIBCUDA=/usr/local/lib/libcuda.so.1   # or path from backend.sh
export SM11_PTX=/path/to/kernels_sm11.ptx
nv-sglrun ./llama-server ... -ngl <n> ...
```

Or set `NV_SGLRUN` / rely on auto-wrap (see below):

```sh
export NV_SGLRUN=/usr/local/bin/nv-sglrun
sh scripts/serve.sh <node>
```

`scripts/lib/backend.sh` sets `SM11_LIBCUDA` when `FAMILIA_BACKEND=auto|sm11` on legacy NVIDIA hardware. **It does not replace nv-sglrun** — that is a **launcher** requirement on FreeBSD, not a link flag.

### Why linking `-lcuda` does not remove nv-sglrun

| Build | Link time | FreeBSD typical launch |
|-------|-----------|-------------------------|
| `GGML_SM11` | dlopen `libcuda.so.1` | `nv-sglrun llama-server …` |
| `GGML_CUDA` | `-lcudart` / `-lcuda` | Same: ELF still native FreeBSD or hybrid; driver entry is compat |

Without nv-sglrun, common failures: `cuInit` / `cuModuleLoadDataEx` errors, missing symbols, or silent fallback to CPU-only graphs.

### Linux / CentOS big-RAM lab

Native `libcuda.so.1` from the 340.x driver: **no** nv-sglrun; set `SM11_LIBCUDA` if needed.

## Tests

`test_sm11_live.cpp` is intended to run on angel as:

```sh
nv-sglrun ./test_sm11_live /path/to/kernels_sm11.ptx
```

## HVVRAM stream-ahead

Host-backed MUL_MAT weights do not fit in G84 VRAM. The resident cache reuses spans that fit. Stream-ahead stages the next whole weight into a 16 MiB ahead slot before that MUL_MAT runs.

| Env | Default | Role |
|-----|---------|------|
| `SM11_STREAM_AHEAD` | on | Set `0` to disable prediction |
| `SM11_STREAM_AHEAD_MIB` | `16` | Ahead slot size. `0` keeps host `WILLNEED` only |
| `SM11_ARENA_FROM_FREE` | off | Set `1` with `SM11_ARENA_MIB` unset to size the arena from free VRAM |
| `SM11_PREDICT_PIN` | off | Set `1` to pin upcoming host weights through nvso |
| `SM11_PREDICT_SPANS` | `4` | Predict-pin window size |
| `SM11_GPU_MULMAT` | off | SM11 MUL_MAT stays off until this is `1` |
| `SM11_REORDER` | off | Set `1` only after the SM11-R086 gate. Compile-out is `GGML_SM11_RISKY_REORDER`. Compute restores the caller node order afterward, and only for the saved node count. |
| `SM11_SSM_CONV_HOST` | on in the fleet launcher | Set `0` to run the shortconv kernel on the GPU |
| `SM11_ROPE_HOST` | off | Set `1` to skip the RoPE PTX kernel and use the host fallback |
| `SM11_RMS_HOST` | off | Set `1` to skip the RMS_NORM PTX kernel and use the host fallback |
| `SM11_NORM_HOST` | off | Set `1` to skip the NORM PTX kernel and use the host fallback |
| `SM11_SOFTMAX_HOST` | off | Set `1` to skip the SOFT_MAX PTX kernels and use the host fallback |

Pager stats (`SM11_PAGER_STATS=1`) print `ahead_ops` and `ahead_hits`.

## Related

- familia `docs/perf/GGML_SM11_REQUIREMENTS.md` — official SM11/HVVRAM contract
- familia `docs/perf/SM11-TUNING.md` — measurements and repair order
- familia `docs/vvram-ssd/PAGER.md` — mmap weights + device pager (often paired with SM11 on angel)
- `code-bootstraps-llama.cpp` README — GeForce 8600 GT / FreeBSD kmod pin

## Staging pool and fence batching

Temporary GPU staging allocations share a lazily allocated, reusable VRAM pool (default 16 MiB; smaller if memory is limited). Set `SM11_STAGING_POOL_MIB=0` to disable pooling, or to an integer from 1 to 64. Set `SM11_FENCE_BATCH=0` to restore polling fences on every call.
