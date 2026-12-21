# OpenCL Backend (GPUs without CUDA or HIP)

## 1. Purpose and scope

The OpenCL backend (`-DOpenMVS_USE_OPENCL=ON`) runs the GPU stages of the dense reconstruction on any
OpenCL 1.2 GPU: the PatchMatch depth estimation (`libs/MVS/PatchMatchCL.cpp/.cl`), the depth-map confidence
recalibration (`ConfidenceCL.cl`, driven from `PatchMatchCL.cpp`) and the mesh refinement
(`SceneRefineCL.cpp/.cl`); `CLDevice.cpp/.h` holds the device, the memory budget and the program builds. It
is a port of the CUDA kernels, not a second algorithm: every kernel keeps the CUDA orders, thresholds and
accumulation structure (see `DepthMapConfidence.md`, `MeshRefinement.md`, `PatchMatchSmoothness.md`), and the
deviations forced by the platform are listed in section 2. Where HIP (`HIPBackend.md`) or CUDA is enabled,
they are used and the OpenCL backend is not built; Metal keeps macOS.

Why OpenCL next to HIP: the HIP build compiles the CUDA sources themselves through ROCm, so every CUDA change
reaches it without a second copy. It assumes 32-lane wavefronts where the mesh refinement packs a warp into
one ballot word, so on a wave64 device, which every GCN card (Polaris, Vega) is, the refinement falls back to
the CPU, and the HIP densify path has not been run on a wave64 GPU (`HIPBackend.md`, sections 2 and 5). OpenCL
C 1.2 has no sub-groups, so the OpenCL kernels use no wavefront-level operation and do not depend on its
width: where CUDA uses warp shuffles and ballots, they use local memory and 32-bit atomics. It needs no ROCm
either: on Linux it runs on Mesa's rusticl driver over radeonsi. The cost is a second copy of the kernels, not
a second family of algorithms (see above), with the camera math in one block mirroring the host
(`CameraModelsCL.cl`).

Pinhole cameras only. A depth map with a spherical view (as reference or neighbor) is estimated on the CPU,
and so are its confidence and the mesh refinement of a scene that has one; the log says so.

## 2. Design as implemented

### Device and fallback

`CL::SelectDevice` (`CLDevice.cpp`) takes the GPU named by `--gpu-device` (`cpu` forces the CPU), else the one
with the most compute units times clock. Mesa rusticl lists no device unless enabled: `RUSTICL_ENABLE=radeonsi` (the backend does not set it). Without a device, a build
failure of the smallest real program (`IsValid()`) or an estimate that does not fit the memory budget, the
CPU code runs and the log says why. After a started GPU job an OpenCL error ends the process (`CL_CHECK`): the
GPU has no per-stage fallback.

### Limits of the target and what the code does about them

| Limit (Mesa 26.2 rusticl/radeonsi on Polaris) | Consequence |
|---|---|
| OpenCL C 1.2 | no generic address space, no sub-groups; the kernels use `image2d_array_t`/`image2d_t` reads and `__local` memory only |
| at most 1 GiB per allocation | per-view buffers and pools are split or sized to stay below it; large faces and long lists are processed in several jobs |
| no 64-bit atomics | the mesh rasterizer (CUDA: one 64-bit `atomicMin` key) runs in three passes: 32-bit `atomic_min` on the depth, then the face id, then the owner bits with `atomic_or`; the per-vertex direction count is a 32-bit word cleared per group |
| no correctly rounded division/square root | `div_cr`/`sqrt_cr` (`CameraModelsCL.cl`), and `#pragma OPENCL FP_CONTRACT OFF` where the CPU reference must see the same numbers |
| `sin`/`cos` do not link in this Mesa | `PerturbedNormal` evaluates a Taylor polynomial (angle at most 0.005π, error below 1e-16) |
| 2 s GPU job timeout (amdgpu `lockup_timeout`) | no job may run near 2 s, see below |
| no query of free device memory | taken from sysfs (`mem_info_vram_*` of the PCI device named by `cl_khr_pci_bus_info`) |

The 2 s timeout is the central constraint. rusticl submits everything up to the next blocking call or
`clFlush` as one GPU job, and a job past the timeout is killed by the kernel driver without rusticl reporting
it (`clFinish` returns success; the next blocking read may fail), so there is no fallback point as with
`cuCtxSynchronize`. The code therefore prevents it: PatchMatch works in bands of checkerboard rows sized from
the measured row cost (target 200 ms, the first bands of a stage from the init time), the refinement enqueues
a `clFlush` after every rasterized view, pair direction and accumulation, and faces covering many pixels are
spread over work-groups (`BIG_FACE_AREA`). After a run, `dmesg` shows a hit as `ring comp_1.x.y timeout`.

### PatchMatch (`PatchMatchCL.cpp/.cl`)

The kernels are the CUDA ones (initialize, checkerboard half iterations with the ACMH view selection,
smoothing, refinement, filter) with these deviations: the score is computed with centered sums (so that CPU
and GPU agree to the last bits where the reference demands it), the geometric weight is reshaped to avoid a
fused multiply-add (`GeoUmform`), images are `image2d_array_t` sampled by the hardware bilinear sampler with
coordinates clamped to the view, the random numbers are a 32-bit PCG per pixel (as the Metal port), and the
number of views and the geometric mode are compile-time constants of the program (`NUM_VIEWS`, `GEOM`,
`MODEL`). The kernels run in 8x8 work-groups. Every worker (`--patch-match-cuda-instances`, default 4) builds
its own program: a kernel object shared between queues crashes radeonsi (`si_launch_grid`), because each queue
patches its own scratch address into the shared binary. The workers share the device budget (free memory
less 1/20 of the device and 64 MiB); buffers are reserved once for the largest depth map and reused, since
rusticl returns freed memory late.

### Confidence and mesh refinement

The confidence kernel handles the neighbors one at a time (one slot instead of N, about 36 bytes per pixel)
and falls back to the CPU sweep for a spherical neighbor. The mesh refinement ports every CUDA kernel with
the CUDA accumulation orders (the order of the sums is part of the result); the table of deviations,
the slot pools and the device-memory estimate are in `MeshRefinement.md`.

### Camera models

The pinhole math of all three programs comes from one block, `CameraModelsCL.cl`, that mirrors
`CameraModels.h`/`DepthGeometry.h` (ray, projection, plane homography, normal from a depth gradient, plane
depth) and is prepended to every program by `CL::Device::BuildProgram`; `OpenCLModelMathTest` compares it with
the host on the device. Kernels address a depth only through its operations. `MODEL` selects the model
(`MODEL_PINHOLE`, the only one).

## 3. Validation

| Check | Result |
|---|---|
| Depth maps, ETH3D pipes/courtyard/facade, Radeon 550X (Polaris, 25 W cap), Mesa 26.2.8, Linux 7.3.8 | F-score at 2 cm / 5 cm 0.744 / 0.838 (pipes), 0.877 / 0.953 (courtyard), 0.654 / 0.841 (facade) |
| Depth-map stage (photometric + 2 geometric iterations) vs. the CPU, Ryzen 7 2700 | 5.5x pipes, 8.2x courtyard, 8.9x facade |
| Mesh refinement vs. the CPU, wall clock including the CPU mesh cleaning | 1.5x pipes (the CPU mesh cleaning is the limit), 2.4x courtyard, 3.3x facade on the 550X; 1.60x / 3.49x / 6.64x on a Radeon RX Vega (8 GB, default power limit) |
| Radeon RX Vega, 8 GB, Mesa 26.3.2: depth maps and F-scores | 15.4x / 20.5x / 25.1x the CPU; F-scores equal to the 550X within 0.0004; 20 of 20 runs without a GPU error |
| Workers 1, 2, 4 | all 14 pipes depth maps byte-identical |
| Unit tests | `Tests 0 1` and `Tests 2 1` exit 0 with and without the OpenCL build; Debug build with `_HEADLESS_DEBUG`: no `[ASSERT]` |
| Spherical scenes under an OpenCL build | `SyntheticSphericalCLFallbackTest`: accuracy equal to the CPU run, no depth map counted on the device |

Run the OpenCL tests as `RUSTICL_ENABLE=radeonsi build/bin/Tests 0 1` (and `2 1`).

## 4. Rejected alternatives

- Vulkan compute (SPIR-V): measured on the same kernels only 4.8% (geometric) and 7.2% (photometric) faster than OpenCL on Polaris, with a
  second host stack to maintain.
- Software bilinear sampling: bit-identical to the CPU but 44% slower (ETH3D pipes depth stage 90.7 s vs.
  50.9 s); the hardware sampler keeps the F-score.
- Packing the views into one image atlas: not bit-identical with the hardware sampler (the float coordinate
  rounds above 8192 before the 1/256 weight rounding).
- Moving the private per-pixel arrays or the cost array to `__local` or enlarging the register budget: no
  gain or slower on Polaris.
- A shared program for all workers: crashes radeonsi (above).

## 5. Open items

- Spherical (panorama) views run on the CPU; the camera-model block is laid out so that a `Spherical` model
  can be added without changing the callers.
- Only Mesa rusticl/radeonsi on GCN (Polaris, Vega) was run; other OpenCL drivers and GPUs are untested.
- A job past the 2 s timeout is not reported by rusticl; whether the results after such a hit are wrong is not
  examined.
