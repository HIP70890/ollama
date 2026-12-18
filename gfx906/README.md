# Ollama with ROCm for gfx906

This fork builds the official Ollama image with a ROCm runner for gfx906
GPUs (Radeon VII, Instinct MI50/MI60). Current ROCm releases and the official
Ollama image no longer support gfx906. The runner here is built against the
gfx906 ROCm of [mixa3607/ML-gfx906](https://github.com/mixa3607/ML-gfx906).

## Branches

| Branch | Content |
|---|---|
| `main` | Upstream Ollama, unchanged |
| `feat/rocm-build-options` | `ROCM_AMDGPU_TARGETS` build argument for the ROCm runner in the upstream `Dockerfile`; meant as a pull request to Ollama |
| `gfx906/build` | This directory and `.github/workflows/gfx906-image.yml`, on top of `feat/rocm-build-options` |

Both feature branches are based on an Ollama release tag, not on `main`: the
runner replaces the one in `ollama/ollama:<version>` and must come from the
same sources.

## Images

`ghcr.io/hip70890/ollama-gfx906:<ollama-version>-<variant>-<commit>`

| Variant | ROCm |
|---|---|
| `rocm7.14` | ML-gfx906, `ROCM_IMAGE` in `versions.env` (pinned by digest) |
| `rocm7.2.1-upstream` | Official ROCm of the Ollama `Dockerfile`, built with `ROCM_AMDGPU_TARGETS=gfx906` (diagnostic only, see below) |

`rocm7.2.1-upstream` builds a runner with gfx906 code objects and all shared
libraries resolve. Its official rocBLAS 7.2.1 ships a single gfx906 kernel
file, compared with 96 for gfx1100, and no `TensileLibrary_lazy_gfx906.dat`. So Ollama's GPU discovery drops the
device. `ROCM_AMDGPU_TARGETS` alone is therefore not enough for gfx906; it
needs a ROCm with gfx906 rocBLAS kernels such as ML-gfx906. The variant is
not maintained further.

ROCm builds from TheRock (ML-gfx906 7.14) differ from the official layout in
two ways, both handled here:

- **Kernel location:** rocBLAS kernels sit in one directory per target, `rocblas/library/gfx906/`. `Dockerfile.gfx906` links the index to where Ollama's discovery looks.
- **Extra libraries:** the HIP runtime needs `librocm_kpack` and `librocm_sysdeps_*`, which are bundled via `feat/rocm-build-options`. It also needs further libraries such as `libclang-cpp`. `Dockerfile.gfx906` bundles every library the runner resolves from `/opt/rocm` and prints the list in the build log.

The image labels `org.opencontainers.image.revision` and
`org.opencontainers.image.base.*` record the commit and the ROCm image.

How it is built:

1. `Dockerfile.gfx906` builds only the ROCm runner (`lib/ollama/rocm_v7_2`).
2. `Dockerfile.overlay` puts that runner into the official image of the same version.
3. `check-image.sh` checks the result:
   - the runner library is present;
   - the rocBLAS Tensile library for gfx906 is present (Ollama's GPU discovery requires it);
   - the runner contains gfx906 code objects;
   - all shared libraries resolve;
   - the Ollama version matches.

## Tests

`gfx906/tests/` holds scripts that test a running server on a gfx906 card.
They need Python 3 and nothing else, and take the server as `--url`
(default `http://localhost:11434`). All of them fix `temperature` 0 and a
seed, and stop with an error if the model is not entirely in VRAM.

| Script | What it does |
|---|---|
| `check.py MODEL [--image assets/chart.png]` | Model fully on the GPU, structured output by JSON schema, a tool call and, with `--image`, image input |
| `bench.py MODEL [--ctx 4096,16384,32768] [--parallel N]` | Read and write speed and time to first token per context size; the first run does not count |
| `soak.py MODEL --minutes N [--log FILE]` | Sustained load with a fixed set of prompts. The same prompt must give the same text every time; a different text is reported as a mismatch (exit code 3) |

`soak.py` is meant for a memory and cooling test: pick a model that nearly
fills the VRAM and let it run for hours. Watch temperatures and the kernel
log alongside; the script does not read them. Ending the script (Ctrl-C or
SIGTERM) closes the connection, which stops the generation on the server.
Run a short `soak.py` on a cool card first to see whether the backend
repeats its output at all before reading mismatches as errors.

Unit tests of the helpers: `python3 -m unittest discover -s gfx906/tests`.
`assets/make_chart.py` rebuilds the test image.

## Updating to a new Ollama release

1. Sync `main` with upstream and fetch the tags.
2. Rebase `feat/rocm-build-options` onto the new release tag.
3. Rebase `gfx906/build` onto `feat/rocm-build-options`.
4. Set `OLLAMA_VERSION` in `versions.env`.
5. Push. The workflow builds and pushes the `rocm7.14` variant. Other variants run via *Run workflow*.
