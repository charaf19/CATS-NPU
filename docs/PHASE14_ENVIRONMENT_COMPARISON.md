# Runtime and device provenance

The selection policy and official compatibility links are in [the initial audit](PHASE14_INITIAL_AUDIT.md). The reference and two earlier minor releases installed from official PyPI Windows AMD64 CPython 3.11 wheels without dependency overrides. Each environment has its own site-packages. Python 3.11.0, NumPy 2.4.6, telemetry 2025.2.0 and all remaining installed package versions match across the three environments apart from OpenVINO. The project source was exposed via PYTHONPATH. Its existing egg-info makes it visible to pip freeze. This numerical environment does not require the historical CUDA/embedding stack.

| Package | Python and NPU plugin build | Core compiler | Compiled PLUGIN compiler |
|---|---|---:|---:|
| A | 2026.4.1-22982-e213a147257-releases/2026/4 | 524291 | 524292 |
| B | 2026.3.1-22476-759c5a6ab8c-releases/2026/3 | 524291 | 524290 |
| C | 2026.2.1-21919-ede283a88e3-releases/2026/2 | 524291 | 524289 |

Windows 11 Pro build 26300, Intel Core Ultra 7 255H, Intel AI Boost 3720, NVIDIA GeForce RTX 5060 Laptop GPU. OpenVINO enumerated CPU, GPU.0, GPU.1 and NPU. The GPU was outside numerical execution. Driver 1005540 was shared across releases. The historical run recorded driver 1004512 and core compiler 458778. It did not establish a compiled-model version by that property.

For each release, results/phase14/environment/<version>/preflight.json records pip freeze and check, wheel URLs and digests, supported properties, power, variables and process memory mappings before and after compilation. Paths are relative to the repository or reference the Windows driver store. Each process loaded its own runtime and plugin binaries. The Intel driver store contributes a shared user-mode driver and compiler loader. Explicit PLUGIN compilation also maps a package-local compiler. Compare the compiler DLL hashes and compiled-model version, separately from Core.get_property. The intervention changes a package including its compiler. Attribution to any component alone is unavailable.

## Preflight evidence and corrections

Before collection, a diagnostic graph compile using an ordinary ascending vector checked access to driver and package modules and model export. Initial path validation identified a Windows DriverStore loader. The validator recognizes only named driver components in that store while requiring package-local runtime and plugin binaries. The separate fixed smoke input repeats [3,1,7,2,7,4] to length 193, K=5, W=128. All 36 CPU/NPU graph attempts completed. The first smoke checker expected flat row IDs. The Gather layer has an extra singleton dimension. Retain its erroneous structural flags in preflight.json for provenance and use shape_review.json, recomputed from the same saved arrays before freeze. All CPU runs and A/B NPU runs returned [2,4,8,10,14]. C returned [2,4,64,68,124] for all six configurations, selecting tied maxima with incorrect stable IDs. This ordinary check is external to the adversarial panel and did not change release selection.
