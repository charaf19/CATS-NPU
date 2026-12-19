# Phase 14 numerical results

**VERSION-DEPENDENT BEHAVIOR IDENTIFIED.** The same physical Intel AI Boost 3720 produced reproducible FP16 membership errors under three OpenVINO packages. Two further observations change the manuscript. Stable order failed with both proposed mitigations under 2026.2.1. In the adjacent test, 2026.4.1 returned different values for unchanged IDs. Neither effect follows from counting membership errors alone.

## Coverage and historical agreement

A = 2026.4.1, B = 2026.3.1, C = 2026.2.1. All 15 scheduled processes completed on AC, including nine panel sessions. Of 5,832 planned NPU and 2,916 CPU panel calls, all completed. The adjacent probes added 12 batches per backend, each with 63,487 rows. All 1,470 compilations per backend succeeded, 490 per package. No fallback, unsupported configurations, missing results, inference errors or captured warnings occurred. All CPU controls passed. No NPU panel input/configuration varied in raw output over its six calls. All structural checks passed.

A matched the archived Phase 13 panel and adjacent results down to dtype and bytes, accounting for the historical singleton ID axis. This agreement survived a driver and core compiler change. B matched A on the entire hierarchical panel. The following entries are **failures per 324 calls** in membership / value association / stable sequence / complete order. Each calls column represents 54 cases repeated six times.

| Configuration | Historical | A | B | C |
|---|---|---|---|---|
| FP16 |168/54/174/174|168/54/174/174|168/54/174/174|168/54/198/198|
| Promotion |168/54/174/174|168/54/174/174|168/54/174/174|168/54/198/198|
| TopK only |144/174/144/174|144/174/144/174|144/174/144/174|150/174/180/198|
| Reshape only |168/54/174/174|168/54/174/174|168/54/174/174|168/54/198/198|
| Combined |0/0/0/0|0/0/0/0|0/0/0/0|0/0/60/60|
| INT32 |0/0/0/0|0/0/0/0|0/0/0/0|0/0/60/60|

In FP16, promotion and Reshape-only, 120 calls each failed each ordering check on each version. All TopK-only outputs were nonincreasing both by returned values and by source scores. Diagnostics overlap. Tables [P14-2](../results/phase14/analysis/P14-2.json) and [P14-7](../results/phase14/analysis/P14-7.json) supply counts. See [scalar verification](../results/phase14/provenance/scalar_verification.json) for the independent pass.

## Paired cases and ties

For each of the first four configurations, A to C yielded 21 PP, four PF, zero FP and 29 FF on complete correctness. The failure intersection/union was 29/33 (Jaccard 0.879). Six inputs changed IDs, one changed returned value bytes and two changed outputs despite retaining their failure classification. The added complete failures were mixed ties/extremes at K=10 for all three widths and K=100 for W=512. Only TopK-only added a membership failure, at W=256,K=100 in that family. The complete transition for each of combined and INT32 was 44/10/0/0 (intersection 0, union 10). The same ten inputs changed IDs in both, including six mixed ties/extremes settings and four subnormal settings. Association remained exact. Combined changed one value array at the byte level and INT32 changed none. The two newer releases have empty complete failure sets for both mitigations. We report both-empty with undefined Jaccard.

The [paired records](../results/phase14/analysis/paired.json) enumerate exact cases, including changes that retained their classification. [P14-3](../results/phase14/analysis/P14-3.json) and [P14-6](../results/phase14/analysis/P14-6.json) cover all contrasts and predicates. An older-release failure that passes later is consistent with improved behavior within this panel. Chronology alone does not establish what changed internally.

## Cross-tile subset and witness

At each W in 128, 256, 512 and K in 1, 10, 100, six calls per setting gave identical classification across releases. Each of the first four configurations missed all K stable winners in every call, for zero hits out of 1,998 slots per configuration per version (overlap 0, loss 1). Combined and INT32 had 1,998 hits each (overlap 1, loss 0). The 54 calls per configuration are already included above. FP16, promotion and Reshape-only each had 54 membership, 18 association, 54 sequence and 54 complete failures, with 18 sorted but incorrect. TopK-only had 54 of each, all sorted but incorrect. Neither mitigation had any failures here. This synthetic candidate overlap describes exact winner recovery only.

At N=257, W=128, K=10, let u be 2 to the power −24. The input is −1 except for IDs 0 through 9 with scores u through 10u, IDs 128 through 137 with scores 20u down to 11u and the final score −u. These are the actual outputs on **each of A, B and C**, every repeat. Arrows include both endpoints.

| Configuration | Observed IDs | Returned values | One-based source ranks | Hits |
|---|---|---|---|---:|
| FP16, promotion, Reshape only | 0 → 9 | 1u → 10u | 20 → 11 | 0 |
| TopK only | 9 → 0 | ten zeros | 11 → 20 | 0 |
| Combined | 128 → 137 | 20u → 11u | 1 → 10 | 10 |
| INT32 | 128 → 137 | 32788 → 32779 (codes) | 1 → 10 | 10 |

The expected stable sequence is 128 through 137. [Witness](../results/phase14/analysis/witness.json), [positions and ranks](../results/phase14/analysis/cross_tile_positions.csv) and [P14-4](../results/phase14/analysis/P14-4.json) provide the exact outputs. Positions use the first of six invariant calls. All repetitions remain in calls.json and the raw archives.

## Adjacent representation pairs

For direct FP16, promotion without protection, and direct FP16 with TopK preservation, all packages failed membership on the same 2,046 rows (1,023 on each side of zero). The signed-zero pair, positive transition and 61,438 remaining normal pairs passed. A had 2,046 association failures and 2,047 complete failures in each batch. B and C had zero association failures and 2,046 complete failures. The additional complete failure on A occurred at row 30719, pair 0x8400 and 0x83ff. A selected ID 1 yet returned −0 instead of −1023u. B and C returned −1023u. Relative to A, each earlier package changed 2,046 values without changing an ID in each of these three batches. This is consistent with a possible later package regression in value association. The available versions do not date or explain its introduction.

Promoted direct TopK with protection passed all rows everywhere. The corresponding TopK-only hierarchical configuration failed all nine cross-tile settings. This addresses the direct versus composed question for two different input regimes. It does not estimate a causal graph effect on matched inputs. See [regions](../results/phase14/analysis/P14-5.json), [failure indices](../results/phase14/analysis/adjacent_failures.json), [differences](../results/phase14/analysis/adjacent_changes.json) and [boundary and value details](../results/phase14/analysis/adjacent_detail.json).

## Graph evidence

For six representative hierarchies and four selector exports per release, raw model XML sometimes differed. The first normalization retained generated output_names. Removing those along with friendly, layer and tensor names yielded identical canonical XML and BIN hashes for each corresponding graph, including topology, precision, stable attributes and constants. Runtime exports were limited parameter/constant/result representations. The compiled-model interface reported PLUGIN and an uncached compilation. The layer option was accepted at compilation but its value could not be read back as a compiled-model property. Its internal application is unobserved. See [initial comparison](../results/phase14/provenance/graph_comparison.json), [name-insensitive comparison](../results/phase14/provenance/name_insensitive.json) and [environment comparison](PHASE14_ENVIRONMENT_COMPARISON.md).
