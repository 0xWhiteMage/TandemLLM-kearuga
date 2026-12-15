# Check a model description on a device

Run these commands at the root of a TandemEngine checkout with the engine’s Python environment. The fixture uses generated weights and needs no model download.

```sh
python tools/family_check.py inspect
python tools/family_check.py identity lfm2_moe
python tools/family_inventory.py --check

work=$(mktemp -d)
echo '{"hidden_size":32,"intermediate_size":64,"vocab_size":128}' > "$work/config.json"
python tools/family_check.py scaffold "$work/config.json" > "$work/fixture.json"
python tools/family_check.py explain "$work/fixture.json" --recurrent
python tools/family_check.py validate "$work/fixture.json" --device cpu
```

`inspect` follows each registered serving entry in source. A description file alone says nothing about which path a request takes. `identity` reads the registered entry and the engine’s source fingerprint with empty request extras. The inventory check compares model dependencies with [the reviewed counts](../tests/family_boundaries.json).

## Device checks

The scaffold reads dimensions and an optional seed. It caps dimensions at 256 and emits the tensor shapes for a dense model. A fixture with incompatible shapes fails before allocation. `explain` lists row, block and prompt chunk plans, digests and scratch buffers. Add `--recurrent` to include the three-tap convolution.

`validate` executes both descriptions with FP32 weights and graph capture off. It checks prompt chunks, a decode step, restoration of a saved state and a fresh lane. The comparison with CPU requires the same greedy tokens and uses absolute and relative tolerances of 0.00002 for logits. Restore on the same device requires exact equality.

| Device argument | Runtime |
| --- | --- |
| `cpu` | Eager reference |
| `cuda` | NVIDIA CUDA |
| `rocm` | HIP build of PyTorch |
| `mps` | Apple Metal with CPU fallback disabled |
| `xpu` | Intel XPU |

An unavailable device fails the command. Accelerator fixtures report **Experimental**. Test each checkpoint with its own loader and serving path. Check its outputs against the vendor reference.

## Compare two revisions

Run the family script on both revisions with the same Python environment. Use the same host for both. The OCR cases exercise the text decoders. Image inputs belong to the separate vendor parity tests.

```sh
python tests/families/p1.py job --before origin/main --out "$work/parity"
python tools/family_check.py record p1 --family lightonocr \
  --from "$work/parity/after.json" --out "$work/lightonocr.json"
```

For a deployment, put the `family`, `entry` and `fingerprint` from `identity` in a selection file. Add the pack digest in `pack`, the plan digest in `plan`, and the measured `device`, `backend`, `dtype` and `workload`. Pass the selection to `record` with `--selection FILE`. Regenerate the file when any of these inputs changes.

`python tools/family_check.py matrix evidence.json` reads a JSON object with a `deployments` array. Each element contains a `selection` and optional `evidence`. Keep the original runs beside the report. The tool checks the supplied records and the local source tree. It does not execute a vendor reference or contact the serving process.

| Field in evidence | Meaning |
| --- | --- |
| `selection` | Identity under test |
| `vendor`, `chunk`, `tree`, `multi_lane`, `http`, `device` | Each true only after the corresponding comparison or smoke test passes |
| `p1` through `p6` | Each contains `before` and `after` records with `pin`, `family` and `cases`. Each candidate record carries its selection. |
| `reference` | True for an oracle |
| `unsupported` | Reason for a known incompatibility |

P1 records family digests. P2 traces launches. P3 covers logits and state. P4 compares served text. P5 tests cache restores. P6 records state layout. The built-in drivers for P2, P3 and P6 exercise CPU fixtures. A supported deployment needs records from the actual execution path. Missing or stale evidence leaves support unknown or experimental. The report counts a migration only when the registered entry uses the shared builder and the checks pass. It never switches a serving route or adopts a cache.

## Compare performance

Keep the device and software versions fixed across both runs. Use the same prompts with the same pack and precision. Read the live capacity before starting a concurrent workload. During the run, record the number of simultaneous decoders and how many requests queued. Keep a single-user control for each workload. Compare the result against the recipe author’s number when the shape matches. Stop and verify the setup if the rates differ by a factor greater than 1.5.

`python tools/family_check.py calibrate pairs.json` takes an array of at least three pairs. Each pair has a distinct string `pair_id` and two arrays, `before` and `after`. Include two or more families. Each row has the following fields.

| Group | Fields |
| --- | --- |
| Build | `entry`, `plan`, `fingerprint` |
| Workload | `device`, `driver`, `runtime`, `backend`, `dtype`, `family`, `pack`, `workload`, `regime`, `shape`, `concurrency` |
| Effective limits in `knobs` | `batch_size`, `max_seqs`, `slots`, `chunk_size`, `cache_size`, `prefix_cache` |
| Evidence | `batch_limit_live`, `decoding_at_once`, `queued`, `bit_equal`, optional `author_tok_s` |
| Measurements | `tok_s`, `prefill_tok_s`, `per_request_tok_s`, `ttft_ms`, `itl_ms`, `p95_ms`, `peak_bytes`, `cold_load_ms` |

The comparison rejects queued runs and mismatched workloads. It checks median throughput against the 2% regression limit. To report an optimized deployment, include the pairs under `calibration` in the matrix input and set the deployment’s `calibration_id` to the matching result ID. The candidate must already qualify for support and show higher median throughput across all requests. The report leaves serving defaults unchanged.

## Share pending memory reservations

Set `TANDEM_CLAIM_DB` to the same local SQLite file in the text server and OCR gateway. Both processes need write access to its directory. Leave the variable unset to disable the ledger. Use one `TANDEM_CLAIM_POOL` name per shared budget. Its default is `unified`.

Start with `TANDEM_CLAIM_MODE=shadow`. Compare the `peer_claims` counters with measured free memory. In `enforce` mode a competing reservation can defer text admission or return HTTP 503 at OCR startup. A ready OCR worker contributes to resident memory. Its startup reservation ends when it becomes ready. Text releases its prefill workspace and keeps the remaining KV reservation through decode. The next ledger transaction removes reservations left by a dead process.
