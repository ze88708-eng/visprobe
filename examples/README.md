# VisProbe Examples & Data Formats

This directory contains offline demonstration data and documents both file formats consumed by the VisProbe CLI:

1. **Frozen paired evaluation tables** (`.jsonl` or `.csv`) used by `visprobe replay` and `AuditSession`.
2. **Local POPE-derived visual evaluation manifests** (`.jsonl`) used by `visprobe audit`.

---

## 1. Bundled Synthetic Demo Data (`synthetic_demo.jsonl`)

> **SYNTHETIC Data Notice:** `examples/synthetic_demo.jsonl` is **deterministically generated from preset rates** by `visprobe.demo_data.write_synthetic_demo_jsonl` for offline testing and demonstration. It is **not** real VLM output.

### Contents

- **Total rows:** `1,200` JSONL records (`N = 400` items × `3` degradation tiers).
- **Generation seed:** `42` (`baseline_accuracy = 0.85`, shared `a_correct` across all tiers).
- **Preset ground truth per tier (`tolerance = 5%`, `K_accept_max = 20`):**

| Tier | True Regressions `K` (`R_harm`) | True Recoveries (`R_recovery`) | `Acc(A)` | `Acc(B)` | Acceptable (`<= 5%`)? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `256px` | `4` (`1.0%`) | `2` (`0.5%`) | `0.850` | `0.845` | Yes |
| `128px` | `12` (`3.0%`) | `6` (`1.5%`) | `0.850` | `0.835` | Yes |
| `96px` | `32` (`8.0%`) | `12` (`3.0%`) | `0.850` | `0.800` | No |

### Frozen Table Schema (`visprobe replay`)

Each non-empty line in a frozen `.jsonl` file (or row in a `.csv` file) must contain four required fields:

| Field | Type (JSONL) | Type (CSV) | Description |
| :--- | :--- | :--- | :--- |
| `item_id` | non-empty `string` | non-empty `string` | Unique item identifier within each `tier`. |
| `tier` | non-empty `string` | non-empty `string` | Degradation tier label (e.g., `"256px"`, `"128px"`, `"96px"`). |
| `a_correct` | `boolean` (`true`/`false`) | `true`/`false`/`1`/`0` | Whether the model answered correctly under standard input `A`. |
| `b_correct` | `boolean` (`true`/`false`) | `true`/`false`/`1`/`0` | Whether the model answered correctly under degraded input `B`. |

Example line from `examples/synthetic_demo.jsonl` (extra provenance fields like `data_source` and `synthetic_notice` are permitted):

```json
{"item_id": "synthetic_item_0000", "tier": "256px", "a_correct": false, "b_correct": false, "data_source": "SYNTHETIC", "synthetic_notice": "SYNTHETIC DEMO DATA -- deterministically generated from preset rates for offline testing and demonstration; NOT real VLM evaluation results."}
```

Duplicate `(item_id, tier)` pairs are rejected by `visprobe.audit.replay.load_frozen`.

### Running & Regenerating

```bash
# Replay a single tier from the bundled SYNTHETIC file
visprobe replay --input examples/synthetic_demo.jsonl --tier 96px --seed 42

# Aggregate across 100 sampling-order permutations
visprobe replay --input examples/synthetic_demo.jsonl --tier 128px --seed 0 --num-seeds 100

# Regenerate examples/synthetic_demo.jsonl deterministically
python -c "from visprobe.demo_data import write_synthetic_demo_jsonl; write_synthetic_demo_jsonl('examples/synthetic_demo.jsonl')"
```

---

## 2. Live Audit Manifest Schema (`visprobe audit`)

For live VLM auditing (`visprobe audit --manifest ...`), VisProbe reads a local JSONL manifest derived from binary Yes/No benchmarks such as **POPE** (Li et al., EMNLP 2023).

> **Data Availability Notice:** VisProbe does **not** redistribute POPE annotations or underlying MSCOCO images. Users must obtain the benchmark data and images independently under their respective licenses and build a local manifest pointing to local image files.

### Required Fields

Each non-empty line must be a JSON object with all five required fields:

| Field | Type | Validation Rules |
| :--- | :--- | :--- |
| `item_id` | `string` | Non-empty and globally unique across the manifest (duplicates are rejected). |
| `source_id` | `string` | Non-empty source image identifier; used when `--deduplicate-source-id` is enabled to keep at most one question per source image (first occurrence in file order). |
| `image_path` | `string` | Non-empty path to a local image file (absolute, or relative to the manifest's parent directory). |
| `question` | `string` | Non-empty binary Yes/No question text. |
| `label` | `boolean` or `string` | Ground-truth answer: JSON `true`/`false` or case-insensitive `"yes"`/`"no"` (integers like `0`/`1` are rejected). |

### Example Manifest Lines (Illustrative Placeholders)

```jsonl
{"item_id": "pope_0001", "source_id": "COCO_val2014_000000000042", "image_path": "images/COCO_val2014_000000000042.jpg", "question": "Is there a dog in the image?", "label": "yes"}
{"item_id": "pope_0002", "source_id": "COCO_val2014_000000000073", "image_path": "images/COCO_val2014_000000000073.jpg", "question": "Is there a bicycle in the image?", "label": false}
```

### Validating a Manifest & Running Live Audit

You can inspect item count, source-image uniqueness, and Yes/No balance before making any API calls:

```bash
python -c "from visprobe.datasets.pope import load_manifest, manifest_summary; items = load_manifest('path/to/pope_manifest.jsonl', deduplicate_source_id=True); print(manifest_summary(items))"
```

Then run a live budgeted audit with credentials set strictly via environment variables:

```bash
export VISPROBE_API_KEY="your-vlm-api-key"
export VISPROBE_BASE_URL="https://api.example.com/v1"
export VISPROBE_MODEL="your-vlm-model-id"

visprobe audit \
  --manifest path/to/pope_manifest.jsonl \
  --tier 128px \
  --config configs/example.yaml \
  --deduplicate-source-id
```
