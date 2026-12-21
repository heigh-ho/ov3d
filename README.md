# MGRank3D

## Quick start on Colab

https://colab.research.google.com/github/heigh-ho/ov3d/blob/notebook/notebooks/OV3D.ipynb

## Installation

Run the commands below from the repository root.

```bash
sudo apt update
sudo apt install -y cmake build-essential
conda create -n ov3d python=3.13 -y
conda activate ov3d
conda install -c conda-forge libpng zlib -y
python -m pip install -e .
python -m pip install git+https://github.com/ultralytics/CLIP.git
mkdir -p checkpoints
curl -fL https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26l-seg.pt -o checkpoints/yoloe-26l-seg.pt
curl -fL https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip2_b.ts -o checkpoints/mobileclip2_b.ts
```

## Data preparation

For ScanNet200, keep each scene's `.sens` file, `_vh_clean_2.ply` mesh and
aggregation and segmentation annotations under `scans/<scene>/`.
For Replica or ScanNet++ v2, run the corresponding downloader.

```bash
# Replica
python scripts/download_replica.py

# ScanNet++ v2
python scripts/download_scannetpp.py --token-file /path/to/.token
```

Edit [configs/base.yaml](configs/base.yaml) to use absolute paths on your machine.

- Set `paths.checkpoints` to the `checkpoints/` directory created above and
  `paths.cache_root` to a writable directory.
- Under `datasets.<dataset>`, set `paths.raw_root` to the dataset directory and
  `paths.prepared_root` to a separate output directory for each dataset.

| `--dataset` | Raw data location | Additional settings |
| --- | --- | --- |
| `scannet200` (default) | Parent of `scans/` | Set `paths.label_tsv` to `scannetv2-labels.combined.tsv` |
| `replica` | `../data_replica` by default | Keep the bundled mesh and vertex annotations together |
| `scannetpp_v2` | `../data_scannetpp_v2` by default | Set `data.split_file` to `splits/nvs_sem_val.txt` inside the dataset |

The examples below use Replica. For another dataset, change `--dataset` and
the corresponding output paths.

```bash
python -m ov3d_refine.cli prepare --dataset replica --workers 8
```

Preparation writes `split.txt` under `paths.prepared_root`. Keep the raw files
in place because prepared scenes link to them.

## Evaluation

Run inference and evaluate the prepared split. Add `--limit-scenes 1` for a
quick check. Both `run` and `benchmark` use `cuda:0` by default and accept
`--device cpu`. 

Triton compiles CUDA kernels on first use. The time `run` reports for the
first scene that requires GPU inference includes this compilation overhead.
The per-scene time that `run` prints in the terminal includes prediction
export.

```bash
python -m ov3d_refine.cli run --dataset replica --out runs/replica \
  --evaluate --eval-workers 8 --fail-fast
```

## Runtime benchmarks

`benchmark` warms up each task on the first scene before timing uncached
inference. Reported latency excludes Triton CUDA kernel compilation on
first use during warm-up, as well as model loading, export and evaluation.

```bash
python -m ov3d_refine.cli benchmark --dataset replica \
  --repeats 3 --out runs/benchmark
```

## Export artifacts

Use `export-artifacts` for saved predictions from the `all` or `instance-top1`
task. To export during inference, add `--artifacts-dir runs/artifacts` to `run`.

```bash
python -m ov3d_refine.cli export-artifacts --run-dir runs/replica/base \
  --out runs/artifacts
```

`runs/artifacts/replica/<scene>/` contains `pred_masks.npz`,
coloured PLY meshes, PNG views and `summary.json`.

## Custom vocabulary

Pass quoted class names to `run` or `benchmark`. Use a new output directory
for each vocabulary. Custom class IDs follow input order starting at zero,
so `--evaluate` is unavailable.

```bash
python -m ov3d_refine.cli run --dataset replica --limit-scenes 1 \
  --classes "wooden table" "folding chair" "kitchen counter" \
  --out runs/custom --artifacts-dir runs/custom/artifacts
```

You can also use `--classes-file configs/custom-classes.example.txt` with
[one class per line](configs/custom-classes.example.txt).

## LLM prompt for class aliases and priors

Use the [class labels](src/ov3d_refine/data/labels.py) with the prompt below
to generate [aliases](src/ov3d_refine/data/prompts.py),
[room priors](src/ov3d_refine/data/rooms.py) and
[size priors](src/ov3d_refine/data/size_priors.py).

<details>
<summary>Show prompt</summary>

```text
Generate four Python dictionaries for an open-vocabulary indoor object detector.
Use only the supplied class names and everyday knowledge of indoor objects.
Exclude scene observations, dataset annotations, and dataset statistics.
Preserve each class name exactly as a key, including spaces and hyphens.

1. SYNONYMS and EXTRA_SYNONYMS. For each name in CLASS_LABELS_200, put the
   exact name first in a list, followed by up to three distinct, lowercase
   noun phrases a detector could use for the same object. Use common aliases
   or visually recognizable variants in the style of LVIS or Objects365.
   Keep just the name when it stands well on its own. Put these lists in
   SYNONYMS. Apply the same rule to the remaining names in
   CLASS_LABELS_REPLICA_51 and CLASS_LABELS_SCANNETPP_100, collecting each
   additional name once in EXTRA_SYNONYMS.

2. TYPICALITY. For every key in those two dictionaries, rate how typical the
   object is in each room independently. The room order is kitchen, bathroom,
   bedroom, living, office, meeting, laundry, hallway, storage, dining.
   Use 0 for rare, 1 for occasional, 2 for common, and 3
   for characteristic. Write the ten digits as one quoted string, preserving
   leading zeros. For example, whiteboard has "0000330000".

3. SIZE_PRIORS. Cover every TYPICALITY key plus any remaining CLASS_LABELS_20
   names, including otherfurniture. For each class, estimate four ranges in
   metres that would each cover roughly 90% of ordinary indoor instances.
   Use one (height_lo, height_hi, length_lo, length_hi, width_lo, width_hi,
   top_lo, top_hi) tuple per class.
   Height is the object's vertical extent. Length and width are its longer
   and shorter horizontal extents. Top is the elevation of its highest point
   above the floor, including any support or mounting height. For example, a
   wall-mounted whiteboard can be 0.6–1.3 m tall with its top 1.6–2.2 m above
   the floor. Use finite, nonnegative bounds with each low below its high.

Return only the four Python assignments, using a dictionary literal for each.
```

</details>
