# Manifests

Tracked metadata that defines which data an experiment uses. Images are never
stored here; they stay in `Datasets/` (local) or on external storage.

| Path | Contents |
| --- | --- |
| `plantvillage/upstream/` | The PlantVillage authors' leaf map, copied unchanged, with its provenance |
| `plantvillage/image_index.csv` | One row per local PlantVillage image: SHA-256, dHash, leaf group, grouping evidence, v2 partition |
| `plantvillage/splits/v2/` | The frozen leaf-grouped split used by protocol v2: `train.csv`, `val.csv`, `test.csv`, `excluded.csv`, `manifest.json`, `report.json` |

Split v1 has not moved. It remains `CSV/plantvillage_{train,val,test}.csv` with
`results/split_manifests/latest_split_manifest.json`, and is kept as historical
evidence.

## Rules

- A split is frozen once it exists. Changing it means a new version folder
  (`splits/v3/`), never an edit. `src.build_split_v2` refuses to overwrite.
- Every file here uses LF line endings (see `.gitattributes`), so the recorded
  SHA-256 values hold on Windows, Colab and Kaggle.
- `excluded.csv` lists every image removed from v2 with the rule that removed it.
  Exclusion rules are fixed before any model is trained on the split.

## Checks

```text
py -3.13 -m src.build_split_v2 --dry-run        recompute the split and report; writes nothing
py -3.13 -m unittest tests.test_split_v2_frozen  verify the frozen files (leaks, hashes, v1 untouched)
```

The reasoning and measurements behind the grouping rules are in
`Documentation/research/protocol.md` (section "PlantVillage split v2").
