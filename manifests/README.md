# Manifests

Tracked metadata that defines which data an experiment uses. Images are never
stored here; they stay in `Datasets/` (local) or on external storage.

| Path | Contents |
| --- | --- |
| `plantvillage/upstream/` | The PlantVillage authors' leaf map, copied unchanged, with its provenance |
| `plantvillage/image_index.csv` | One row per local PlantVillage image: SHA-256, dHash, leaf group, grouping evidence, v2 partition |
| `plantvillage/splits/v2/` | The frozen leaf-grouped split used by protocol v2: `train.csv`, `val.csv`, `test.csv`, `excluded.csv`, `manifest.json`, `report.json` |
| `external/class_map.csv` | Each external dataset's classes against the 15 PlantVillage classes, with match type and listed image count |
| `external/<dataset>/<version>/` | Frozen manifest of an external test set: `images.csv` (every image of the evaluated classes, hashes, status, exclusion reason) and `manifest.json` (source, pinned commit, rules, counts) |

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
py -3.13 -m src.build_split_v2 --dry-run          recompute the split and report; writes nothing
py -3.13 -m unittest tests.test_split_v2_frozen    verify the frozen split (leaks, hashes, v1 untouched)
py -3.13 -m unittest tests.test_external_frozen    verify the frozen external manifests
```

To rebuild an external manifest and compare (writes nothing):

```text
py -3.13 -m src.external_manifest --dataset field_pv --github PatrickGui/FPDR ^
    --commit 58e393c685ad065e7109c7685b0c05d488abfc6d --prefix data/Field-PlantVillage --dry-run
py -3.13 -m src.external_manifest --dataset plantdoc --github pratikkayal/PlantDoc-Dataset ^
    --commit 5467f6012d78d1c446145d5f582da6096f852ae8 ^
    --flag-against manifests/external/field_pv/v1/images.csv --dry-run
```

The reasoning and measurements behind the grouping rules are in
`docs/research/protocol.md` (section 2, "Source data: PlantVillage split v2").
