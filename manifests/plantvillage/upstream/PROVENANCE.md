# Provenance: `leaf-map.json`

| | |
| --- | --- |
| **What it is** | The PlantVillage authors' mapping from capture identifier to class and leaf number. It records which photographs show the same physical leaf. |
| **Source** | <https://github.com/spMohanty/PlantVillage-Dataset>, file `leaf-map.json` at the repository root (an identical-size copy sits in `leaf_grouping/`) |
| **Copied** | 2026-11-11, unchanged |
| **Repository head when copied** | `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a` (2026-02-05) |
| **Last commit touching the file** | `40789680ba2e6382608dba47b397688fcbd0d04a` (2016-08-04) |
| **SHA-256** | `3b4b253683c6911744959a3870a92509b1faa1ee34e9f8585e21d0fe6337a25b` |
| **Size** | 2,429,879 bytes |
| **Licence** | The upstream repository has no licence file. Its Hugging Face dataset card (`README_HF.md`) declares `cc-by-sa-3.0` for the dataset. Treat this copy as CC BY-SA 3.0 material attributed to the PlantVillage authors. |
| **Cite** | Mohanty, Hughes and Salathé (2016), *Using Deep Learning for Image-Based Plant Disease Detection*, Frontiers in Plant Science 7:1419. The paper states that mappings exist for 41,112 of 54,306 images and that same-leaf images were kept on one side of their train/test split. |

## Structure

A JSON object. Each key is a lower-cased capture identifier, `"<series> <number>"`
(for example `"rs_early.b 7557"`). Each value is a list of
`"<Class>:::<leaf number>"` strings. A capture identifier can be listed under more
than one class (the `rs_hl` series is used for both potato and tomato healthy
leaves), so lookups must filter by class.

## What was verified locally (2026-11-11)

- The local Kaggle-derived images are named `<uuid>___<series> <number>.<ext>`.
  Three sampled files are byte-identical to upstream `raw/color`.
- 14,935 of the 20,638 local images are found in the map directly.
- A further 1,404 (all of Tomato Target Spot) are found through one alias: the
  local series `Com.G_TgS_FL` appears in the map as `com.g_fl`. All 1,404 capture
  numbers match and the upstream series holds exactly 1,404 Target Spot entries.
- In every mapped series a leaf occupies one contiguous run of captures: 0 of
  3,717 leaf groups are interrupted by another leaf. Runs are 4 captures long in
  13 of 16 series and at most 17 in the three `JR_` series.
- Not covered by the map: Tomato Mosaic Virus (`PSU_CG`), the `JR_Sept.L.S` and
  `Keller.St_CG` Septoria series, the `UF.GRC_YLCV_Lab` series, and the greenhouse
  `GH_HL Leaf` / `GHLB* Leaf` series (whose file names carry a leaf number).

## How it is used

`src/leaf_groups.py` reads it to build leaf groups for split v2.
`src/build_split_v2.py` checks the SHA-256 above before using the file.
