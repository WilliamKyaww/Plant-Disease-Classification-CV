"""
Kaggle entry script for the similar-colour background stress test (task 5.21).

1. Download the repository archive of COMMIT from GitHub.
2. Verify the attached PlantVillage images, leaf masks and backgrounds against
   their frozen manifests.
3. Find the attached run folders of CONDITIONS (datasets
   williamkyaww/pdd-<condition>-checkpoints); src.robustness.find_runs checks every
   checkpoint against its run record.
4. Score every model on the original test sample and on the composites.

Push with:  kaggle kernels push -p kaggle_kernels/stress
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile

COMMIT = "de8b2e641c0a7ce13311812d0b901d621ff5345e"
REPO = "WilliamKyaww/Plant-Disease-Classification-CV"
CONDITIONS = "C2,C3"  # version 2: C3, with C2 again as a check that the composites reproduce
WORK = "/kaggle/working"
CODE = "/tmp/pdd/code"


def sh(args, env):
    print("$", " ".join(args), flush=True)
    subprocess.run(args, cwd=CODE, env=env, check=True)


def find_plantvillage(base="/kaggle/input"):
    hits = [h for h in glob.glob(f"{base}/**/Pepper__bell___healthy", recursive=True)
            if glob.glob(os.path.join(h, "*.JPG")) or glob.glob(os.path.join(h, "*.jpg"))]
    return os.path.dirname(sorted(hits, key=len)[0]) if hits else None


def find_dataset_file(name, must_contain, base="/kaggle/input"):
    hits = [h for h in glob.glob(f"{base}/**/{name}", recursive=True) if must_contain in h]
    return os.path.dirname(sorted(hits, key=len)[0]) if hits else None


def run_roots(conditions, base="/kaggle/input"):
    """One folder of run folders per condition; refuses ambiguity."""
    roots = {}
    for path in glob.glob(f"{base}/**/run_record.json", recursive=True):
        with open(path) as handle:
            rec = json.load(handle)
        cond = rec.get("config", {}).get("condition")
        if rec.get("kind") == "experiment" and cond in conditions:
            roots.setdefault(cond, set()).add(os.path.dirname(os.path.dirname(path)))
    missing = [c for c in conditions if c not in roots]
    if missing:
        raise SystemExit(f"No run records for {missing}")
    for cond, found in roots.items():
        if len(found) != 1:
            raise SystemExit(f"{cond} runs found in several folders: {sorted(found)}")
    return {c: roots[c].pop() for c in conditions}


def main():
    if not (len(COMMIT) == 40 and all(c in "0123456789abcdef" for c in COMMIT)):
        raise SystemExit("Set COMMIT to a full 40-character commit SHA")
    os.makedirs("/tmp/pdd", exist_ok=True)
    urllib.request.urlretrieve(f"https://github.com/{REPO}/archive/{COMMIT}.zip", "/tmp/pdd/code.zip")
    with zipfile.ZipFile("/tmp/pdd/code.zip") as z:
        top = z.namelist()[0].split("/")[0]
        z.extractall("/tmp/pdd")
    if os.path.isdir(CODE):
        shutil.rmtree(CODE)
    os.rename(os.path.join("/tmp/pdd", top), CODE)

    pv_root = find_plantvillage()
    mask_root = find_dataset_file("masks.csv", "leaf-masks")
    background_root = find_dataset_file("manifest.csv", "backgrounds")
    if not (pv_root and mask_root and background_root):
        raise SystemExit(f"Missing inputs: PlantVillage={pv_root}, masks={mask_root}, "
                         f"backgrounds={background_root}")
    roots = run_roots(CONDITIONS.split(","))
    print(f"PlantVillage {pv_root}; masks {mask_root}; backgrounds {background_root}; runs {roots}", flush=True)

    env = dict(os.environ, PDD_PLANTVILLAGE_ROOT=pv_root, PDD_MASK_ROOT=mask_root,
               PDD_BACKGROUND_ROOT=background_root, PDD_CODE_COMMIT=COMMIT, PDD_CODE_CLEAN="1",
               PYTHONUNBUFFERED="1")
    sh(["nvidia-smi"], env)
    sh([sys.executable, "-m", "src.platform_data", "verify", "--dataset", "plantvillage", "--root", pv_root,
        "--report", os.path.join(WORK, "verify_plantvillage.json")], env)
    sh([sys.executable, "-m", "src.leaf_masks", "verify", "--root", mask_root], env)
    sh([sys.executable, "-m", "src.backgrounds", "verify", "--root", background_root], env)
    sh([sys.executable, "-m", "src.stress_backgrounds", "score", *sorted(set(roots.values())),
        "--conditions", CONDITIONS, "--out", WORK], env)
    print("done", flush=True)


if __name__ == "__main__":
    main()
