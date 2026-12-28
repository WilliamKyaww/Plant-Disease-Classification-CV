"""
Kaggle entry script for the tier A robustness test (DEC-015; tasks 6.15, 6.17).

1. Download the repository archive of COMMIT from GitHub.
2. Verify the attached PlantVillage images against the image index.
3. Find the attached run folders of each condition in CONDITIONS;
   src.robustness checks every checkpoint against its run record.
4. Score every model on the clean and corrupted test sample, and time it.

Push with:  kaggle kernels push -p kaggle_kernels/robustness
"""
import glob
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile

COMMIT = "92e2efe5b4481570e74f5370be0b830ab2882225"
REPO = "WilliamKyaww/Plant-Disease-Classification-CV"
CONDITIONS = ["C3"]  # C3 checkpoints (plain 15-class models) from pdd-c3-checkpoints
WORK = "/kaggle/working"
CODE = "/tmp/pdd/code"


def sh(args, env):
    print("$", " ".join(args), flush=True)
    subprocess.run(args, cwd=CODE, env=env, check=True)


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

    pv = [h for h in glob.glob("/kaggle/input/**/Pepper__bell___healthy", recursive=True)
          if glob.glob(os.path.join(h, "*.JPG")) or glob.glob(os.path.join(h, "*.jpg"))]
    if not pv:
        raise SystemExit("PlantVillage dataset not attached")
    pv_root = os.path.dirname(sorted(pv, key=len)[0])
    import json
    runs_roots = {}
    for path in glob.glob("/kaggle/input/**/run_record.json", recursive=True):
        with open(path) as handle:
            rec = json.load(handle)
        cond = rec.get("config", {}).get("condition")
        if rec.get("kind") == "experiment" and cond in CONDITIONS:
            runs_roots.setdefault(cond, set()).add(os.path.dirname(os.path.dirname(path)))
    for cond in CONDITIONS:
        if len(runs_roots.get(cond, ())) != 1:
            raise SystemExit(f"{cond}: expected one run folder, found {sorted(runs_roots.get(cond, ()))}")
    print(f"PlantVillage at {pv_root}; runs {runs_roots}", flush=True)

    env = dict(os.environ, PDD_PLANTVILLAGE_ROOT=pv_root, PDD_CODE_COMMIT=COMMIT, PDD_CODE_CLEAN="1",
               PYTHONUNBUFFERED="1")
    sh(["nvidia-smi"], env)
    sh([sys.executable, "-m", "src.platform_data", "verify", "--dataset", "plantvillage", "--root", pv_root,
        "--report", os.path.join(WORK, "verify_plantvillage.json")], env)
    for cond in CONDITIONS:
        sh([sys.executable, "-m", "src.robustness", next(iter(runs_roots[cond])), "--condition", cond,
            "--out", WORK], env)
    print("done", flush=True)


if __name__ == "__main__":
    main()
