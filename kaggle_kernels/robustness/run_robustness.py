"""
Kaggle entry script for the tier A robustness test (DEC-015; tasks 6.15, 6.17).

1. Download the repository archive of COMMIT from GitHub.
2. Verify the attached PlantVillage images against the image index.
3. Find the attached C0 run folders (dataset williamkyaww/pdd-c0-checkpoints);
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

COMMIT = "a18de6af7c58231aa6ccea69c25d81017ce97126"
REPO = "WilliamKyaww/Plant-Disease-Classification-CV"
CONDITION = "C1"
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
    records = []
    for path in glob.glob("/kaggle/input/**/run_record.json", recursive=True):
        with open(path) as handle:
            rec = json.load(handle)
        if rec.get("kind") == "experiment" and rec["config"]["condition"] == CONDITION:
            records.append(path)
    if not records:
        raise SystemExit(f"No {CONDITION} run records found in the attached inputs")
    roots = {os.path.dirname(os.path.dirname(p)) for p in records}
    if len(roots) != 1:
        raise SystemExit(f"{CONDITION} runs found in several folders: {sorted(roots)}")
    runs_root = roots.pop()
    print(f"PlantVillage at {pv_root}; {len(records)} run records under {runs_root}", flush=True)

    env = dict(os.environ, PDD_PLANTVILLAGE_ROOT=pv_root, PDD_CODE_COMMIT=COMMIT, PDD_CODE_CLEAN="1",
               PYTHONUNBUFFERED="1")
    sh(["nvidia-smi"], env)
    sh([sys.executable, "-m", "src.platform_data", "verify", "--dataset", "plantvillage", "--root", pv_root,
        "--report", os.path.join(WORK, "verify_plantvillage.json")], env)
    sh([sys.executable, "-m", "src.robustness", runs_root, "--condition", CONDITION, "--out", WORK], env)
    print("done", flush=True)


if __name__ == "__main__":
    main()
