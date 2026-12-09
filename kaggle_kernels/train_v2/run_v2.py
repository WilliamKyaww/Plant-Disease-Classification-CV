"""
Kaggle entry script for protocol v2 (task 2.13). Thin on purpose: every step is
a command of the repository code at a stated commit.

1. Download the repository archive of COMMIT from GitHub (no local edits).
2. Find the attached PlantVillage dataset and verify every image by SHA-256
   against manifests/plantvillage/image_index.csv (task 2.04).
3. Download PlantDoc and Field-PV images from their pinned commits and verify
   them against the frozen manifests.
4. Optionally load all five pretrained weight sets and record each file's
   SHA-256 (task 2.02).
5. Copy any earlier run folders found in attached inputs, so unfinished runs
   resume and completed runs are skipped.
6. Run the queue with src.train_v2; outputs go to /kaggle/working/runs and are
   saved with the notebook version.

Edit COMMIT and QUEUE, then push with:  kaggle kernels push -p kaggle_kernels/train_v2
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile

COMMIT = "2dc8bafd909c02d0fc8924cc67a2bb59170d7651"
REPO = "WilliamKyaww/Plant-Disease-Classification-CV"
CHECK_WEIGHTS = True
# One entry per train_v2 command; each is a list of command-line arguments.
QUEUE = [
    ["--smoke", "--models", "resnet50", "--seeds", "41", "--lr", "1e-4",
     "--epochs", "1", "--max-per-class", "8", "--num-workers", "2"],
]

WORK = "/kaggle/working"
CODE = "/tmp/pdd/code"
EXTERNAL = "/tmp/pdd/external"


def sh(args, env=None):
    print("$", " ".join(args), flush=True)
    subprocess.run(args, cwd=CODE, env=env, check=True)


def fetch_code():
    url = f"https://github.com/{REPO}/archive/{COMMIT}.zip"
    archive = "/tmp/pdd/code.zip"
    os.makedirs("/tmp/pdd", exist_ok=True)
    urllib.request.urlretrieve(url, archive)
    with zipfile.ZipFile(archive) as z:
        top = z.namelist()[0].split("/")[0]
        z.extractall("/tmp/pdd")
    if os.path.isdir(CODE):
        shutil.rmtree(CODE)
    os.rename(os.path.join("/tmp/pdd", top), CODE)
    print(f"code: {REPO}@{COMMIT}", flush=True)


def find_plantvillage():
    hits = glob.glob("/kaggle/input/**/Pepper__bell___healthy", recursive=True)
    if not hits:
        raise SystemExit("PlantVillage dataset not attached (no Pepper__bell___healthy folder under /kaggle/input)")
    return os.path.dirname(sorted(hits, key=len)[0])


def check_weights(env):
    script = r"""
import hashlib, json, os, timm
from huggingface_hub import hf_hub_download
from src.models_v2 import MODEL_SPECS
out = {}
for name, spec in MODEL_SPECS.items():
    model = timm.create_model(spec.weight_id, pretrained=True)
    repo = model.pretrained_cfg["hf_hub_id"]
    path = hf_hub_download(repo, "model.safetensors")
    out[name] = {"weight_id": spec.weight_id, "hf_hub_id": repo,
                 "file": "model.safetensors", "bytes": os.path.getsize(path),
                 "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
                 "timm": timm.__version__}
    print(name, out[name]["sha256"][:16], flush=True)
json.dump(out, open("/kaggle/working/weights_check.json", "w"), indent=2)
"""
    sh([sys.executable, "-c", script], env=env)


def restore_previous_runs():
    for record in glob.glob("/kaggle/input/**/runs/*/*/run_record.json", recursive=True):
        run_folder = os.path.dirname(record)
        kind, run_id = run_folder.split(os.sep)[-2:]
        target = os.path.join(WORK, "runs", kind, run_id)
        if not os.path.exists(target):
            shutil.copytree(run_folder, target)
            print(f"restored {kind}/{run_id} from an earlier version", flush=True)


def main():
    if not (len(COMMIT) == 40 and all(c in "0123456789abcdef" for c in COMMIT)):
        raise SystemExit("Set COMMIT to a full 40-character commit SHA")
    fetch_code()
    env = dict(os.environ, PDD_CODE_COMMIT=COMMIT, PDD_CODE_CLEAN="1",
               PDD_RUNS_DIR=os.path.join(WORK, "runs"), PYTHONUNBUFFERED="1")

    sh(["nvidia-smi"], env=env)
    pv_root = find_plantvillage()
    env["PDD_PLANTVILLAGE_ROOT"] = pv_root
    sh([sys.executable, "-m", "src.platform_data", "verify", "--dataset", "plantvillage",
        "--root", pv_root, "--report", os.path.join(WORK, "verify_plantvillage.json")], env=env)

    for name, var in (("plantdoc", "PDD_PLANTDOC_ROOT"), ("field_pv", "PDD_FIELD_PV_ROOT")):
        sh([sys.executable, "-m", "src.platform_data", "stage", "--dataset", name, "--out", EXTERNAL], env=env)
        env[var] = os.path.join(EXTERNAL, name)
        sh([sys.executable, "-m", "src.platform_data", "verify", "--dataset", name, "--root", env[var],
            "--report", os.path.join(WORK, f"verify_{name}.json")], env=env)

    if CHECK_WEIGHTS:
        check_weights(env)
    restore_previous_runs()
    for args in QUEUE:
        sh([sys.executable, "-m", "src.train_v2", *args], env=env)

    with open(os.path.join(WORK, "kaggle_session.json"), "w") as handle:
        json.dump({"commit": COMMIT, "queue": QUEUE, "plantvillage_root": pv_root}, handle, indent=2)
    print("done", flush=True)


if __name__ == "__main__":
    main()
