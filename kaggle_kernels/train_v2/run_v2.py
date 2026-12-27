"""
Kaggle entry script for protocol v2 (task 2.13). Thin on purpose: every step is
a command of the repository code at a stated commit.

1. Download the repository archive of COMMIT from GitHub (no local edits).
2. Find the attached PlantVillage dataset and verify every image by SHA-256
   against manifests/plantvillage/image_index.csv (task 2.04).
3. Download PlantDoc and Field-PV images from their pinned commits and verify
   them against the frozen manifests (skipped when no queued command needs them).
4. Optionally load all five pretrained weight sets and record each file's
   SHA-256 (task 2.02).
5. Copy any earlier run folders found in attached inputs, so unfinished runs
   resume and completed runs are skipped.
6. Run the lanes: each lane is a list of src.train_v2 commands run in order on
   its own GPU (Kaggle's "GPU T4 x2" gives two). Outputs go to
   /kaggle/working/runs and are saved with the notebook version.

Edit COMMIT and LANES, then push with:  kaggle kernels push -p kaggle_kernels/train_v2
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile

COMMIT = "7e5b2ab9cdf237c3ed4b097d2cb6ec3d41f72cb8"
REPO = "WilliamKyaww/Plant-Disease-Classification-CV"
CHECK_WEIGHTS = False  # done in smoke run S-K1 (results/v2/smoke/2026-12-09-kaggle-v1/)
# PlantDoc and Field-PV are staged only if a queued command evaluates them
# (needs_external); smoke runs pass --eval-sets pv_val so nothing external is touched.

# C3 (task 5.13; DEC-016): 4 models x seeds 41 to 43, 20 epochs, learning rates
# fixed by the check, the same code commit as the smoke run (version 9). One
# command per run, the slower model of each lane first, so the time budget
# below can stop a lane between runs. Evaluated on all four sets (runner
# default), so PlantDoc and Field-PV are staged. Two loader workers, as C2.
# Smoke run version 9 measured 295 to 324 s per epoch (C2: 298 to 307 s), so
# each lane needs about 10 hours; the budget keeps the session under 12.
_C3 = ["--condition", "C3", "--epochs", "20", "--num-workers", "2"]
LANES = [
    [["--models", "convnext_tiny", "--lr", "1e-4", "--seeds", s, *_C3] for s in ("41", "42", "43")]
    + [["--models", "resnet50", "--lr", "3e-4", "--seeds", s, *_C3] for s in ("41", "42", "43")],
    [["--models", "swin_tiny", "--lr", "1e-4", "--seeds", s, *_C3] for s in ("41", "42", "43")]
    + [["--models", "vit_small", "--lr", "3e-5", "--seeds", s, *_C3] for s in ("41", "42", "43")],
]
# Kaggle stops a session at 12 hours. A lane starts its next run only if that
# run should end within SESSION_BUDGET_H of the session start (set-up included).
SESSION_BUDGET_H = 11.0
FIRST_RUN_ESTIMATE_H = 1.9   # used until a run on the lane has finished
WORK = "/kaggle/working"
CODE = "/tmp/pdd/code"
EXTERNAL = "/tmp/pdd/external"
LEAF_AWARE = ("C2", "A-BR", "A-LR", "C3")   # need leaf masks and the frozen background set
EXTERNAL_SETS = ("plantdoc", "field_pv")


def needs_external(lanes) -> bool:
    """Whether any queued command evaluates PlantDoc or Field-PV (then they are staged).

    A command without --eval-sets uses the runner's default, which includes both
    (a learning-rate check defaults to PlantVillage validation only).
    """
    for lane in lanes:
        for cmd in lane:
            if "--eval-sets" in cmd:
                sets = {s.strip() for s in cmd[cmd.index("--eval-sets") + 1].split(",")}
            elif "--lr-check" in cmd:
                sets = {"pv_val"}
            else:
                return True
            if sets & set(EXTERNAL_SETS):
                return True
    return False


def needs_leaf_assets(lanes) -> bool:
    return any(cmd[cmd.index("--condition") + 1] in LEAF_AWARE
               for lane in lanes for cmd in lane if "--condition" in cmd)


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


def find_plantvillage(base="/kaggle/input"):
    # The leaf-mask dataset mirrors the class folders (with .png masks), so a
    # folder name alone is not enough: the PlantVillage folder holds .JPG photos.
    hits = [h for h in glob.glob(f"{base}/**/Pepper__bell___healthy", recursive=True)
            if glob.glob(os.path.join(h, "*.JPG")) or glob.glob(os.path.join(h, "*.jpg"))]
    if not hits:
        raise SystemExit("PlantVillage dataset not attached (no Pepper__bell___healthy folder with photos)")
    return os.path.dirname(sorted(hits, key=len)[0])


def find_dataset_file(name, must_contain, base="/kaggle/input"):
    """The folder of the attached file ``name`` whose path contains ``must_contain``."""
    hits = [h for h in glob.glob(f"{base}/**/{name}", recursive=True) if must_contain in h]
    return os.path.dirname(sorted(hits, key=len)[0]) if hits else None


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


def should_start(elapsed_s, durations_s, budget_s=SESSION_BUDGET_H * 3600,
                 first_estimate_s=FIRST_RUN_ESTIMATE_H * 3600):
    """Start the next command only if it should end within the session budget.

    The expected length is the longest command already finished on the lane,
    or a fixed estimate before any has finished. Kaggle stops a session at
    12 hours; a skipped command is simply run in a later session (completed
    runs are skipped there, unfinished ones resume).
    """
    expected = max(durations_s) if durations_s else first_estimate_s
    return elapsed_s + expected <= budget_s


def run_lane(index, commands, env, results, skipped, start_time):
    lane_env = dict(env, CUDA_VISIBLE_DEVICES=str(index))
    codes, durations = [], []
    for args in commands:
        cmd = [sys.executable, "-m", "src.train_v2", *args]
        if not should_start(time.time() - start_time, durations):
            print(f"[lane {index}] SKIPPED (session time budget): $", " ".join(cmd), flush=True)
            skipped.setdefault(index, []).append(args)
            continue
        print(f"[lane {index}] $", " ".join(cmd), flush=True)
        # Exit code 1 means a run diverged and was recorded as failed: part of the
        # learning-rate check, so the lane carries on. Other codes are problems.
        tick = time.time()
        codes.append(subprocess.run(cmd, cwd=CODE, env=lane_env).returncode)
        durations.append(time.time() - tick)
    results[index] = codes


def main():
    start_time = time.time()   # the session budget counts set-up time too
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

    external = needs_external(LANES)
    print(f"external test sets staged: {external}", flush=True)
    if external:
        for name, var in (("plantdoc", "PDD_PLANTDOC_ROOT"), ("field_pv", "PDD_FIELD_PV_ROOT")):
            sh([sys.executable, "-m", "src.platform_data", "stage", "--dataset", name, "--out", EXTERNAL], env=env)
            env[var] = os.path.join(EXTERNAL, name)
            sh([sys.executable, "-m", "src.platform_data", "verify", "--dataset", name, "--root", env[var],
                "--report", os.path.join(WORK, f"verify_{name}.json")], env=env)

    # Leaf masks and background photos (found by its manifest.csv), needed by C2,
    # the ablation conditions and C3. A missing manifest stops the session.
    mask_root = find_dataset_file("masks.csv", "leaf-masks")
    if mask_root:
        env["PDD_MASK_ROOT"] = mask_root
        sh([sys.executable, "-m", "src.leaf_masks", "verify", "--root", mask_root], env=env)
    background_root = find_dataset_file("manifest.csv", "backgrounds")
    if background_root:
        env["PDD_BACKGROUND_ROOT"] = background_root
        sh([sys.executable, "-m", "src.backgrounds", "verify", "--root", background_root], env=env)
    if needs_leaf_assets(LANES) and not (mask_root and background_root):
        raise SystemExit(f"Leaf-aware conditions need masks and backgrounds; found masks={mask_root}, "
                         f"backgrounds={background_root}")
    print(f"PlantVillage {pv_root}; masks {mask_root}; backgrounds {background_root}", flush=True)

    if CHECK_WEIGHTS:
        check_weights(env)
    restore_previous_runs()

    results, skipped = {}, {}
    threads = [threading.Thread(target=run_lane, args=(i, lane, env, results, skipped, start_time))
               for i, lane in enumerate(LANES)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    with open(os.path.join(WORK, "kaggle_session.json"), "w") as handle:
        json.dump({"commit": COMMIT, "lanes": LANES, "exit_codes": results,
                   "skipped_for_time_budget": skipped, "session_budget_hours": SESSION_BUDGET_H,
                   "session_seconds": round(time.time() - start_time),
                   "plantvillage_root": pv_root}, handle, indent=2)
    if skipped:
        print(f"commands skipped for the time budget (run them in a later session): {skipped}", flush=True)
    bad = {i: c for i, codes in results.items() for c in codes if c not in (0, 1)}
    if bad:
        raise SystemExit(f"lane errors: {bad}")
    print("done", flush=True)


if __name__ == "__main__":
    main()
