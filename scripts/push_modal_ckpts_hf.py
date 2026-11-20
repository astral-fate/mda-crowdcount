"""Copy the fine-tuned Chronos-2 checkpoints that exist ONLY on the Modal volume `mda-chronos-io` (workspace of profile
pg-cu) to the private HF repo, one checkpoint at a time through a local staging folder (deleted after each upload).
Only `<run>/<fold>/final` is copied: `finetuned-ckpt` holds the same weights (modal_app/chronos_ft.py saves the fitted
model twice). Also copies the small `mda-deep-impute` volume. Resumable: paths already in the repo are skipped.
Token: HF_WRITE_TOKEN in the command's environment only (never saved).
  HF_WRITE_TOKEN=... MODAL_PROFILE=pg-cu python scripts/push_modal_ckpts_hf.py
"""
import os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "FatimahEmadEldin/mda-crowdcount-weights"
STAGE = ROOT / "data" / "cache" / "_stage_ckpt"
PRIORITY = ["ft_mixup_s1", "ft_mixup_s2", "ft_mixup_s3", "ft_mixup"]  # production fine-tuned Chronos forecaster members


def vget(vol, remote, local):
    local.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "-m", "modal", "volume", "get", vol, remote, str(local), "--force"],
                       capture_output=True, text=True, env={**os.environ, "PYTHONWARNINGS": "ignore"})
    if r.returncode != 0:
        raise RuntimeError(f"modal volume get {vol} {remote} failed: {r.stderr[-300:]}")


def main():
    import modal
    from huggingface_hub import HfApi
    tok = os.environ.pop("HF_WRITE_TOKEN", None)
    os.environ.pop("HF_TOKEN", None)
    assert tok, "set HF_WRITE_TOKEN for this command"
    api = HfApi(token=tok)
    have = set(api.list_repo_files(REPO))
    vol = modal.Volume.from_name("mda-chronos-io")
    finals = sorted({e.path.rsplit("/final", 1)[0] for e in vol.listdir("ckpt", recursive=True) if e.path.endswith("/final")})
    finals.sort(key=lambda p: (p.split("/")[1] not in PRIORITY, PRIORITY.index(p.split("/")[1]) if p.split("/")[1] in PRIORITY else 0, p))
    print(len(finals), "final checkpoints on the volume", flush=True)
    t0 = time.time()
    for i, run_fold in enumerate(finals, 1):
        dest = "chronos2_ft/" + run_fold.split("ckpt/", 1)[1]           # chronos2_ft/<run>/<fold>/
        if any(f.startswith(dest + "/") and f.endswith(".safetensors") for f in have):
            print(f"[{i}/{len(finals)}] skip (already on HF) {dest}", flush=True)
            continue
        shutil.rmtree(STAGE, ignore_errors=True)
        vget("mda-chronos-io", f"{run_fold}/final", STAGE)
        files = [p for p in STAGE.rglob("*") if p.is_file()]
        src = next(p.parent for p in files if p.suffix == ".safetensors")   # model.safetensors or LoRA adapter_model
        api.upload_folder(folder_path=str(src), path_in_repo=dest, repo_id=REPO, commit_message=f"chronos2 ckpt {dest}")
        print(f"[{i}/{len(finals)}] uploaded {dest} ({sum(p.stat().st_size for p in files) / 2**30:.2f} GB, "
              f"{time.time() - t0:.0f}s)", flush=True)
    shutil.rmtree(STAGE, ignore_errors=True)
    if not any(f.startswith("deep_impute/") for f in have):
        vget("mda-deep-impute", "/", STAGE)
        api.upload_folder(folder_path=str(STAGE), path_in_repo="deep_impute", repo_id=REPO, commit_message="deep impute volume")
        shutil.rmtree(STAGE, ignore_errors=True)
        print("uploaded deep_impute", flush=True)
    files = api.list_repo_files(REPO)
    n = len({f.rsplit("/", 1)[0] for f in files if f.startswith("chronos2_ft/") and f.endswith(".safetensors")})
    print(f"DONE: {n}/{len(finals)} Chronos-2 checkpoints on HF; repo has {len(files)} files", flush=True)


if __name__ == "__main__":
    main()
