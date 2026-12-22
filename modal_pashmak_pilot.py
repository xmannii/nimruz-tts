"""Bounded one-off Pashmak 2.5 pilot. Run prepare before the detached train function."""
import os
import time
from pathlib import Path

import modal

app = modal.App("pashmak25-clean-full-pilot")
cache = modal.Volume.from_name("pashmak25-pilot-cache", create_if_missing=True)
secret = modal.Secret.from_name("huggingface-secret")
root = Path("/pilot")
out = "xmanii/pashmak-25-ckpts"
prefix = "pilot_full_modal"
dataset = "xmanii/nimruz-caramel2-latents"
sidecar = "phonemes_pashmak25_g2pv3.jsonl"
initial = "checkpoints/ckpt_step_010444.safetensors"
image = (
    modal.Image.from_registry("python:3.11-slim-bookworm")
    .apt_install("libgomp1")
    .uv_pip_install("torch==2.7.1", "bitsandbytes==0.46.1", "numpy==2.2.6",
                    "huggingface_hub==0.36.2", "tokenizers==0.22.2", "transformers==4.57.6",
                    "scipy==1.16.3", "safetensors==0.6.2")
    .apt_install("build-essential")
    .env({"HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DOWNLOAD_TIMEOUT": "60",
          "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2"})
)
for package, modules in {
    "train": ["__init__", "dataset", "train_caramel"],
    "nimruz_tts": ["__init__", "model_torch", "lora", "textnorm", "fa_pronunciation", "g2p_negara"],
    "data": ["__init__", "phonemize_manifests"],
}.items():
    for mod in modules:
        rel = f"{package}/{mod}.py"
        image = image.add_local_file(rel, "/root/" + rel)

resources = dict(image=image, secrets=[secret], volumes={"/pilot": cache},
                 max_containers=1, retries=0, scaledown_window=2)


def verify(*, continuing=False):
    from huggingface_hub import HfApi
    keys = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_API_TOKEN")
    os.environ["HF_TOKEN"] = next(os.environ[k] for k in keys if os.getenv(k))
    api = HfApi()
    info = api.model_info(out)
    if not info.private or not api.dataset_info(dataset).private:
        raise RuntimeError("Storage must be private")
    existing = {s.rfilename for s in info.siblings if s.rfilename.startswith(prefix + "/")}
    allowed = {f"{prefix}/ckpt_step_{step:06d}.{ext}" for step in (250, 500, 1000)
               for ext in ("json", "safetensors")} if continuing else set()
    if existing != allowed:
        raise RuntimeError("An existing pilot is protected from overwrite")
    role = api.whoami()["auth"]["accessToken"]["role"]
    if role == "read":
        raise RuntimeError("Read-only Hub credentials")
    print("Private Hub verified, token role:", role, flush=True)


@app.function(**resources, cpu=2, memory=12288, timeout=540)
def prepare():
    from huggingface_hub import snapshot_download
    from train.dataset import CaramelLatentDataset
    from train.train_caramel import cosine_lr
    from safetensors import safe_open
    verify()
    for repo, rev, dest, patterns in [
        ("naklecha/caramel-2", "c9d3330b16626cbbf49339387c67386326aed792", "weights",
         ["config.json", "tokenizer.json", "model.safetensors"]),
        ("xmanii/pashmak-2-r4-overnight", "83625a69e0ec42d8bc4525d0cb68871cc5b477a0", "initial", [initial]),
        (dataset, "a33a89d6a223520de2179ca759d7976e8058932e", "data",
         ["shard_*.pt", "silence_patch.pt", sidecar]),
    ]:
        snapshot_download(repo, repo_type="dataset" if repo == dataset else "model",
                          local_dir=root / dest, revision=rev, allow_patterns=patterns, max_workers=6)
        print("Prepared", repo, rev, flush=True)
    with safe_open(root / "initial" / initial, framework="pt") as f:
        assert sum(".lora_A" in k for k in f.keys()) == 112
    ds = CaramelLatentDataset(data_dir=root / "data", tokenizer_path=root / "weights/tokenizer.json",
        text_mode="phoneme", phoneme_map_path=root / "data" / sidecar, validation_per_source=32,
        min_hnr=0.70, coverage=True, schedule_size=128000)
    print("Clean training count", len(ds.items), "validation", len(ds.validation_samples),
          "LR at 1000", cosine_lr(999, 100, 8000, 1e-5, 2e-6), flush=True)
    assert 74000 <= len(ds.items) <= 77000
    (root / "prepared").write_text("clean-v1")
    cache.commit()
    return len(ds.items)


# 1520 s x (L40S + 2 cores + 16 GiB) at launch rates is about $0.94.
# Reserve the last 150 s for validation and private Hub checkpoint transfer.
@app.function(**resources, gpu="L40S", cpu=(2, 2), memory=(16384, 16384), timeout=1520)
def train():
    return run_pilot(continuing=False)


# ~$0.59 at the quoted compute rates. Allow 75 seconds for the last save.
@app.function(**resources, gpu="L40S", cpu=(2, 2), memory=(16384, 16384), timeout=965)
def extend_to_1800():
    return run_pilot(continuing=True)


def run_pilot(*, continuing):
    start = time.monotonic()
    import sys
    import torch
    from train.train_caramel import main
    if (root / "prepared").read_text() != "clean-v1":
        raise RuntimeError("Run CPU preparation before training")
    verify(continuing=continuing)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected BF16 CUDA")
    print("Pilot device", torch.cuda.get_device_name(0), flush=True)
    # Protect against an unplanned replay after a worker interruption.
    marker_name = "started-1800" if continuing else "started-build-essential"
    with (root / marker_name).open("x") as marker:
        marker.write(str(time.time()))
    cache.commit()
    data_dir = root / "data"
    output_dir = root / ("out_1800" if continuing else "out")
    init = ["--init-from", str(root / "initial" / initial)]
    if continuing:
        import hashlib
        import json
        import shutil
        from concurrent.futures import ThreadPoolExecutor

        checkpoint = root / "out/ckpt_step_001000.safetensors"
        meta = json.loads(checkpoint.with_suffix(".json").read_text())
        if meta["step"] != 1000 or not meta["full_model"] or meta["text_mode"] != "phoneme":
            raise RuntimeError("Unexpected continuation checkpoint")
        with checkpoint.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != "3b2edddf2dff278ab31876d9774d3671bc063ec7df38b9c1fe21ec4ec3b723df":
            raise RuntimeError("Cached weights differ from the verified private Hub checkpoint")
        init = ["--resume", str(checkpoint)]
        # Concurrent sequential reads avoid many small random reads over the volume.
        local = Path("/tmp/clean_latents")
        local.mkdir(exist_ok=True)
        files = sorted(data_dir.glob("shard_*.pt"))
        if len(files) != 258:
            raise RuntimeError("Unexpected clean corpus shard count")
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda p: shutil.copyfile(p, local / p.name),
                          files + [data_dir / sidecar, data_dir / "silence_patch.pt"]))
        data_dir = local
        print("Verified step 1000 SHA-256. Continuing schedule with fresh AdamW8bit state.", flush=True)
    sys.argv = [
        "train.train_caramel", "--weights-dir", str(root / "weights"),
        "--data-dir", str(data_dir), "--out-dir", str(output_dir),
        "--precision", "bf16", "--full-model", "--text-mode", "phoneme",
        "--phoneme-map", str(data_dir / sidecar), "--coverage", "--min-hnr", "0.70",
        "--validation-per-source", "32", *init,
        "--batch-size", "4", "--grad-accum", "4", "--health-steps", "100",
        "--schedule-steps", "8000", "--max-steps", "1800" if continuing else "1000", "--warmup-steps", "100",
        "--lr", "1e-5", "--base-lm-lr", "5e-6", "--acoustic-lr", "1e-5",
        "--feat-enc-lr", "5e-6", "--min-lr", "2e-6", "--embed-lr-mult", "1.0",
        "--grad-checkpoint", "--use-8bit-adam", "--first-save", "1250" if continuing else "250",
        "--save-every", "1500" if continuing else "500",
        "--deadline", str(start + (890 if continuing else 1370)), "--push-to-hub", out, "--hub-prefix", prefix,
        "--run-id", "pashmak25-l40s-clean-v1", "--log-every", "25",
    ]
    try:
        main()
    finally:
        cache.commit()
    return sorted(p.name for p in output_dir.glob("*.json"))
