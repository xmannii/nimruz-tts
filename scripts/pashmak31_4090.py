"""Pashmak 3.1 single-GPU runbook. Default action prints a plan without network or CUDA."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
BASE = "naklecha/caramel-2"
BASE_REV = "c9d3330b16626cbbf49339387c67386326aed792"
R4 = "xmanii/pashmak-2-r4-overnight"
R4_REV = "a71a8ad7ea82c958c3d30fdfecc8d04d8fdff3fa"
R4_STEM = "checkpoints/ckpt_step_010444"
R4_SHA = "39e656741c22bb05e88014aaac9e7de368113fc4e2698bef890879704f65d833"
DATA = "xmanii/nimruz-caramel2-latents"
REV = "e361559978625c5b7ea37b24f587876ba8a57414"
REPO = "xmanii/pashmak-3-ckpts"
PHONES = "phonemes_pashmak3_g2pv3_v2.jsonl"
ALLOW = "allowlist_neyshekar_v1.jsonl"
VAL = "validation_frozen.jsonl"
HASHES = {
    PHONES: "9322d091934f2afc2a97a4beb19c88b21e72d77a3638a970e5c6c3cece5b5e7f",
    ALLOW: "e01bde0bb7ccd69a0788ed7aeacf4259323b98fb578cfc2d3e0955585014ee53",
    VAL: "4a8c96200532c994e96553ca6ad18ea466bc5edd8c9d444fcdee11d86270d0a0",
}
STAGES = {
    1: dict(name="stability", saves=[250, 500, 1000, 2000, 3000, 4000, 5000, 6000, 6500],
            warmup=100, peak="3e-6", acoustic="1e-6", floor="6e-7", history="0", hours=4.5),
    2: dict(name="continuation", saves=[250, 500, 1000],
            warmup=50, peak="1e-6", acoustic="3e-7", floor="2e-7", history="0.04", hours=1.0),
}
SOURCES = [
    "scripts/pashmak31_4090.py", "scripts/pashmak31_requirements.txt",
    "docs/PASHMAK_31_POD.md", "data/__init__.py", "data/phonemize_manifests.py",
    *[f"train/{s}.py" for s in ("__init__", "train_caramel", "dataset", "verified_pairs", "export_mlx")],
    *[f"nimruz_tts/{s}.py" for s in ("__init__", "model_torch", "pashmak3", "lora", "textnorm",
                                    "fa_pronunciation", "ezafe_head", "g2p_negara")],
]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path, blob=False):
    h = hashlib.sha1() if blob else hashlib.sha256()
    if blob:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        for name in SOURCES:
            src = ROOT / name
            require(src.is_file() and not src.is_symlink(), f"Missing regular file {name}")
            tar.add(src, arcname=name, recursive=False)
    print(digest(path), path)


def prefix(phase):
    return f"pashmak31_{STAGES[phase]['name']}_v1"


def parent_stem(step):
    return f"{prefix(1)}/ckpt_step_{step:06d}"


def run_id(phase):
    return prefix(phase).replace("_", "-")


def command(args):
    phase, work = args.phase, args.work
    s = STAGES[phase]
    data = work / REV
    out = work / prefix(phase)
    steps = s["saves"][-1]
    cmd = [
        sys.executable, "-u", "-m", "train.train_caramel", "--weights-dir", work / "merged",
        "--data-dir", data, "--out-dir", out, "--precision", "bf16", "--full-model",
        "--freeze-feat-encoder", "--text-mode", "phoneme", "--phoneme-map", data / PHONES,
        "--allowlist", data / ALLOW, "--frozen-val", data / VAL, "--coverage", "--require-full-mix",
        "--min-hnr", "0.70", "--max-speaker-share", "0.30", "--max-total-len", 640,
        "--continuation-prob", s["history"], "--max-prev-patches", 64, "--max-adjacent-gap-sec", 2.5,
        "--batch-size", 2, "--grad-accum", 8, "--health-steps", 20, "--seed", 42,
        "--run-id", run_id(phase), "--max-steps", steps, "--schedule-steps", steps,
        "--warmup-steps", s["warmup"], "--lr", s["peak"], "--base-lm-lr", s["peak"],
        "--acoustic-lr", s["acoustic"], "--min-lr", s["floor"], "--embed-lr-mult", 1,
        "--grad-checkpoint", "--use-8bit-adam", "--save-steps", *s["saves"],
        "--max-hours", s["hours"], "--push-to-hub", REPO, "--hub-prefix", prefix(phase),
        "--verify-hub", "--stop-file", out / "STOP", "--run-manifest", out / "recipe.json",
    ]
    if phase == 2:
        cmd += ["--init-from", work / "parent" / (parent_stem(args.parent_step) + ".safetensors"),
                "--verified-pairs", args.pairs, "--continuation-sources", "mana,yodas2_sidon,nava_yt"]
    return list(map(str, cmd))


def private_usage(api):
    from concurrent.futures import ThreadPoolExecutor
    def size(repo):
        info = api.repo_info(repo[1], repo_type=repo[0])
        require(info.private, "Private inventory changed")
        return info.usedStorage
    repos = [(kind, item.id) for kind, listing in
             (("model", api.list_models), ("dataset", api.list_datasets), ("space", api.list_spaces))
             for item in listing(author="xmanii") if item.private and item.id.startswith("xmanii/")]
    require({DATA, REPO, R4} <= {i for _, i in repos}, "Incomplete private repository visibility")
    with ThreadPoolExecutor(4) as pool:
        return sum(pool.map(size, repos))


def check_hub(api, args):
    user = api.whoami()
    require(user["name"] == "xmanii", "Expected xmanii Hub account")
    auth = user.get("auth", {}) or {}
    role = (auth.get("accessToken") or {}).get("role")
    auth_type = auth.get("type")
    if args.action == "run":
        require(role in ("write", "fineGrained") or auth_type == "oauth",
                "A write-capable HF_TOKEN (write/fineGrained/oauth) is required")
    output = api.model_info(REPO)
    require(output.private, "Private checkpoint destination required")
    require(not any(f.rfilename.startswith(prefix(args.phase) + "/") for f in output.siblings),
            "Run prefix is occupied. Refusing to overwrite an earlier run.")
    used = private_usage(api)
    saves = sum(len(s["saves"]) for p, s in STAGES.items() if p >= args.phase)
    # Include the other phase and a margin for private uploads outside this run.
    reserve = saves * 1_800_000_000 + 3_000_000_000
    print(f"Visible private usage {used/1e9:.2f} GB. Reserving {reserve/1e9:.2f} GB against 100 GB.")
    require(used + reserve <= 100_000_000_000, "Insufficient private storage for remaining phases")
    base = api.model_info(BASE, revision=BASE_REV, files_metadata=True)
    r4 = api.model_info(R4, revision=R4_REV, files_metadata=True)
    dataset = api.dataset_info(DATA, revision=REV, files_metadata=True)
    require((base.sha, r4.sha, dataset.sha) == (BASE_REV, R4_REV, REV)
            and r4.private and dataset.private, "Private input or revision mismatch")
    files = {f.rfilename: f for f in dataset.siblings}
    shards = {n for n in files if re.fullmatch(r"shard_[^/]+\.pt", n)}
    require(len(shards) == 308 and HASHES.keys() <= files.keys() and "silence_patch.pt" in files,
            "Expected 308 shards, sidecars and silence patch")
    for name, expected in HASHES.items():
        if files[name].lfs:
            require(files[name].lfs.sha256 == expected, f"Wrong sidecar {name}")
    r4_files = {f.rfilename: f for f in r4.siblings}
    require(r4_files[R4_STEM + ".safetensors"].lfs.sha256 == R4_SHA, "Wrong R4 parent")
    sources = [
        (BASE, base, ["model.safetensors", "tokenizer.json", "config.json", "LICENSE", "NOTICE"], "base"),
        (R4, r4, [R4_STEM + ext for ext in (".json", ".safetensors")], "r4"),
        (DATA, dataset, sorted(shards | set(HASHES) | {"silence_patch.pt"}), REV),
    ]
    if args.phase == 2:
        parent = api.model_info(REPO, revision=args.parent_rev, files_metadata=True)
        stem = parent_stem(args.parent_step)
        by_name = {f.rfilename: f for f in parent.siblings}
        require(parent.private and parent.sha == args.parent_rev and stem + ".json" in by_name
                and by_name[stem + ".safetensors"].lfs.sha256 == args.parent_sha,
                "Missing or mismatched selected parent")
        sources.append((REPO, parent, [stem + ".json", stem + ".safetensors"], "parent"))
    print(f"Verified pinned inputs, 308 shards and empty private {prefix(args.phase)}/")
    return sources


def fetch(sources, work):
    from huggingface_hub import snapshot_download
    for repo, info, names, folder in sources:
        dest = work / folder
        snapshot_download(repo, repo_type="dataset" if repo == DATA else "model",
                          revision=info.sha, local_dir=dest, allow_patterns=names, token=True, max_workers=4)
        index = {f.rfilename: f for f in info.siblings}
        for name in names:
            f = index[name]
            path = dest / name
            expected = f.lfs.sha256 if f.lfs else f.blob_id
            require(path.stat().st_size == f.size and digest(path, not f.lfs) == expected,
                    f"Corrupt or stale input {name}")
        if repo == DATA:
            require(len(list(dest.glob("shard_*.pt"))) == 308, "Extra local shards")
            for name, sha in HASHES.items():
                require(digest(dest / name) == sha, f"Local sidecar mismatch {name}")
        print(f"Verified {len(names)} files from {repo}")


def validate_parent(meta, step):
    recipe = meta.get("run_manifest") or {}
    require(meta.get("step") == step and meta.get("run_id") == run_id(1)
            and meta.get("full_model") is True and meta.get("freeze_feat_encoder") is True
            and meta.get("continuation_prob") == 0 and meta.get("text_mode") == "phoneme"
            and recipe.get("recipe") == "pashmak31" and recipe.get("phase") == 1
            and recipe.get("base_revision") == BASE_REV and recipe.get("r4_sha256") == R4_SHA
            and recipe.get("data_revision") == REV and recipe.get("sidecars") == HASHES,
            "Selected checkpoint is not a compatible Phase 1 model")


def check_gpu(work):
    import torch
    import bitsandbytes
    import tokenizers
    import transformers
    import huggingface_hub
    require(sys.version_info >= (3, 11) and tokenizers.__version__ == "0.22.2"
            and transformers.__version__ == "4.57.6" and huggingface_hub.__version__ == "0.36.2",
            "Install scripts/pashmak31_requirements.txt on the pod")
    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "Expose one BF16 GPU")
    gpu = torch.cuda.get_device_properties(0)
    require("4090" in gpu.name and gpu.total_memory >= 23 * 2**30, "Expected a full 24 GB RTX 4090")
    require("RANK" not in os.environ and int(os.getenv("WORLD_SIZE", "1")) == 1, "Launch without torchrun")
    work.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(work).free >= 24_000_000_000, "Need 24 GB free for downloads, merge and saves")
    print(gpu.name, torch.__version__, bitsandbytes.__version__)


def launch(args, sources):
    work = args.work
    out = work / prefix(args.phase)
    require(not out.exists() or not any(out.iterdir()), f"Use an empty output directory: {out}")
    fetch(sources, work)
    manifest = dict(recipe="pashmak31", phase=args.phase, settings=STAGES[args.phase],
                    base_revision=BASE_REV, r4_revision=R4_REV, r4_sha256=R4_SHA,
                    data_revision=REV, sidecars=HASHES,
                    sources={k: digest(ROOT / k) for k in SOURCES if k.endswith(".py")})
    if args.phase == 2:
        parent = work / "parent" / (parent_stem(args.parent_step) + ".json")
        validate_parent(json.loads(parent.read_text()), args.parent_step)
        manifest.update(parent_step=args.parent_step, parent_revision=args.parent_rev,
                        parent_sha256=args.parent_sha, pairs_sha256=digest(args.pairs))
    r4 = work / "r4" / (R4_STEM + ".safetensors")
    require(digest(r4) == R4_SHA, "Invalid R4 weights")
    merged = subprocess.run([sys.executable, "-u", "-m", "train.export_mlx",
                             "--weights-dir", work / "base", "--checkpoints", str(r4) + ":1.0",
                             "--out-dir", work / "merged"], cwd=ROOT, text=True, stdout=subprocess.PIPE,
                            check=True)
    print(merged.stdout)
    require("Loaded 367 trainable tensors" in merged.stdout and "merged 112 LoRA layers" in merged.stdout,
            "Unexpected R4 merge")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "recipe.json").open("x") as f:
        json.dump(manifest, f, indent=2)
    print(f"Graceful stop file: {out / 'STOP'}", flush=True)
    subprocess.run(command(args), cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "check", "run", "package"], nargs="?", default="plan")
    parser.add_argument("--phase", type=int, choices=[1, 2], default=1)
    parser.add_argument("--work", type=Path, default=Path("/workspace/p31"))
    parser.add_argument("--parent-step", type=int)
    parser.add_argument("--parent-rev")
    parser.add_argument("--parent-sha")
    parser.add_argument("--pairs", type=Path)
    args = parser.parse_args()
    if args.action == "package":
        return package(ROOT / "outputs/pashmak31_4090/runner.tar.gz")
    args.work = args.work.resolve()
    if args.phase == 2:
        if not (args.parent_step and 20 <= args.parent_step <= 6500
                and re.fullmatch("[0-9a-f]{40}", args.parent_rev or "")
                and re.fullmatch("[0-9a-f]{64}", args.parent_sha or "")
                and args.pairs and args.pairs.is_file() and args.pairs.stat().st_size):
            parser.error("Phase 2 needs the selected --parent-step, --parent-rev, --parent-sha and private --pairs JSONL")
        args.pairs = args.pairs.resolve()
    elif any(v is not None for v in (args.pairs, args.parent_step, args.parent_rev, args.parent_sha)):
        parser.error("Parent and pair options are only for Phase 2")
    print(f"Phase {args.phase} | {STAGES[args.phase]} | {args.action}", flush=True)
    if args.action == "plan":
        print(shlex.join(command(args)))
        return
    if args.action == "run":
        require(os.getenv("HF_TOKEN"), "Set HF_TOKEN using a pod secret")
        check_gpu(args.work)
    from huggingface_hub import HfApi
    sources = check_hub(HfApi(token=True), args)
    if args.action == "run":
        launch(args, sources)


if __name__ == "__main__":
    main()
