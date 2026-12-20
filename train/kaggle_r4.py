"""Private dual-T4 Pashmak-2 experiment. Run from the portable notebook."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

SOURCES = ("mana", "neyshekar", "nava_yt", "replay")
HOURS = 11.25
DATA = "xmanii/nimruz-caramel2-latents"
REPO = "xmanii/pashmak-2-r4-overnight"
LABELS = "phonemes_negara_v71_r4.jsonl"
STEPS = 20000


def latest(files):
    pairs = [(int(m[1]), f) for f in files
             if (m := re.fullmatch(r"checkpoints/ckpt_step_(\d+)\.safetensors", f))
             and f.replace(".safetensors", ".json") in files]
    return max(pairs, default=(0, None))


def training_args(root, run_id, resume, remaining):
    args = [sys.executable, "-u", "-m", "torch.distributed.run", "--master-addr=127.0.0.1", "--master-port=29768", "--nproc_per_node=2",
            "-m", "train.train_caramel", "--weights-dir", str(root / "caramel"),
            "--data-dir", str(root / "data"), "--out-dir", str(root / "checkpoints"),
            "--precision", "fp16", "--full-base-lm", "--embed-lr-mult", "2",
            "--text-mode", "phoneme", "--phoneme-map", str(root / "data" / LABELS),
            "--grad-checkpoint", "--use-8bit-adam", "--require-full-mix",
            "--batch-size", "1", "--grad-accum", "8", "--warmup-steps", "200",
            "--lr", "6e-5", "--min-lr", "6e-6", "--health-steps", "20",
            "--max-steps", str(STEPS), "--max-hours", str(remaining), "--save-every", "500",
            "--coverage", "--validation-per-source", "32", "--first-save", "100",
            "--deadline", str(time.monotonic() + remaining * 3600),
            "--run-id", run_id, "--push-to-hub", REPO]
    if resume:
        args.extend(["--resume", str(resume)])
    return args


def inventory(folder, names):
    """Require unique IDs, contiguous indices and all files from a single revision."""
    expected = set()
    all_ids = set()
    indices = {}
    for source in SOURCES:
        hours = 0.0
        count = 0
        with (folder / f"manifest_{source}.jsonl").open() as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                cid, shard = row["id"], row["shard"]
                if (cid in all_ids or row["source"] != ("caramel2_replay" if source == "replay" else source)
                        or not re.fullmatch(rf"shard_{source}_\d+\.pt", shard) or shard not in names):
                    raise RuntimeError(f"Unexpected or incomplete manifest entry {cid} in {shard}")
                all_ids.add(cid)
                indices.setdefault(shard, []).append(row["idx"])
                count += 1
                hours += row["dur"] / 3600
                if source != "replay":
                    expected.add(cid)
        if count < 100 or (source == "replay" and count != 800):
            raise RuntimeError(f"Incomplete {source} manifest")
        print(f"[data] {source}: {count} clips, {hours:.2f} h", flush=True)
    if any(sorted(v) != list(range(len(v))) for v in indices.values()):
        raise RuntimeError("Invalid shard indices")
    return expected, sorted(indices)


def prepare_labels(root, api, files, revision, expected):
    from huggingface_hub import hf_hub_download
    out = root / "data" / LABELS
    key = f"preprocessing/{revision}/{LABELS}"
    if key in files:
        cached = hf_hub_download(REPO, key, local_dir=root / "cached")
        out.write_bytes(Path(cached).read_bytes())
    else:
        # Separate processes free all decoder memory before DDP starts.
        workers = []
        folders = [root / f"prep{i}" for i in range(2)]
        for folder in folders:
            folder.mkdir(exist_ok=True)
        for source in SOURCES[:-1]:
            name = f"manifest_{source}.jsonl"
            lines = (root / "data" / name).read_text().splitlines()
            for rank, folder in enumerate(folders):
                (folder / name).write_text("\n".join(lines[rank::2]) + "\n")
        for rank, folder in enumerate(folders):
            print(f"[R4] GPU {rank} converting half the transcripts", flush=True)
            workers.append(subprocess.Popen([
                sys.executable, "-u", "-m", "data.phonemize_manifests",
                "--data-dir", str(folder), "--negara-dir", str(root / "negara"),
                "--device", f"cuda:{rank}", "--batch-size", "64", "--quarantine-fraction", "0.01"]))
        codes = [worker.wait() for worker in workers]
        if any(codes):
            raise RuntimeError(f"R4 conversion failed on one or both devices: {codes}")
        with out.open("wb") as f:
            for rank in range(2):
                f.write((root / f"prep{rank}" / LABELS).read_bytes())
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    excluded = sum(bool(row.get("exclude")) for row in rows)
    if (len(rows) != len(expected) or {r["id"] for r in rows} != expected
            or excluded > len(expected) * 0.01 or any(not r.get("text_hash") for r in rows)):
        raise RuntimeError("Unexpected R4 label count, missing hashes or excessive quarantine")
    print(f"[R4] {len(rows)-excluded} Persian labels, {excluded} excluded, 800 English replay", flush=True)
    if key not in files:
        if not api.model_info(REPO).private:
            raise RuntimeError("Private model repository required")
        api.upload_file(repo_id=REPO, path_or_fileobj=str(out), path_in_repo=key)
    return hashlib.sha256(out.read_bytes()).hexdigest()


def main():
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    root = Path.cwd()
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(REPO, repo_type="model", private=True, exist_ok=True)
    info = api.model_info(REPO)
    if not info.private:
        raise RuntimeError("Refusing to use a public repository")
    files = {f.rfilename for f in info.siblings}
    step, rel = latest(files)
    if step == STEPS:
        print(f"Run already complete at {step}. No new training started.")
        return
    if step > STEPS or (not rel and any(f.startswith("checkpoints/") for f in files)):
        raise RuntimeError("Unexpected or incomplete checkpoints. Refusing to overwrite.")
    if "snapshot.json" in files:
        snapshot = json.loads(Path(hf_hub_download(REPO, "snapshot.json")).read_text())
    else:
        if rel:
            raise RuntimeError("Missing original snapshot for resume")
        snapshot = {"data": api.dataset_info(DATA).sha,
                    "base": api.model_info("naklecha/caramel-2").sha,
                    "negara": api.model_info("Reza2kn/negara-g2p-clean-v7.1").sha}
    revision = snapshot["data"]
    print(f"[data] Using immutable dataset revision {revision}", flush=True)
    names = set(api.list_repo_files(DATA, revision=revision, repo_type="dataset"))
    manifest_files = [f"manifest_{s}.jsonl" for s in SOURCES]
    snapshot_download(DATA, repo_type="dataset", revision=revision, local_dir=root / "data",
                      allow_patterns=manifest_files)
    expected, shards = inventory(root / "data", names)
    if "snapshot.json" not in files:
        api.upload_file(repo_id=REPO, path_in_repo="snapshot.json",
                        path_or_fileobj=json.dumps(snapshot).encode())
    snapshot_download("naklecha/caramel-2", revision=snapshot["base"], local_dir=root / "caramel",
                      allow_patterns=["model.safetensors", "tokenizer.json", "config.json"])
    snapshot_download("Reza2kn/negara-g2p-clean-v7.1", revision=snapshot["negara"], local_dir=root / "negara",
                      allow_patterns=["*.json", "model.safetensors"])
    snapshot_download(DATA, repo_type="dataset", revision=revision, local_dir=root / "data",
                      allow_patterns=shards + ["silence_patch.pt"])
    if {p.name for p in (root / "data").glob("shard_*.pt")} != set(shards) or not (root / "data/silence_patch.pt").exists():
        raise RuntimeError("Incomplete pinned dataset")
    digest = prepare_labels(root, api, files, revision, expected)
    run_id = f"pashmak2-r4-night-{revision}-{snapshot['base']}-{digest}"
    resume = None
    if rel:
        metadata = hf_hub_download(REPO, rel.replace(".safetensors", ".json"), local_dir=root / "resume")
        state = json.loads(Path(metadata).read_text())
        if (state.get("step") != step or state.get("run_id") != run_id or not state.get("full_base_lm")
                or state.get("text_mode") != "phoneme" or state.get("max_steps") != STEPS):
            raise RuntimeError("Incompatible checkpoint or changed input revision")
        resume = hf_hub_download(REPO, rel, local_dir=root / "resume")
    remaining = HOURS - (time.monotonic() - float(os.environ["PASHMAK_START"])) / 3600
    if remaining < 0.25:
        raise RuntimeError("Preprocessing complete. Rerun to train using cached labels.")
    print(f"Launching from step {step}. Remaining training budget {remaining:.2f} hours.", flush=True)
    subprocess.run(training_args(root, run_id, resume, remaining), check=True)
    final, last = latest(set(api.list_repo_files(REPO)))
    if final <= step:
        raise RuntimeError("No new complete checkpoint found")
    summary = json.loads(Path(hf_hub_download(REPO, last.replace(".safetensors", ".json"))).read_text())
    print(f"[morning] latest step {final}, lowest validation loss at step {summary['best_step']} "
          f"({summary['best_validation_loss']:.6f}). Private repo {REPO}", flush=True)


if __name__ == "__main__":
    main()
