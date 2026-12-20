"""Build a portable Kaggle notebook from the current extraction sources."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def cell(name, source, kind="code"):
    c = dict(cell_type=kind, id=name, metadata={}, source=source.strip().splitlines(keepends=True))
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    cells.append(c)


cell("start", """
# Pashmak · Expand Persian audio
Use a **private** Kaggle session, one GPU, Internet on and a write-capable `HF_TOKEN` secret.
Run all. Run only one copy at a time. This notebook contains the extractor, so no Git checkout is needed.
It resumes Neyshekar, then extracts timed YODAS2 Persian utterances and Common Voice 22 train
(if [access](https://huggingface.co/datasets/sarulab-speech/commonvoice22_sidon) has been granted).
Mana, Nava, English replay and validation/test splits are left alone.
The existing private dataset receives new shards on main. Old pinned training snapshots stay unchanged.
The cap is per source, including prior clips. Keep raw text for later phonemization and comparison.
""", "markdown")
cell("setup", """
import os, subprocess, sys, tempfile
from pathlib import Path
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
assert os.environ["HF_TOKEN"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "huggingface_hub>=0.34", "soundfile>=0.13", "scipy", "pyarrow"], check=True)
root = Path(tempfile.mkdtemp(prefix="pashmak_", dir="/tmp"))
repo = "xmanii/nimruz-caramel2-latents"
sources = ["neyshekar", "yodas2_sidon", "cv22_sidon"]
cap_hours = 250
""")
for name in ("data/__init__.py", "nimruz_tts/__init__.py", "nimruz_tts/textnorm.py",
             "nimruz_tts/vae_encoder.py", "data/extract_latents.py"):
    path = ROOT / name
    code = path.read_text() if path.exists() else ""
    assert "'''" not in code
    cell(name.replace("/", "-").replace(".", "-"),
         f"file = root / {name!r}\nfile.parent.mkdir(exist_ok=True)\nfile.write_text(r'''{code}''', encoding='utf-8')")
cell("prepare", """
import torch
from huggingface_hub import HfApi, hf_hub_download
assert torch.cuda.is_available(), "Enable GPU in Kaggle settings"
api = HfApi(token=os.environ["HF_TOKEN"])
snapshot = api.dataset_info(repo)
assert snapshot.private and any(f.rfilename == "manifest_neyshekar.jsonl" for f in snapshot.siblings)
print("Resuming private dataset", snapshot.sha, torch.cuda.get_device_name(0))
vae = hf_hub_download("openbmb/VoxCPM2", "audiovae.pth", local_dir=root / "vae")
""")
cell("extract", """
failed = []
for source in sources:
    print("Starting", source, flush=True)
    proc = subprocess.run([sys.executable, "-u", "-m", "data.extract_latents",
        "--audiovae", vae, "--out-dir", str(root / source), "--device", "cuda",
        "--sources", source, "--max-hours-per-source", str(cap_hours),
        "--save-ref-clips", "0", "--push-to-hub", repo], cwd=root)
    if proc.returncode:
        failed.append(source)
        print("Failed", source, "See traceback above. Continuing other sources.", flush=True)
""")
cell("report", """
import json
latest = api.dataset_info(repo)
names = {f.rfilename for f in latest.siblings}
print("Final private dataset revision", latest.sha)
for source in sources:
    name = f"manifest_{source}.jsonl"
    if name not in names:
        print(source, "no clips available. Check access and extraction logs.")
        continue
    manifest = hf_hub_download(repo, name, repo_type="dataset", revision=latest.sha)
    ids, hours = set(), 0
    with open(manifest) as f:
        for line in f:
            row = json.loads(line)
            assert row["id"] not in ids and row["shard"] in names
            ids.add(row["id"])
            hours += row["dur"] / 3600
    print(source, len(ids), "unique clips,", round(hours, 2), "hours total")
if failed:
    raise RuntimeError(f"Some sources failed: {failed}. Review logs before resuming.")
""")
nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
          metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")))
(ROOT / "kaggle/01_extract_persian_latents.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1)+"\n")
