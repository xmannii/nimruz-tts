"""Build Notebook 2 with the local Pashmak-2 trainer and R4 frontend embedded."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def cell(name, source, kind="code", hidden=False):
    c = dict(cell_type=kind, id=name, metadata={}, source=source.strip().splitlines(keepends=True))
    if kind == "code":
        c.update(execution_count=None, outputs=[])
        if hidden:
            c["metadata"]["jupyter"] = {"source_hidden": True}
    cells.append(c)


cell("intro", """
# Pashmak-2 · Overnight R4 · Two T4 GPUs
Use a **private** notebook with **T4 ×2**, Internet on and write-enabled **HF_TOKEN**.
Select **Save Version → Save & Run All**. Run only one copy at a time.

- On first launch, pin the latest complete Mana, Neyshekar, Nava and replay manifests.
  Later launches reuse that revision. Sidon archives are excluded until audited.
- Use both GPUs for R4 labels. Quarantine at most 1% per worker. Cache labels privately.
- Hold out 32 distinct transcripts per Persian source. Cycle through the remaining Persian
  clips without replacement, interleaving 5% English replay. Effective batch 16.
- Step 20 checks numerical stability. Step 100 saves the first real checkpoint.
  Training continues automatically. Save every 500 updates thereafter and at the time limit.
- The 11 h 15 min budget includes setup and preprocessing. 20,000 steps is a safety ceiling.
  Reruns restore the last complete weights and step. Optimizer and loss scaler restart.
- The final log reports latest and lowest held-out loss in **xmanii/pashmak-2-r4-overnight**.
  Compare both by listening. Validation loss does not measure pronunciation accuracy.
""", "markdown")
cell("setup", '''
import os, subprocess, sys, tempfile, time
from pathlib import Path
from kaggle_secrets import UserSecretsClient
os.environ["PASHMAK_START"] = str(time.monotonic())
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
if not os.environ["HF_TOKEN"]:
    raise RuntimeError("Enable the HF_TOKEN secret")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
root = Path(tempfile.mkdtemp(prefix="pashmak2_r4_", dir="/tmp"))
subprocess.run([sys.executable, "-c", """
import torch
if torch.cuda.device_count() != 2 or not torch.distributed.is_nccl_available():
    raise RuntimeError("Select GPU T4 x2 in Kaggle settings")
for i in range(2):
    print(i, torch.cuda.get_device_name(i), round(torch.cuda.get_device_properties(i).total_memory / 2**30, 2), "GiB")
"""], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=0.34,<1",
                "safetensors", "tokenizers==0.22.2", "transformers==4.57.6", "bitsandbytes"], check=True)
''')
cell("source", """
### Embedded training code
Run these cells unchanged. They write the exact project sources into the session's temporary directory.
No GitHub checkout is needed. The last cell starts the run.
""", "markdown")
for name in ("data/__init__.py", "train/__init__.py", "nimruz_tts/__init__.py",
             "nimruz_tts/textnorm.py", "nimruz_tts/pashmak3.py", "nimruz_tts/model_torch.py",
             "nimruz_tts/lora.py", "nimruz_tts/fa_pronunciation.py", "nimruz_tts/ezafe_head.py",
             "nimruz_tts/g2p_negara.py",
             "data/phonemize_manifests.py", "train/dataset.py", "train/verified_pairs.py", "train/train_caramel.py",
             "train/kaggle_r4.py"):
    code = (ROOT / name).read_text()
    assert "'''" not in code
    cell(name.replace("/", "-").replace(".", "-"),
         f"file = root / {name!r}\nfile.parent.mkdir(exist_ok=True)\nfile.write_text(r'''{code}''', encoding='utf-8')",
         hidden=True)
cell("run", '''
# Run preprocessing, validation, 20 checked updates, a step-100 save and overnight training in sequence.
subprocess.run([sys.executable, "-u", "-m", "train.kaggle_r4"], cwd=root, check=True)
''')
nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
          metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")))
(ROOT / "kaggle/02_train_caramel2_fa.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1)+"\n")
