"""Make Notebook 08 portable, including the same split and trim helpers as training."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def helpers(name, imports, functions):
    source = (ROOT / name).read_text()
    nodes = {n.name: n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
    return imports + "\n\n" + "\n\n".join(ast.get_source_segment(source, nodes[k]) for k in functions) + "\n"


def build():
    cells = []

    def cell(name, body, kind="code"):
        item = dict(cell_type=kind, id=name, metadata={}, source=body.strip().splitlines(keepends=True))
        if kind == "code":
            ast.parse(body)
            item.update(execution_count=None, outputs=[])
        cells.append(item)

    cell("readme", """# Pashmak · 08 · Recover overlooked Neyshekar recordings

Use a **private Kaggle notebook** with Internet and GPU enabled. Add your existing **HF_TOKEN**
as a Kaggle Secret and grant this notebook access. Read permission on the private latent dataset is enough.
Choose **Save Version → Save & Run All**.

This checks original training audio against the frozen Pashmak split. It scores all 17,518 excluded
Neyshekar clips and 435 controls. The seven recorder IDs behind our male references are a subset.
The job reads one training file at a time, uses one GPU for Persian transcription, and writes only
to this private Kaggle session. No Git checkout, upload or training job is involved.

The last cell builds **pashmak_recovery_08.zip**. Keep it private. Send the zip to NEON for listening
and text checks. A clip marked review is a candidate only. Re-running in the same session reuses completed
parts. To resume in a new session, attach the previous private output and set RESUME below to the folder
containing parts/ and blind/ before running all.""", "markdown")

    cell("setup", '''import os, shutil, subprocess, sys, tempfile
from pathlib import Path
from kaggle_secrets import UserSecretsClient

RESUME = None
work = Path("/kaggle/working/neyshekar_review_v1")
if RESUME and not work.exists():
    saved = Path(RESUME)
    assert (saved / "parts").is_dir() and (saved / "blind").is_dir()
    shutil.copytree(saved, work)
root = Path(tempfile.mkdtemp(prefix="ney08_", dir="/tmp"))
assert UserSecretsClient().get_secret("HF_TOKEN"), "Attach the HF_TOKEN secret"
subprocess.run([sys.executable, "-c", "import torch; assert torch.cuda.is_available(), 'Enable GPU'; print(torch.cuda.get_device_name(0))"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
                "transformers==4.57.6", "tokenizers==0.22.2", "huggingface_hub==0.36.2",
                "scipy>=1.16.0", "soundfile>=0.13", "pyarrow>=15", "safetensors"], check=True)''')

    sources = {
        "nimruz_tts/textnorm.py": (ROOT / "nimruz_tts/textnorm.py").read_text(),
        "nimruz_tts/eval_bench.py": helpers("nimruz_tts/eval_bench.py",
            "from typing import List, Tuple\nfrom nimruz_tts.textnorm import normalize_for_scoring",
            ["_edit_distance", "wer_cer"]),
        "train/dataset.py": helpers("train/dataset.py", "import random", ["validation_indices"]),
        "data/extract_latents.py": helpers("data/extract_latents.py",
            "from math import gcd\nimport numpy as np\nfrom scipy import signal",
            ["resample_16k", "trim_silence"]),
        "data/recover_neyshekar.py": (ROOT / "data/recover_neyshekar.py").read_text(),
    }
    for name, code in sources.items():
        ast.parse(code)
        assert "'''" not in code
        cell(name.replace("/", "-").replace(".", "-"),
             f"path = root / {name!r}\npath.parent.mkdir(exist_ok=True)\n"
             f"(path.parent / '__init__.py').touch()\npath.write_text(r'''{code}''', encoding='utf-8')")
    cell("run", '''driver = """from data.recover_neyshekar import run
import json, os, sys
from pathlib import Path
print(json.dumps(run(Path(sys.argv[1]), os.environ.pop("RECOVERY_HF_READ")), indent=2))
"""
subprocess.run([sys.executable, "-u", "-c", driver, str(work)], cwd=root, check=True,
               env=dict(os.environ, RECOVERY_HF_READ=UserSecretsClient().get_secret("HF_TOKEN"),
                        HF_HUB_DISABLE_XET="1", HF_HUB_DOWNLOAD_TIMEOUT="180",
                        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_XET_CHUNK_CACHE_SIZE_BYTES="0",
                        TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0"))''')
    cell("output", '''import json
report = json.loads((work / "summary.json").read_text())
assert report["complete"] and report["processed"] == 17953
archive = shutil.make_archive("/kaggle/working/pashmak_recovery_08", "zip", work)
print("Download from private Outputs:", archive)
print("Listen blind using listening.csv and blind/ before opening listening_key.jsonl.")
print("Only review_queue.jsonl contains candidates. No clips have been admitted to training.")''')
    return dict(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python",
                                                     "name": "python3"}, "language_info": {"name": "python"}},
                nbformat=4, nbformat_minor=5)


if __name__ == "__main__":
    path = ROOT / "kaggle/08_recover_neyshekar.ipynb"
    path.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n")
    print(path)
