# Mana 09 on a private GPU pod

Use one CUDA PyTorch GPU image with Python 3.11 or 3.12, Internet, at least 12 GB free scratch space and 4 CPU cores. No Hugging Face, Kaggle or GitHub token is needed. The runner reads public pinned Mana, Nava and AudioVAE files. Keep output private. Run either this package or Kaggle 09. Both can run alongside Neyshekar 08.

Copy `mana09_runner.zip` to the pod. From the directory containing it, use the following commands.

```bash
python -m zipfile -e mana09_runner.zip .
cd mana09_runner
bash run.sh --max-parts 2
```

The optional smoke run covers the part 17 tail and part 18. Check the logged review hours, throughput and ETA against your rental budget. Stop if review stays at zero or verification fails. To continue from completed receipts in the same directory, run the following commands.

```bash
nohup bash run.sh > mana09.log 2>&1 < /dev/null &
tail -f mana09.log
```

Use `BATCH_SIZE=8 WORKERS=2 bash run.sh` after a memory failure. Only completed files are reused. Never run two processes against the same output folder. To resume on another machine, copy the completed `mana09/parts/` directory into the same location. Each receipt protects the corresponding output files.

Download `pashmak_mana_09.zip` privately. Compare its SHA-256 with the final log line. Check `summary.json` for completion, counts and hours by transcript rating. Review the samples blind with `listening.csv`. The ZIP stages candidates only. It contains no ready-to-load training shards. Keep G2P and promotion for a separate reviewed step.

**The script does not manage rental billing or destroy pods.** Monitor the rental and close it after confirming the download. If stopping early, save the completed parts first.
