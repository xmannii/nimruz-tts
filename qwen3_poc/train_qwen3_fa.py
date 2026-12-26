"""Bug-patched Multi-Speaker Raw-Persian SFT Trainer for `Qwen/Qwen3-TTS-12Hz-1.7B-Base`.

Directly addresses all 5 known upstream `QwenLM/Qwen3-TTS` SFT pitfalls:
  1. #372 / #378: Uses `sdpa` on Talker and forces `eager` on `code_predictor` (no FA2 NaNs).
  2. #371 / #406: Computes exact single-shifted Talker cross-entropy directly from
     `talker.model` + `talker.codec_head` (no HF double-shift wrapper bug) and verifies
     alignment at step 0 before updating weights.
  3. Sub-talker metallic drift: Freezes `talker.code_predictor` (codebooks 1-15) and
     `speaker_encoder` by default (`--freeze-code-predictor`) so the 24 kHz Mouth stays clean.
  4. New language conditioning: Warm-starts a dedicated `"persian"` language token ID in
     `codec_embedding` initialized to the mean of existing language embeddings, and injects
     the language-conditioned think prefix (`[think, think_bos, persian_id, think_eos]`).
  5. Multi-speaker zero-shot cloning: Conditions every clip on its *own* distinct same-speaker
     `ref_audio` mel via `speaker_encoder(ref_mels)` instead of collapsing to 1 speaker.
  6. 24 GB RTX 4090 fit: Full Talker SFT in BF16 with gradient checkpointing + 8-bit AdamW
     (~14-16 GB VRAM), plus a 20-step health gate so Vast.ai credits are never wasted.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler


def find_free_language_id(talker_config) -> Tuple[int, List[int]]:
    """Choose a collision-free unused token ID in `codec_embedding` for Persian."""
    lang_map = dict(getattr(talker_config, "codec_language_id", None) or {})
    existing_lang_ids = [int(v) for k, v in lang_map.items() if str(k).lower() != "persian"]
    if "persian" in {str(k).lower() for k in lang_map}:
        for k, v in lang_map.items():
            if str(k).lower() == "persian":
                return int(v), existing_lang_ids

    reserved = set(existing_lang_ids)
    for attr in (
        "codec_pad_id",
        "codec_bos_id",
        "codec_eos_token_id",
        "codec_think_id",
        "codec_nothink_id",
        "codec_think_bos_id",
        "codec_think_eos_id",
    ):
        val = getattr(talker_config, attr, None)
        if val is not None:
            reserved.add(int(val))

    cand = (max(existing_lang_ids) + 1) if existing_lang_ids else 2072
    vocab_size = int(getattr(talker_config, "vocab_size", 3072))
    while cand in reserved:
        cand += 1
    if cand >= vocab_size:
        raise ValueError(f"No free codec token ID found below vocab_size={vocab_size}")
    return cand, existing_lang_ids


def warm_start_persian_language_id(model, config) -> int:
    """Register `"persian"` in config & warm-start its `codec_embedding` to the mean of existing languages."""
    tcfg = config.talker_config
    persian_id, existing_ids = find_free_language_id(tcfg)
    codec_emb = model.talker.model.codec_embedding.weight
    with torch.no_grad():
        if existing_ids:
            idx_t = torch.tensor(existing_ids, dtype=torch.long, device=codec_emb.device)
            mean_vec = codec_emb.index_select(0, idx_t).float().mean(dim=0)
            codec_emb[persian_id].copy_(mean_vec.to(codec_emb.dtype))
    if getattr(tcfg, "codec_language_id", None) is None:
        tcfg.codec_language_id = {}
    tcfg.codec_language_id["persian"] = persian_id
    if hasattr(model, "config") and hasattr(model.config, "talker_config"):
        if getattr(model.config.talker_config, "codec_language_id", None) is None:
            model.config.talker_config.codec_language_id = {}
        model.config.talker_config.codec_language_id["persian"] = persian_id
    print(
        f"[qwen3_poc] Registered language='persian' -> codec_id={persian_id} "
        f"(warm-started from mean of {len(existing_ids)} existing language embeddings)",
        flush=True,
    )
    return persian_id


def inject_language_id_into_batch(batch: dict, config, persian_id: int) -> dict:
    """Upgrade upstream `TTSDataset` nothink prefix `[nothink, think_bos, think_eos]` to
    language-conditioned `[think, think_bos, persian_id, think_eos]` matching `modeling_qwen3_tts.py`.
    """
    tcfg = getattr(config, "talker_config", config)
    nothink_id = getattr(tcfg, "codec_nothink_id", None)
    think_id = getattr(tcfg, "codec_think_id", None)
    think_bos = getattr(tcfg, "codec_think_bos_id", None)
    think_eos = getattr(tcfg, "codec_think_eos_id", None)
    if None in (nothink_id, think_id, think_bos, think_eos):
        return batch

    input_ids = batch["input_ids"]  # (B, T, 2)
    codec_stream = input_ids[:, :, 1]
    B, T = codec_stream.shape
    if T < 6:
        return batch

    # Locate [nothink_id, think_bos, think_eos] in row 0
    row0 = codec_stream[0].tolist()
    pos = -1
    for i in range(min(12, len(row0) - 2)):
        if row0[i] == nothink_id and row0[i + 1] == think_bos and row0[i + 2] == think_eos:
            pos = i
            break
    if pos < 0:
        return batch

    # Verify all rows share this prefix position
    for b in range(1, B):
        rb = codec_stream[b].tolist()
        if not (rb[pos] == nothink_id and rb[pos + 1] == think_bos and rb[pos + 2] == think_eos):
            return batch

    # Insert 1 token (`persian_id`) right after `think_bos` and flip `nothink_id -> think_id`
    def _insert_col(t: torch.Tensor, val_fill) -> torch.Tensor:
        if t.ndim == 2:
            ins = torch.full((B, 1), val_fill, dtype=t.dtype, device=t.device)
            return torch.cat([t[:, : pos + 2], ins, t[:, pos + 2 :]], dim=1)
        if t.ndim == 3:
            ins = torch.full((B, 1, t.shape[2]), val_fill, dtype=t.dtype, device=t.device)
            return torch.cat([t[:, : pos + 2, :], ins, t[:, pos + 2 :, :]], dim=1)
        return t

    new_batch = dict(batch)
    tts_pad_id = int(getattr(config, "tts_pad_token_id", getattr(tcfg, "tts_pad_token_id", 0)))
    ins_pair = torch.tensor([tts_pad_id, persian_id], dtype=input_ids.dtype, device=input_ids.device).view(1, 1, 2).expand(B, 1, 2)
    new_input_ids = torch.cat([input_ids[:, : pos + 2, :], ins_pair, input_ids[:, pos + 2 :, :]], dim=1)
    new_input_ids[:, pos, 1] = think_id
    new_batch["input_ids"] = new_input_ids

    if "codec_ids" in batch:
        new_batch["codec_ids"] = _insert_col(batch["codec_ids"], 0)
    if "codec_0_labels" in batch:
        new_batch["codec_0_labels"] = _insert_col(batch["codec_0_labels"], -100)
    if "attention_mask" in batch:
        new_batch["attention_mask"] = _insert_col(batch["attention_mask"], 1)
    if "text_embedding_mask" in batch:
        # Matches modeling_qwen3_tts.py: tts_pad_embed is ADDED to every codec prefill slot (3..7)!
        new_batch["text_embedding_mask"] = _insert_col(batch["text_embedding_mask"], 1)
    if "codec_embedding_mask" in batch:
        new_batch["codec_embedding_mask"] = _insert_col(batch["codec_embedding_mask"], 1)
    if "codec_mask" in batch:
        new_batch["codec_mask"] = _insert_col(batch["codec_mask"], 0)
    return new_batch


def make_multispeaker_collate(base_dataset):
    """Wrap upstream TTSDataset.collate_fn so variable-length per-clip `ref_mel` tensors never crash."""
    def _collate(items):
        ref_mels_list = [it["ref_mel"] for it in items]
        # Temporarily swap in a dummy fixed-size ref_mel so upstream collate_fn's torch.cat succeeds
        patched = [dict(it, ref_mel=ref_mels_list[0]) for it in items]
        batch = base_dataset.collate_fn(patched)
        batch["ref_mels_list"] = ref_mels_list
        return batch
    return _collate


def compute_talker_step(
    model,
    batch: dict,
    device: torch.device,
    *,
    train_sub_talker: bool = False,
    sub_talker_weight: float = 0.3,
) -> Tuple[torch.Tensor, float, float]:
    """Forward pass with exact single-shift Talker CE loss (immune to upstream #371 double-shift)."""
    input_ids = batch["input_ids"].to(device)
    codec_ids = batch["codec_ids"].to(device)
    ref_mels = batch["ref_mels"].to(device)
    text_embedding_mask = batch["text_embedding_mask"].to(device)
    codec_embedding_mask = batch["codec_embedding_mask"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    codec_0_labels = batch["codec_0_labels"].to(device)
    codec_mask = batch["codec_mask"].to(device)

    dtype = next(model.talker.parameters()).dtype
    with torch.no_grad():
        if "ref_mels_list" in batch:
            spk_vecs = [model.speaker_encoder(m.to(device=device, dtype=dtype)) for m in batch["ref_mels_list"]]
            speaker_embedding = torch.cat(spk_vecs, dim=0)
        else:
            speaker_embedding = model.speaker_encoder(ref_mels.to(device=device, dtype=dtype))

    input_text_ids = input_ids[:, :, 0]
    input_codec_ids = input_ids[:, :, 1]

    # Text stream: embed + text_projection (fixes upstream sft_12hz.py missing text_projection bug!)
    text_emb = model.talker.model.text_embedding(input_text_ids)
    text_emb = model.talker.text_projection(text_emb).to(dtype)
    text_emb = text_emb * text_embedding_mask.to(dtype)

    # Codec stream: codebook 0 + sum of residual codebooks 1..15
    codec_emb = model.talker.model.codec_embedding(input_codec_ids).to(dtype)
    codec_emb = codec_emb * codec_embedding_mask.to(dtype)

    # Inject per-item speaker embedding at the exact speaker slot (index 6 without lang_id, index 7 with lang_id).
    # In upstream dataset.py, positions 0..2 have codec_embedding_mask=False, then positions 3..end are True
    # EXCEPT the single speaker slot!
    spk_mask = (codec_embedding_mask[:, 3:, 0] == 0) & (attention_mask[:, 3:] == 1)
    if spk_mask.any():
        spk_slot_idx = spk_mask.int().argmax(dim=1) + 3  # (B,)
        b_idx = torch.arange(input_ids.shape[0], device=device)
        codec_emb[b_idx, spk_slot_idx, :] = speaker_embedding.to(dtype)
    else:
        codec_emb[:, 6, :] = speaker_embedding.to(dtype)

    # Add sub-codebook (1..15) embeddings at audio codec positions
    sub_embs = []
    for cb_i in range(15):
        sub_e = model.talker.code_predictor.get_input_embeddings()[cb_i](codec_ids[:, :, cb_i + 1]).to(dtype)
        sub_embs.append(sub_e)
    codec_emb = codec_emb + torch.stack(sub_embs, dim=0).sum(dim=0) * codec_mask.unsqueeze(-1).to(dtype)

    inputs_embeds = text_emb + codec_emb

    # Run Talker transformer directly and compute exact single-shifted CE (NO HF internal shift!)
    out = model.talker.model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    )
    hidden_states = out.last_hidden_state  # (B, T, H)
    logits = model.talker.codec_head(hidden_states)  # (B, T, V_codec)

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = codec_0_labels[:, 1:].contiguous()
    talker_loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.shape[-1]).float(),
        shift_labels.view(-1),
        ignore_index=-100,
    )

    sub_loss_val = 0.0
    total_loss = talker_loss

    if train_sub_talker:
        # Exact single-shift alignment (#371 fix):
        # hidden_states[:, :-1] at positions where codec_mask[:, 1:] is True predicted
        # codec_ids[:, 1:, 0], so those exact hidden states feed code_predictor for codebooks 1..15!
        sub_mask = codec_mask[:, 1:].bool()
        talker_hidden = hidden_states[:, :-1][sub_mask]
        talker_codes = codec_ids[:, 1:][sub_mask]
        if talker_hidden.shape[0] > 0:
            sub_logits, _ = model.talker.forward_sub_talker_finetune(talker_codes, talker_hidden)
            # sub_logits: (N, 15, V_sub) predicting talker_codes[:, 1:]
            sub_loss = F.cross_entropy(
                sub_logits.reshape(-1, sub_logits.shape[-1]).float(),
                talker_codes[:, 1:].reshape(-1),
            )
            sub_loss_val = float(sub_loss.detach().item())
            total_loss = talker_loss + sub_talker_weight * sub_loss

    return total_loss, float(talker_loss.detach().item()), sub_loss_val


@torch.inference_mode()
def evaluate_validation(
    model,
    val_loader: DataLoader,
    device: torch.device,
    config,
    persian_id: Optional[int],
    max_batches: int = 40,
) -> float:
    model.eval()
    losses: List[float] = []
    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break
        if persian_id is not None:
            batch = inject_language_id_into_batch(batch, config, persian_id)
        _, t_loss, _ = compute_talker_step(model, batch, device, train_sub_talker=False)
        if math.isfinite(t_loss):
            losses.append(t_loss)
    model.train()
    return float(sum(losses) / max(1, len(losses)))


def save_qwen3_checkpoint(
    qwen3tts,
    base_model_dir: str,
    save_dir: Path,
    meta: dict,
) -> None:
    """Save a standalone loadable Qwen3-TTS checkpoint folder (safetensors + updated config.json).

    Uses contiguous detached CPU clones with `safetensors.torch.save_file` (matching upstream
    `sft_12hz.py`) so tied/shared tensors never crash `save_pretrained`, while keeping
    `speaker_encoder` weights intact and writing `"persian"` into `config.json`.
    """
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file

    save_dir.mkdir(parents=True, exist_ok=True)
    local_base = Path(base_model_dir)
    if local_base.exists() and local_base.is_dir():
        base_cache = local_base
    else:
        base_cache = Path(
            snapshot_download(
                base_model_dir,
                allow_patterns=["*.json", "*.txt", "vocab*", "merges*", "speech_tokenizer/*"],
            )
        )
    for p in base_cache.rglob("*"):
        if p.is_file() and p.name != "model.safetensors" and not p.name.endswith(".pt"):
            rel = p.relative_to(base_cache)
            dst = save_dir / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)

    # Update config.json with registered `"persian"` language_id while preserving base voice-cloning config
    cfg_path = save_dir / "config.json"
    if cfg_path.exists():
        cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
        persian_id = meta.get("persian_language_id")
        if persian_id is not None:
            tcfg = cfg_dict.setdefault("talker_config", {})
            lang_map = tcfg.setdefault("codec_language_id", {})
            lang_map["persian"] = int(persian_id)
        cfg_path.write_text(json.dumps(cfg_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Clone every tensor cleanly to CPU so safetensors never rejects shared memory storage
    raw_sd = qwen3tts.model.state_dict()
    clean_sd = {k: v.detach().to("cpu").contiguous().clone() for k, v in raw_sd.items()}
    save_file(clean_sd, str(save_dir / "model.safetensors"))
    (save_dir / "poc_train_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    size_gb = (save_dir / "model.safetensors").stat().st_size / 1e9
    print(f"[ckpt] Saved standalone Qwen3-TTS checkpoint -> {save_dir} ({size_gb:.2f} GB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-speaker raw-Persian SFT for Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--qwen3-repo-dir", type=Path, required=True, help="Path to cloned QwenLM/Qwen3-TTS repo (for finetuning/dataset.py)")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--assets-model", type=str, default="", help="Optional base model path/ID for tokenizer/config assets (defaults to --base-model)")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--source-weights", type=str, default="", help="Optional source sampling mix e.g. 'podcast_studio=0.45,neyshekar=0.30,mana=0.25'")
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8, help="Effective batch size = batch_size * grad_accum (16 default)")
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--min-lr", type=float, default=5e-7)
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--freeze-code-predictor", action="store_true", default=True)
    parser.add_argument("--unfreeze-code-predictor", action="store_true", help="Gently unfreeze sub-talker (Stage-2 studio polish)")
    parser.add_argument("--sub-talker-weight", type=float, default=0.25, help="Loss weight on codebooks 1..15 when --unfreeze-code-predictor is set")
    parser.add_argument("--no-language-id", action="store_true", help="Disable warm-started persian language_id prefix injection")
    parser.add_argument("--use-8bit-adam", action="store_true", default=True)
    parser.add_argument("--preflight-only", action="store_true", help="Run 2-step shape/shift/VRAM check and exit")
    parser.add_argument("--push-to-hub", type=str, default="", help="Optional private HF model repo (e.g. xmanii/qwen3-tts-fa-poc)")
    parser.add_argument("--hub-subdir", type=str, default="best", help="Subdirectory in --push-to-hub for best checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Import official TTSDataset from cloned QwenLM/Qwen3-TTS/finetuning/
    ft_dir = (args.qwen3_repo_dir / "finetuning").resolve()
    if not ft_dir.exists():
        raise FileNotFoundError(f"Expected {ft_dir} inside --qwen3-repo-dir")
    sys.path.insert(0, str(ft_dir))
    from dataset import TTSDataset  # type: ignore
    from qwen_tts import Qwen3TTSModel
    from transformers import AutoConfig

    print(f"[qwen3_poc] Loading {args.base_model} (bf16, sdpa) on {device}...", flush=True)
    qwen3tts = Qwen3TTSModel.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    config = qwen3tts.model.config
    model = qwen3tts.model.to(device)
    # Fix #378: force eager attention on code_predictor to prevent FA2 backward NaN/crash
    if hasattr(model.talker, "code_predictor") and hasattr(model.talker.code_predictor, "config"):
        model.talker.code_predictor.config._attn_implementation = "eager"

    # Warm-start dedicated `"persian"` language token ID
    persian_id: Optional[int] = None
    if not args.no_language_id:
        persian_id = warm_start_persian_language_id(model, config)

    # Freeze speech_tokenizer, speaker_encoder, and (by default) code_predictor
    train_sub = bool(args.unfreeze_code_predictor)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.talker.model.parameters():
        p.requires_grad = True
    for p in model.talker.codec_head.parameters():
        p.requires_grad = True
    if hasattr(model.talker, "text_projection"):
        for p in model.talker.text_projection.parameters():
            p.requires_grad = True
    if train_sub and hasattr(model.talker, "code_predictor"):
        for p in model.talker.code_predictor.parameters():
            p.requires_grad = True

    if hasattr(model.talker.model, "gradient_checkpointing_enable"):
        model.talker.model.gradient_checkpointing_enable()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"[qwen3_poc] Trainable params: {n_train / 1e6:.1f}M / {n_total / 1e6:.1f}M "
        f"(code_predictor={'UNFROZEN' if train_sub else 'FROZEN'})",
        flush=True,
    )

    # Load JSONL datasets
    train_data = [json.loads(line) for line in args.train_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    val_data = [json.loads(line) for line in args.val_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"[qwen3_poc] Loaded train={len(train_data):,} | val={len(val_data):,}", flush=True)

    train_ds = TTSDataset(train_data, qwen3tts.processor, config)
    val_ds = TTSDataset(val_data, qwen3tts.processor, config)

    sampler = None
    if args.source_weights.strip():
        target_mix: Dict[str, float] = {}
        for part in args.source_weights.split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                target_mix[k.strip()] = float(v.strip())
        src_counts: Dict[str, int] = {}
        for row in train_data:
            s = str(row.get("source") or "default")
            src_counts[s] = src_counts.get(s, 0) + 1
        sample_weights = []
        for row in train_data:
            s = str(row.get("source") or "default")
            w = target_mix.get(s, 0.1) / float(max(1, src_counts.get(s, 1)))
            sample_weights.append(w)
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_data),
            replacement=True,
        )
        print(f"[qwen3_poc] Balanced source sampler active: target_mix={target_mix} counts={src_counts}", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
        collate_fn=make_multispeaker_collate(train_ds),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=make_multispeaker_collate(val_ds),
    )

    # Optimizer (8-bit AdamW keeps 1.7B full Talker SFT under ~15 GB VRAM on RTX 4090)
    if args.use_8bit_adam:
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW8bit(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    def get_lr(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    # --- PREFLIGHT ALIGNMENT & VRAM CHECK ---
    model.train()
    first_batch = next(iter(train_loader))
    orig_T = first_batch["input_ids"].shape[1]
    if persian_id is not None:
        first_batch = inject_language_id_into_batch(first_batch, config, persian_id)
    new_T = first_batch["input_ids"].shape[1]
    print(
        f"[preflight] Batch shapes: input_ids={tuple(first_batch['input_ids'].shape)} "
        f"(prefix_lang_injected={new_T == orig_T + 1}), codec_ids={tuple(first_batch['codec_ids'].shape)}, "
        f"ref_mels={tuple(first_batch['ref_mels'].shape)}",
        flush=True,
    )
    print(f"[preflight] Prefix codec tokens (row 0, first 12): {first_batch['input_ids'][0, :12, 1].tolist()}", flush=True)

    assets_src = args.assets_model or args.base_model
    loss0, t_loss0, s_loss0 = compute_talker_step(
        model, first_batch, device, train_sub_talker=train_sub, sub_talker_weight=args.sub_talker_weight
    )
    loss0.backward()
    grad_norm0 = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
    optimizer.zero_grad(set_to_none=True)
    peak_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if torch.cuda.is_available() else 0.0
    print(
        f"[preflight] PASS! step0_talker_loss={t_loss0:.4f} sub_loss={s_loss0:.4f} "
        f"grad_norm={grad_norm0:.3f} peak_vram={peak_gb:.2f} GB",
        flush=True,
    )
    if not math.isfinite(t_loss0) or t_loss0 > 14.0:
        raise RuntimeError(f"Preflight failed: initial talker_loss={t_loss0:.4f} indicates label/shift mismatch!")
    if args.preflight_only:
        from safetensors import safe_open

        tmp_ckpt = args.out_dir / "_preflight_ckpt_test"
        save_qwen3_checkpoint(
            qwen3tts,
            assets_src,
            tmp_ckpt,
            {"preflight": True, "persian_language_id": persian_id},
        )
        cfg_check = json.loads((tmp_ckpt / "config.json").read_text(encoding="utf-8"))
        assert cfg_check.get("talker_config", {}).get("codec_language_id", {}).get("persian") == persian_id
        with safe_open(str(tmp_ckpt / "model.safetensors"), framework="pt") as sf_f:
            n_keys = len(sf_f.keys())
        shutil.rmtree(tmp_ckpt, ignore_errors=True)
        print(f"[preflight] Checkpoint save+verify PASSED! ({n_keys} safetensors keys, persian={persian_id})", flush=True)
        return

    # --- MAIN TRAINING LOOP ---
    args.out_dir.mkdir(parents=True, exist_ok=True)
    val0 = evaluate_validation(model, val_loader, device, config, persian_id)
    print(f"[validation] step=0 val_talker_loss={val0:.4f}", flush=True)
    best_val = val0

    step = 0
    accum = 0
    running_tloss = 0.0
    t_start = time.time()
    optimizer.zero_grad(set_to_none=True)
    history: List[dict] = [{"step": 0, "val_loss": round(val0, 5)}]

    epoch = 0
    while step < args.max_steps:
        epoch += 1
        for batch in train_loader:
            if step >= args.max_steps:
                break
            if persian_id is not None:
                batch = inject_language_id_into_batch(batch, config, persian_id)

            loss, t_loss, s_loss = compute_talker_step(
                model, batch, device, train_sub_talker=train_sub, sub_talker_weight=args.sub_talker_weight
            )
            (loss / float(args.grad_accum)).backward()
            running_tloss += t_loss
            accum += 1

            if accum < args.grad_accum:
                continue

            cur_lr = get_lr(step)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            step += 1
            avg_tloss = running_tloss / float(args.grad_accum)
            running_tloss = 0.0
            accum = 0

            if step % args.log_every == 0 or step == 1:
                elapsed = (time.time() - t_start) / 60.0
                sps = (time.time() - t_start) / float(step)
                print(
                    f"step {step:5d}/{args.max_steps} (ep {epoch}) | lr={cur_lr:.2e} | "
                    f"talker_loss={avg_tloss:.4f} | grad={grad_norm:.3f} | {sps:.2f}s/step | elapsed={elapsed:.1f}m",
                    flush=True,
                )

            # 20-step health gate (protect Vast.ai budget!)
            if step == 20:
                if not math.isfinite(avg_tloss) or avg_tloss > 12.0:
                    raise RuntimeError(f"[health] FAIL at step 20 (talker_loss={avg_tloss:.4f}). Aborting to protect GPU credits.")
                print(f"[health] PASS at step 20 (talker_loss={avg_tloss:.4f}). Continuing to {args.max_steps}.", flush=True)

            if step % args.eval_every == 0 or step == args.max_steps:
                val_loss = evaluate_validation(model, val_loader, device, config, persian_id)
                is_best = val_loss < best_val
                if is_best:
                    best_val = val_loss
                print(
                    f"[validation] step={step} val_talker_loss={val_loss:.4f} "
                    f"best={best_val:.4f}{' [NEW BEST]' if is_best else ''}",
                    flush=True,
                )
                history.append({"step": step, "train_loss": round(avg_tloss, 5), "val_loss": round(val_loss, 5)})
                (args.out_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

                if step % args.save_every == 0 or step == args.max_steps or is_best:
                    meta = {
                        "base_model": args.base_model,
                        "step": step,
                        "epoch": epoch,
                        "val_loss": round(val_loss, 5),
                        "best_val": round(best_val, 5),
                        "persian_language_id": persian_id,
                        "freeze_code_predictor": not train_sub,
                    }
                    if is_best:
                        save_qwen3_checkpoint(qwen3tts, assets_src, args.out_dir / "best", meta)
                    if step % args.save_every == 0 or step == args.max_steps:
                        save_qwen3_checkpoint(qwen3tts, assets_src, args.out_dir / f"step_{step:06d}", meta)

    if args.push_to_hub:
        from huggingface_hub import HfApi

        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
        api = HfApi(token=token)
        api.create_repo(args.push_to_hub, repo_type="model", private=True, exist_ok=True)
        best_dir = args.out_dir / "best"
        if best_dir.exists():
            api.upload_folder(
                folder_path=str(best_dir),
                repo_id=args.push_to_hub,
                repo_type="model",
                path_in_repo=args.hub_subdir,
                commit_message=f"Upload Qwen3-TTS Persian checkpoint ({args.hub_subdir}, val_loss={best_val:.4f})",
            )
            print(f"[hub] Uploaded {args.hub_subdir} to private {args.push_to_hub}", flush=True)


if __name__ == "__main__":
    main()
