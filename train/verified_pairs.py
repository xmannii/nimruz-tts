"""Plan reviewed continuation triples on the final, filtered training split."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random


def plan_verified_pairs(ds, path, seed):
    from data.phonemize_manifests import fingerprint
    from train.dataset import recording_group_id, speaker_key

    raw = Path(path).read_bytes()
    lookup = {r["id"]: i for i, r in enumerate(ds.items)}
    if len(lookup) != len(ds.items):
        raise ValueError("Ambiguous post-filter clip IDs")
    count = round(len(ds.index_map) * ds.continuation_prob)
    if not 0 < ds.continuation_prob <= 1 or count < 2:
        raise ValueError("Need at least two verified continuations")
    targets, identities = set(), {}
    pools = defaultdict(list)
    for line, body in enumerate(raw.splitlines(), 1):
        if not body.strip():
            continue
        row = json.loads(body)

        def require(ok, message):
            if not ok:
                raise ValueError(f"Verified pair line {line}: {message}")

        require(all(row.get(k) is True for k in ("approved", "same_speaker_verified", "boundary_verified")),
                "unapproved identity or sentence boundary")
        for key in ("reviewer", "identity_evidence", "boundary_evidence"):
            require(isinstance(row.get(key), str) and row[key].strip(), f"missing {key}")
        ids = []
        for role in ("previous", "target", "reference"):
            entry = row[role]
            i = lookup.get(entry["id"])
            require(i is not None, f"{role} outside training split")
            item = ds.items[i]
            require(not item.get("_allowlist_target_only") and item.get("lang", "fa") == "fa",
                    "target-only recovery or non-Persian clip")
            require(fingerprint(item["text"].strip()) == entry["text_hash"], "stale transcript")
            require(recording_group_id(item) and recording_group_id(item) == entry["recording_id"],
                    "recording mismatch")
            length = len(item["latents"])
            require(length == entry["n_patches"] and length > 0, "length mismatch")
            ids.append(i)
        prev, cur, ref = ids
        require(len(set(ids)) == 3 and cur not in targets, "repeated target or self reference")
        targets.add(cur)
        require(ds.adjacent_prev.get(cur) == prev, "unverified order, gap or history length")
        require(row["previous"]["recording_id"] == row["target"]["recording_id"]
                != row["reference"]["recording_id"], "reference must come from another recording")
        require(row["reference"]["n_patches"] <= ds.max_ref_patches, "reference would be cropped")
        src = ds.items[cur]["source"]
        require(all(ds.items[i]["source"] == src for i in ids), "cross-source identity")
        speaker = row.get("speaker_id")
        if src == "mana":
            require(speaker and all(speaker_key(ds.items[i]) == (src, speaker) for i in ids),
                    "Mana speaker conflicts with shard")
        else:
            # Per-triple independent review only. Never trust a Sidon/video ID for general cloning.
            require(src in {"yodas2_sidon", "nava_yt"} and isinstance(speaker, str)
                    and speaker.startswith("reviewed:") and speaker[9:].strip().lower()
                    not in {"", "none", "null", "unknown", "unk", "nan", "-1"}, "unverified speaker")
            for i in ids:
                require(speaker[9:] not in {recording_group_id(ds.items[i]), ds.items[i].get("speaker"),
                                            ds.items[i]["id"]}, "recording or clip label used as identity")
        for i in ids:
            require(identities.setdefault(i, speaker) == speaker, "conflicting identity for one clip")
        pools[speaker].append((prev, cur, ref))

    # Round robin without replacement. Different recordings from one narrator still count as one voice.
    rng = random.Random(seed)
    speakers = sorted(pools)
    rng.shuffle(speakers)
    for pool in pools.values():
        rng.shuffle(pool)
    chosen = []
    while len(chosen) < count:
        available = [s for s in speakers if pools[s]]
        if not available:
            raise ValueError(f"Need {count} unique verified targets, found {len(chosen)}")
        for s in available[:count - len(chosen)]:
            chosen.append((*pools[s].pop(), s))
    per_speaker = Counter(p[3] for p in chosen)
    if len(per_speaker) < 2 or max(per_speaker.values()) > (count + 1) // 2:
        raise ValueError("Need multiple verified voices with no majority narrator")

    # Substitute only within each source, preserving the coverage sampler's replay positions,
    # Mana quota and every recovered target. Prefer the original slot if already present.
    positions = defaultdict(list)
    selected = {p[1]: p for p in chosen}
    plan = {}
    for pos, idx in enumerate(ds.index_map):
        if idx in selected:
            plan[pos] = selected.pop(idx)
        elif not ds.items[idx].get("_allowlist_target_only"):
            positions[ds.items[idx]["source"]].append(pos)
    for slots in positions.values():
        rng.shuffle(slots)
    for triple in selected.values():
        cur = triple[1]
        slots = positions[ds.items[cur]["source"]]
        if not slots:
            raise ValueError("Insufficient same-source slots for verified pairs")
        pos = slots.pop()
        ds.index_map[pos] = cur
        plan[pos] = triple
    summary = dict(sha256=hashlib.sha256(raw).hexdigest(), approved=len(targets), planned=len(plan),
                   speakers=dict(per_speaker), rejected=0, repeats=0)
    return plan, summary
