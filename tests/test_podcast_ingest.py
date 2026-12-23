import numpy as np

from data.podcast_ingest import (
    AN_SR,
    Cfg,
    clean_regions,
    cluster_speakers,
    frame_features,
    hard_clip_share,
    infer_gender_from_f0,
    link_speakers_across_recordings,
    qa_reasons,
    repetition_score,
    slice_region,
    slug,
    text_metadata,
)


def _tone_bursts(spec, sr=AN_SR):
    """spec: list of (seconds, is_speech). Speech = voiced 140 Hz harmonic burst, gap = near silence."""
    rng = np.random.default_rng(0)
    out = []
    for dur, on in spec:
        n = int(dur * sr)
        t = np.arange(n) / sr
        if on:
            x = 0.3 * np.sign(np.sin(2 * np.pi * 140 * t)) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t) ** 2)
        else:
            x = 0.0005 * rng.standard_normal(n)
        out.append(x.astype(np.float32))
    return np.concatenate(out)


def test_clean_regions_drops_music_with_guard():
    tl = [{"t": t, "speech": 0.9, "music": 0.0} for t in range(60)]
    for t in range(0, 10):
        tl[t]["music"] = 0.8  # intro jingle
    for t in range(30, 33):
        tl[t]["music"] = 0.5  # chapter sting
    cfg = Cfg(music_guard_s=2.0)
    regions = clean_regions(tl, 60.0, cfg)
    assert regions == [(12.0, 28.0), (35.0, 60.0)]


def test_clean_regions_honours_skip_head():
    tl = [{"t": t, "speech": 0.9, "music": 0.0} for t in range(40)]
    assert clean_regions(tl, 40.0, Cfg(), skip_head=15)[0][0] == 15.0


def test_clean_regions_drops_story_sfx_with_guard():
    tl = [{"t": t, "speech": 0.9, "music": 0.0, "fx": 0.02} for t in range(60)]
    for t in range(10, 13):
        tl[t]["fx"] = 0.42  # rain bed
    for t in range(28, 30):
        tl[t]["fx"] = 0.31  # footsteps
    for t in range(44, 46):
        tl[t]["fx"] = 0.55  # door
    cfg = Cfg(music_guard_s=2.0, fx_thr=0.25)
    regions = clean_regions(tl, 60.0, cfg)
    # Guard is ±2 s around each SFX span; surrounding dry speech stays.
    assert regions == [(0.0, 8.0), (15.0, 26.0), (32.0, 42.0), (48.0, 60.0)]

    clean = {
        "bandwidth_khz": 16.0, "clip_share": 0.0, "snr_proxy_db": 32.0,
        "music_max": 0.02, "fx_max": 0.04, "purity": 0.92, "spk_sim": 0.90, "asr_logprob": -0.1,
        "text": "یکی بود یکی نبود زیر گنبد کبود",
        "cps": 12.0, "repetition": 0.0, "lead_breath_ms": 0.0, "persian_ratio": 1.0,
    }
    assert qa_reasons(clean, cfg) == []
    assert "fx" in qa_reasons({**clean, "fx_max": 0.33}, cfg)


def test_slice_cuts_only_in_pauses_and_hits_buckets():
    # 20 speech bursts separated by 0.5 s pauses -> enough room for short, core, and long buckets
    spec = []
    for _ in range(20):
        spec += [(2.0, True), (0.50, False)]
    y = _tone_bursts([(0.5, False)] + spec + [(0.5, False)])
    rms, voc = frame_features(y)
    cfg = Cfg()
    clips = slice_region(rms, voc, 0.0, len(y) / AN_SR, cfg)
    assert clips, "expected clips"
    assert all(cfg.min_clip_s <= c["duration_sec"] <= cfg.hard_max_s + 1 for c in clips)
    # boundaries must sit inside silences: sample energy at each cut is low
    for c in clips:
        for edge in (c["start_sec"], c["end_sec"]):
            i = int(edge * AN_SR)
            w = y[max(0, i - 80): i + 80]
            assert np.sqrt(np.mean(w ** 2)) < 0.02, edge
    # clips are chronological and non-overlapping
    assert all(a["end_sec"] <= b["start_sec"] for a, b in zip(clips, clips[1:]))
    # must include core clips and at least one short or long clip for diversity
    buckets = {c["length_bucket"] for c in clips}
    assert "core" in buckets
    assert len(buckets) >= 2


def test_hard_clip_share_ignores_mp3_float_overs():
    t = np.linspace(0, 1, 16000, dtype=np.float32)
    mp3_over = 1.35 * np.sin(2 * np.pi * 440 * t)
    assert hard_clip_share(mp3_over) == 0.0
    pegged = np.clip(2.0 * np.sin(2 * np.pi * 440 * t), -1.0, 1.0)
    assert hard_clip_share(pegged) > 0.2


def test_text_metadata_and_code_switch_allowed():
    meta = text_metadata("امروز با GPU جدید و قیمت ۵۰ تومان تست API گرفتیم؟")
    assert meta["has_numbers"] is True
    assert meta["has_question"] is True
    assert meta["has_latin"] is True
    assert meta["persian_ratio"] > 0.7

    rec = {
        "bandwidth_khz": 16.0, "clip_share": 0.0, "snr_proxy_db": 32.0,
        "music_max": 0.02, "purity": 0.92, "spk_sim": 0.90, "asr_logprob": -0.1,
        "text": "امروز با GPU جدید و قیمت ۵۰ تومان تست API گرفتیم؟",
        "cps": 14.0, "repetition": 0.0, "lead_breath_ms": 0.0,
        **meta,
    }
    assert qa_reasons(rec, Cfg()) == []

    en_meta = text_metadata("Welcome back to our English podcast sponsor message")
    rec_en = {**rec, "text": "Welcome back to our English podcast sponsor message", **en_meta}
    assert "non_persian" in qa_reasons(rec_en, Cfg())


def test_cluster_speakers_orders_by_size():
    a = np.array([[1, 0, 0]] * 5, float) + 0.01
    b = np.array([[0, 1, 0]] * 2, float) + 0.01
    emb = np.vstack([b, a])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    lab = cluster_speakers(emb, thr=0.8)
    assert list(lab) == [1, 1, 0, 0, 0, 0, 0]


def test_link_speakers_across_recordings_and_infer_gender(tmp_path):
    assert infer_gender_from_f0([110.0, 122.0, 118.0]) == "M"
    assert infer_gender_from_f0([205.0, 215.0, 198.0]) == "F"

    v_male = np.zeros(512, np.float32); v_male[0] = 1.0
    v_female = np.zeros(512, np.float32); v_female[1] = 1.0

    for rid, vecs in [("pod:ep1", [v_male]), ("pod:ep2", [v_male * 0.99 + 0.01, v_female])]:
        d = tmp_path / "recordings" / slug(rid)
        d.mkdir(parents=True)
        arr = np.stack(vecs)
        arr /= np.linalg.norm(arr, axis=1, keepdims=True)
        np.savez(d / "centroids.npz", cluster_ids=np.arange(len(vecs)), centroids=arr, counts=np.array([10] * len(vecs)))

    by_rec = {
        "pod:ep1": [{"cluster": 0, "duration_sec": 6.0, "status": "review", "f0_hz": 115.0}],
        "pod:ep2": [
            {"cluster": 0, "duration_sec": 5.0, "status": "review", "f0_hz": 120.0},
            {"cluster": 1, "duration_sec": 4.0, "status": "review", "f0_hz": 215.0},
        ],
    }
    key_to_spk, spk_gender, _ = link_speakers_across_recordings(tmp_path, by_rec, {})
    assert key_to_spk[("pod:ep1", 0)] == key_to_spk[("pod:ep2", 0)]
    assert key_to_spk[("pod:ep1", 0)] != key_to_spk[("pod:ep2", 1)]
    assert spk_gender[key_to_spk[("pod:ep1", 0)]][0] == "M"
    assert spk_gender[key_to_spk[("pod:ep2", 1)]][0] == "F"


def test_repetition_score_flags_loops():
    assert repetition_score("سلام به همه دوستان عزیز امروز درباره هوش مصنوعی صحبت می‌کنیم") == 0.0
    assert repetition_score("و و و و و و و و و و") > 0.15


def test_universal_catalog_and_dashboard_html(tmp_path):
    import json
    from data.podcast_catalog import update_catalog

    bdir = tmp_path / "batch_test"
    (bdir / "recordings" / "ep1" / "audio").mkdir(parents=True)
    (bdir / "recordings" / "ep1" / "done.json").write_text(json.dumps({
        "recording_id": "pod:ep1", "file": "ep1.mp3", "duration_min": 10.0, "clean_region_min": 9.0,
    }))
    (bdir / "summary.json").write_text(json.dumps({
        "clips": 2, "review_clips": 2, "review_hours": 0.004, "hold_hours": 0.0,
        "speakers_count": 1, "consecutive_pairs": 1,
        "content_tags": {"has_numbers": 1, "has_question": 0, "has_latin": 1},
        "hold_reasons": {},
    }))
    (bdir / "speakers.json").write_text(json.dumps([{
        "speaker_id": "pod:spk_m01", "gender": "M", "gender_source": "auto_f0",
        "median_f0_hz": 120.0, "sessions_count": 1, "recordings": ["pod:ep1"],
        "review_clips": 2, "review_min": 0.24, "share": 1.0,
        "buckets": {"short": 0, "core": 2, "long": 0}, "consecutive_pairs": 1,
        "mean_hnr": 0.72, "mean_snr_db": 33.0,
    }]))
    (bdir / "manifest.jsonl").write_text(
        json.dumps({
            "id": "pod:ep1:00001", "recording_id": "pod:ep1", "show": "demo",
            "speaker_id": "pod:spk_m01", "gender": "M", "length_bucket": "core",
            "duration_sec": 7.2, "status": "review", "text": "سلام تست API شماره ۱",
            "audio_path": "recordings/ep1/audio/00001.flac", "license_tier": "tier_a_owned_clean",
        }, ensure_ascii=False) + "\n"
    )
    cat = update_catalog(bdir, catalog_dir=tmp_path, uploaded_repo="xmanii/pashmak-podcast-studio")
    assert cat["totals"]["speakers_count"] == 1
    assert cat["totals"]["gender_balance"]["M"]["speakers"] == 1
    assert (tmp_path / "catalog.json").is_file()
    html_out = (tmp_path / "dashboard.html").read_text(encoding="utf-8")
    assert "pod:spk_m01" in html_out
    assert "xmanii/pashmak-podcast-studio" in html_out


def test_cross_batch_speaker_registry_prevents_id_collisions_and_links_hosts(tmp_path):
    reg_path = tmp_path / "speaker_registry.npz"
    v_host_a = np.zeros(512, np.float32); v_host_a[0] = 1.0
    v_host_b = np.zeros(512, np.float32); v_host_b[1] = 1.0

    # Batch 1: female Host A -> pod:spk_f01
    b1 = tmp_path / "batch01"
    d1 = b1 / "recordings" / slug("pod:ep1")
    d1.mkdir(parents=True)
    np.savez(d1 / "centroids.npz", cluster_ids=np.array([0]), centroids=v_host_a[None], counts=np.array([20]))
    by_rec1 = {"pod:ep1": [{"cluster": 0, "duration_sec": 6.0, "status": "review", "f0_hz": 210.0}]}
    k1, g1, _ = link_speakers_across_recordings(b1, by_rec1, {}, registry_path=reg_path)
    assert k1[("pod:ep1", 0)] == "pod:spk_f01"
    assert g1["pod:spk_f01"][0] == "F"

    # Re-packing Batch 1 must be idempotent (keeps pod:spk_f01, does not bump to f02)
    k1_rep, _, _ = link_speakers_across_recordings(b1, by_rec1, {}, registry_path=reg_path)
    assert k1_rep[("pod:ep1", 0)] == "pod:spk_f01"

    # Batch 2: DIFFERENT female Host B + returning Host A
    b2 = tmp_path / "batch02"
    d2 = b2 / "recordings" / slug("pod:ep2")
    d2.mkdir(parents=True)
    v_host_a_ep2 = v_host_a * 0.99 + 0.01
    v_host_a_ep2 /= np.linalg.norm(v_host_a_ep2)
    np.savez(
        d2 / "centroids.npz",
        cluster_ids=np.array([0, 1]),
        centroids=np.stack([v_host_b, v_host_a_ep2]),
        counts=np.array([30, 10]),
    )
    by_rec2 = {
        "pod:ep2": [
            {"cluster": 0, "duration_sec": 8.0, "status": "review", "f0_hz": 205.0},
            {"cluster": 1, "duration_sec": 4.0, "status": "review", "f0_hz": 212.0},
        ]
    }
    k2, _, _ = link_speakers_across_recordings(b2, by_rec2, {}, registry_path=reg_path)
    assert k2[("pod:ep2", 1)] == "pod:spk_f01"  # returning Host A linked across batches
    assert k2[("pod:ep2", 0)] == "pod:spk_f02"  # distinct Host B gets fresh monotonic ID (NO collision!)


def test_manual_multi_speaker_names_and_genders(tmp_path):
    v0 = np.zeros(512, np.float32); v0[0] = 1.0
    v1 = np.zeros(512, np.float32); v1[1] = 1.0
    d = tmp_path / "recordings" / slug("pod:duo")
    d.mkdir(parents=True)
    np.savez(d / "centroids.npz", cluster_ids=np.array([0, 1]), centroids=np.stack([v0, v1]), counts=np.array([15, 10]))
    by_rec = {
        "pod:duo": [
            {"cluster": 0, "duration_sec": 7.0, "status": "review", "f0_hz": 120.0},
            {"cluster": 1, "duration_sec": 5.0, "status": "review", "f0_hz": 210.0},
        ]
    }
    srcs = {"pod:duo": {"speakers": "ali;sara", "gender": "M;F"}}
    k, g, _ = link_speakers_across_recordings(tmp_path, by_rec, srcs)
    assert k[("pod:duo", 0)] == "pod:ali"
    assert k[("pod:duo", 1)] == "pod:sara"
    assert g["pod:ali"] == ("M", "manual")
    assert g["pod:sara"] == ("F", "manual")


def _cosine_pair(cos: float, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    a = np.zeros(512, np.float32)
    b = np.zeros(512, np.float32)
    a[axis] = 1.0
    b[axis] = float(cos)
    b[axis + 1] = float(np.sqrt(max(0.0, 1.0 - cos * cos)))
    return a, b


def test_show_aware_speaker_linking_splits_similar_males_across_shows(tmp_path):
    male_a, male_b_086 = _cosine_pair(0.86, axis=0)
    male_c, male_d_092 = _cosine_pair(0.92, axis=2)

    def _write(rid, vec):
        d = tmp_path / "recordings" / slug(rid)
        d.mkdir(parents=True)
        np.savez(d / "centroids.npz", cluster_ids=np.array([0]), centroids=vec[None], counts=np.array([12]))

    _write("pod:show_a_ep1", male_a)
    _write("pod:show_b_ep1", male_b_086)
    _write("pod:show_c_ep1", male_c)
    _write("pod:show_c_ep2", male_d_092)
    by_rec = {
        "pod:show_a_ep1": [{"cluster": 0, "duration_sec": 8.0, "status": "review", "f0_hz": 118.0}],
        "pod:show_b_ep1": [{"cluster": 0, "duration_sec": 8.0, "status": "review", "f0_hz": 121.0}],
        "pod:show_c_ep1": [{"cluster": 0, "duration_sec": 8.0, "status": "review", "f0_hz": 116.0}],
        "pod:show_c_ep2": [{"cluster": 0, "duration_sec": 7.0, "status": "review", "f0_hz": 119.0}],
    }
    srcs = {
        "pod:show_a_ep1": {"show": "show-a"},
        "pod:show_b_ep1": {"show": "show-b"},
        "pod:show_c_ep1": {"show": "show-c"},
        "pod:show_c_ep2": {"show": "show-c"},
    }
    key_to_spk, _, _ = link_speakers_across_recordings(tmp_path, by_rec, srcs)
    assert key_to_spk[("pod:show_a_ep1", 0)] != key_to_spk[("pod:show_b_ep1", 0)]
    assert key_to_spk[("pod:show_c_ep1", 0)] == key_to_spk[("pod:show_c_ep2", 0)]


def test_qa_gates_periodicity_and_hnr_without_penalizing_clean_male():
    clean_male = {
        "bandwidth_khz": 15.0, "clip_share": 0.0, "snr_proxy_db": 23.0,
        "periodicity": 0.85, "hnr": 0.60, "music_max": 0.01, "purity": 0.90,
        "spk_sim": 0.88, "asr_logprob": -0.15, "text": "سلام امروز درباره هوش مصنوعی صحبت می‌کنیم",
        "cps": 12.0, "repetition": 0.0, "lead_breath_ms": 0.0, "persian_ratio": 1.0,
    }
    assert qa_reasons(clean_male, Cfg()) == []

    echoey = {**clean_male, "periodicity": 0.62, "hnr": 0.44}
    reasons = qa_reasons(echoey, Cfg())
    assert "periodicity" in reasons
    assert "hnr" in reasons


def test_export_batch_csvs_and_registry_merge_and_gpu_balance(tmp_path):
    import csv
    from data.podcast_ingest import _export_batch_csvs, _load_speaker_registry, _merge_registries, _save_speaker_registry
    from scripts.kaggle_podcast_runner import balance_shards

    # 1. Flat CSV exports
    manifest = [{
        "id": "pod:ep1:00001", "status": "review", "reason": "", "speaker_id": "pod:spk_m01",
        "gender": "M", "show": "show_a", "episode": "ep1", "recording_id": "pod:ep1",
        "clip_index": 1, "start_sec": 0.0, "end_sec": 5.0, "duration_sec": 5.0,
        "length_bucket": "core", "is_consecutive": False, "prev_id": None,
        "hnr": 0.70, "periodicity": 0.90, "snr_proxy_db": 30.0, "bandwidth_khz": 15.0,
        "music_max": 0.01, "fx_max": 0.02, "spk_sim": 0.92, "purity": 0.91,
        "asr_logprob": -0.1, "cps": 12.0, "lead_breath_ms": 0.0, "style": "conversational",
        "license_tier": "tier_a_owned_clean", "license_note": "cc-by",
        "audio_path": "recordings/pod_ep1/audio/00001.flac", "text": "سلام",
    }]
    speakers = [{
        "speaker_id": "pod:spk_m01", "gender": "M", "gender_source": "auto_f0",
        "median_f0_hz": 115.0, "sessions_count": 1, "review_min": 0.08, "share": 1.0,
        "review_clips": 1, "buckets": {"short": 0, "core": 1, "long": 0},
        "consecutive_pairs": 0, "mean_hnr": 0.70, "mean_snr_db": 30.0, "recordings": ["pod:ep1"],
    }]
    _export_batch_csvs(tmp_path, manifest, speakers)
    for fn in ("clips.csv", "speakers.csv", "recordings.csv"):
        with (tmp_path / fn).open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1

    # 2. Cross-machine speaker registry merge (PC + Kaggle)
    v1 = np.zeros(512, np.float32); v1[0] = 1.0
    v2 = np.zeros(512, np.float32); v2[1] = 1.0
    loc_p, rem_p = tmp_path / "loc.npz", tmp_path / "rem.npz"
    _save_speaker_registry(loc_p, {"pod:spk_m01": {"centroid": v1, "count": 10, "gender": "M", "gender_source": "auto_f0", "members": {"pod:ep1#0"}, "shows": {"show_a"}}})
    _save_speaker_registry(rem_p, {"pod:spk_f01": {"centroid": v2, "count": 15, "gender": "F", "gender_source": "auto_f0", "members": {"pod:ep2#0"}, "shows": {"show_b"}}})
    _merge_registries(loc_p, rem_p)
    merged = _load_speaker_registry(loc_p)
    assert set(merged.keys()) == {"pod:spk_m01", "pod:spk_f01"}

    # 3. Dual-T4 duration balancer
    fake_rows = [
        {"file": "a.mp3", "duration_sec": "3600"},
        {"file": "b.mp3", "duration_sec": "3000"},
        {"file": "c.mp3", "duration_sec": "2400"},
        {"file": "d.mp3", "duration_sec": "1800"},
    ]
    shards = balance_shards(fake_rows, 2)
    assert len(shards) == 2
    assert set(shards[0]) | set(shards[1]) == {"a.mp3", "b.mp3", "c.mp3", "d.mp3"}
    assert set(shards[0]) & set(shards[1]) == set()



