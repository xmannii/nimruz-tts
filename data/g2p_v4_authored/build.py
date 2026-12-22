"""Build private candidate files locally. No model, audio downloads or external APIs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_OUT = ROOT / "outputs/g2p_v4_authored"
PHONES = frozenset("aAeiou bptsjChxdzrZSqfkglmnvy")
MARKED = re.compile(r"^([^\[\]]*)\[([^\[\]]+)\]([^\[\]]*)$")


def require(test, detail):
    if not test:
        raise ValueError(str(detail))


def norm(s):
    s = unicodedata.normalize("NFKC", s).translate(str.maketrans("كي", "کی"))
    return "".join(ch for ch in s.casefold() if ch.isalnum())


def read_source(name):
    path = HERE / (name + ".psv")
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        fields = line.split("|")
        require(all(f and f.strip() == f for f in fields), (path, index))
        yield f"{name}.psv#{index}", fields


def phones_ok(s):
    return bool(s) and not (set(s) - PHONES) and " ".join(s.split()) == s


def parse(marked):
    m = MARKED.fullmatch(marked)
    require(m, marked)
    left, word, right = m.groups()
    start = len(left)
    require(word.strip() == word and word, marked)
    return left + word + right, {"start": start, "end": start + len(word), "text": word}


def info(task, group, origin, sentence):
    key = hashlib.sha256((task + "\n" + sentence).encode()).hexdigest()[:16]
    return dict(id="fa4-" + key, task=task, family=group, source="codex_authored_v1",
                origin=origin, human_verified=False, split="train_candidate")


def full(task, marked, phones, origin, family=None, link=None):
    sentence, target = parse(marked)
    words, labels = sentence.split(), phones.split()
    require(phones_ok(phones), (origin, phones, set(phones) - PHONES))
    require(len(words) == len(labels), (origin, sentence, phones))
    require(not re.search(r'[A-Za-z0-9۰-۹,،.?!؟]', sentence), (origin, sentence))
    require(" ".join(words) == sentence, origin)
    pos = len(sentence[:target["start"]].split())
    require(words[pos] == target["text"], (origin, target))
    target.update(word_index=pos, phones=labels[pos])
    if link is not None:
        target["ezafe"] = link
    return dict(**info(task, family or task + "/" + target["text"], origin, sentence),
                surface=sentence, phoneme=phones, focus=target)


def pairs(task):
    for origin, columns in read_source(task):
        require(len(columns) == 4, origin)
        a = full(task, columns[0], columns[1], origin)
        b = full(task, columns[2], columns[3], origin)
        x, y = a["focus"], b["focus"]
        require(x["text"] == y["text"] and x["phones"] != y["phones"], origin)
        if task == "ezafe":
            def next_word(row):
                i = row["focus"]["word_index"]
                return row["surface"].split()[i+1]
            require(next_word(a) == next_word(b), origin)
            require(y["phones"] in (x["phones"]+"e", x["phones"]+"ye"), origin)
            x["ezafe"], y["ezafe"] = "none", y["phones"][len(x["phones"]):]
        yield a
        yield b


def span(task, group, marked, reading, origin):
    sentence, target = parse(marked)
    require(phones_ok(reading), (origin, reading, set(reading) - PHONES))
    target["phones"] = reading
    return dict(**info(task, group, origin, sentence), sentence=sentence, focus=target)


def mixed():
    for origin, (stem, base, *phrases) in read_source("mixed"):
        require(len(phrases) == 4 and phones_ok(base), origin)
        vowel = base[-1] in "iAu"
        endings = {"": "", "+": "ye" if vowel else "e", "ها":"hA", "های":"hAye",
                   "هاش":"hAS", "هام":"hAm", "م":"m" if vowel else "am",
                   "مون":"mun" if vowel else "emun", "تون":"tun" if vowel else "etun"}
        for marked in phrases:
            _, focus = parse(marked)
            require(focus["text"].startswith(stem), origin)
            suffix = focus["text"][len(stem):].lstrip("\u200c")
            require(suffix in endings, origin)
            row = span("mixed_suffix", "latin/"+stem.lower(), marked.replace("+]", "]"),
                       base + endings[suffix], origin)
            row["focus"].update(stem=stem, suffix=suffix if suffix != "+" else "",
                                ezafe="ye" if suffix == "های" else endings["+"] if suffix == "+" else "none")
            yield row
    for origin, (topic, phones, *phrases) in read_source("terms"):
        for marked in phrases:
            yield span(topic, "latin/"+norm(parse(marked)[1]["text"]), marked, phones, origin)


def structured_rows():
    if __package__:
        from .structured import FA, cases
    else:
        from structured import FA, cases
    frames = {}
    for origin, (kind, *templates) in read_source("frames"):
        require(kind not in frames and len(templates) == 6, origin)
        frames[kind] = (origin, templates)
    seen = set()
    for i, (kind, raw, spoken, value) in enumerate(cases()):
        seen.add(kind)
        origin, templates = frames[kind]
        for j, frame in enumerate(templates):
            require(frame.count("$") == 1, frame)
            display = raw
            if (i + j) % 2 and kind not in ("ipv4", "version", "gpu", "usd"):
                display = raw.translate(FA).replace(".", "٫")
            sentence, focus = parse(frame.replace("$", "[" + display + "]"))
            focus.update(spoken_fa=spoken, value=value)
            require(not re.search(r"[0-9۰-۹A-Za-z]", spoken), spoken)
            meta = info(kind, f"norm/{kind}/{j+1}", origin, sentence)
            meta["source"] = "codex_composed_v1"
            yield dict(**meta, sentence=sentence, focus=focus, normalized=frame.replace("$", spoken))
    require(seen == set(frames), seen.symmetric_difference(frames))


def reference_sentences():
    files = list((ROOT/"eval").glob("prompts_fa*.jsonl"))
    files += sorted((ROOT/"outputs/g2p_v3_data").glob("*.jsonl"))
    for file in files:
        for line in file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            s = row.get("surface") or row.get("text")
            if s:
                yield str(file.relative_to(ROOT)), norm(s)
    for line in (ROOT/"eval/g2p_checks.tsv").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            yield "eval/g2p_checks.tsv", norm(line.split("\t")[1])


def build(out):
    pools = {"persian_full": [*pairs("ezafe"), *pairs("homographs")], "latin_focus": list(mixed()),
             "structured_norm": list(structured_rows())}
    for name in ("spoken", "narration"):
        for origin, (marked, phones) in read_source(name):
            pools["persian_full"].append(full(name, marked, phones, origin))
    seen, ids = {}, set()
    refs = list(reference_sentences())
    known = {s:name for name,s in refs}
    summary = {"schema":1, "sources_checked":dict(Counter(name for name,_ in refs)), "files":{}}
    for name, rows in pools.items():
        for row in rows:
            s = row.get("sentence") or row["surface"]
            f = row["focus"]
            require(s[f["start"]:f["end"]] == f["text"], row)
            require(row["id"] not in ids, row)
            ids.add(row["id"])
            key = norm(s)
            require(key and key not in seen, (s, seen.get(key)))
            require(key not in known, (s, known.get(key)))
            seen[key] = s
        summary["files"][name] = {"count":len(rows), "tasks":dict(Counter(r["task"] for r in rows))}
    summary["distinct_sentences"] = len(seen)
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in pools.items():
        payload = "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows)
        (out / (name+".jsonl")).write_text(payload, encoding="utf-8")
        summary["files"][name]["sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    report = json.dumps(summary, indent=2, ensure_ascii=False)+"\n"
    (out/"summary.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    build(parser.parse_args().out)
