"""Generate expressive English self-replay clips directly from stock Caramel-2 (Apache-2.0).

Mixing ~10% Caramel-2 self-replay clips (covering all 6 tones, <p:200/500/900> pauses,
hesitations, and laughs) into Persian fine-tuning prevents catastrophic forgetting of
Caramel-2's delivery styles and preserves clean Persian-English code-switching.

Runs natively on Apple Silicon MLX (macOS) or via PyTorch on CUDA (Kaggle/Vast).
Outputs WAVs + metadata.jsonl directly consumable by `data/extract_latents.py --sources local`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

REPLAY_TEMPLATES: List[Tuple[str, str]] = [
    # normal
    ("normal", "Hey, um... I just wanted to check in and see how the project is going."),
    ("normal", "Wait, hold on, <p:500> let me pull up the numbers on my screen real quick."),
    ("normal", "Honestly, that makes a lot of sense, and I think we should go with it."),
    ("normal", "So, <p:200> basically the way it works is pretty simple once you try it."),
    ("normal", "Yeah, I... I totally forgot to mention that part during our morning call."),
    ("normal", "Look, we don't have to rush this, <p:500> we have plenty of time until Friday."),
    ("normal", "Actually, let me double check the address before you head out the door."),
    ("normal", "That coffee shop down the street? Oh, their espresso is seriously unbeatable."),
    # thinking
    ("thinking", "Hmm... <p:500> let me think about that for a second, because there's a catch."),
    ("thinking", "Wait a minute... <p:500> if we swap those two steps, wouldn't it run twice as fast?"),
    ("thinking", "I'm not completely sure yet, <p:900> maybe we should test a smaller batch first."),
    ("thinking", "Well... <p:200> on one hand it's cleaner, on the other hand it adds a little latency."),
    ("thinking", "Hold on, <p:500> where did I put that notebook? Oh, right next to the keyboard."),
    ("thinking", "You know what, <p:500> that actually reminds me of something we tried last winter."),
    # happy
    ("happy", "Oh, that is amazing news! I am so genuinely happy for you, you earned this!"),
    ("happy", "Haha, no way! I can't believe you actually remembered my favorite bakery!"),
    ("happy", "What a gorgeous morning! Let's grab two lattes and walk through the park."),
    ("happy", "I'm smiling ear to ear right now, honestly this made my entire week!"),
    ("happy", "Welcome back! <p:200> It feels so good to have everyone together in one room again."),
    ("happy", "That turned out even better than I dreamed, thank you so much for helping!"),
    # excited
    ("excited", "Wait, stop everything! <p:200> Come look at this screen right now, it actually worked!"),
    ("excited", "Oh my goodness, we did it! That's the cleanest result we've ever gotten!"),
    ("excited", "No way, seriously?! <p:200> Tell me every single detail from the very beginning!"),
    ("excited", "Yes! Look at those numbers dropping, this is going to be incredible!"),
    ("excited", "Pack your bags right now, we just got the last two tickets for tonight!"),
    # serious
    ("serious", "Listen carefully. <p:500> We cannot afford a single mistake on this deployment."),
    ("serious", "I need you to review every line of that report before five o'clock today."),
    ("serious", "The situation is much more delicate than it looks on the surface."),
    ("serious", "Please pay close attention to the warning lights before you flip the main switch."),
    ("serious", "This is a permanent change, <p:500> so make sure you have a verified backup first."),
    # shout
    ("shout", "Hey! Can you hear me over there?! <p:200> Grab the blue bag, the train is leaving!"),
    ("shout", "Watch out! Step back from the curb, that truck isn't slowing down!"),
    ("shout", "Over here! <p:200> By the main gate, wave if you can see me!"),
    ("shout", "Hold the elevator! Please hold the door, I'm right around the corner!"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Caramel-2 English 6-tone replay clips (MLX)")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights/caramel-2"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/replay_en"))
    parser.add_argument("--count", type=int, default=200, help="Total replay clips to generate")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--best-of", type=int, default=1)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = args.weights_dir.resolve()
    sys.path.insert(0, str(weights_dir))
    from caramel import CaramelEngine, VOICES  # noqa: E402

    engine = CaramelEngine(weights_dir)
    meta_path = out_dir / "metadata.jsonl"

    with meta_path.open("w", encoding="utf-8") as mf:
        for i in range(args.count):
            tone, text = REPLAY_TEMPLATES[i % len(REPLAY_TEMPLATES)]
            voice = VOICES[i % len(VOICES)]
            seed = args.seed + i
            wav_path = out_dir / f"replay_{i:05d}.wav"
            saved_path, dur, took = engine.generate(
                text,
                voice=voice,
                style=tone,
                seed=seed,
                steps=args.steps,
                best_of=args.best_of,
                output=wav_path,
            )
            row = {
                "id": f"replay_{i:05d}",
                "source": "caramel2_replay",
                "speaker": voice,
                "lang": "en",
                "style": tone,
                "text": text,
                "audio_path": saved_path.name,
                "dur": round(dur, 3),
            }
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")
            mf.flush()
            if (i + 1) % 10 == 0 or i + 1 == args.count:
                print(f"[replay] {i + 1}/{args.count} ({voice}, {tone}, {dur:.2f}s in {took:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
