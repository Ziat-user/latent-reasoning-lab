#!/usr/bin/env python3
"""
Phase 3 合成データ生成器: 言語指示つきニュアンス転写

お手本モーション (32x2) のニュアンス（Phase 2 と同じ連続パラメータ）を、言語指示で部分的に
編集してから、新しい始点・終点へ転写したターゲット軌道を生成する。

  入力: ref_traj（編集前パラメータで生成）, instruction（自然言語）, target_start, target_goal
  出力: target_traj（編集後パラメータで、ターゲット始点・終点に生成）

汎化を測るため、指示の「言い回し」と「組み合わせ」を学習用・検証用・本番用に分ける。
  - split=iid  : 学習と同じ言い回し・同じ組み合わせ
  - split=para : 学習で見ていない言い回し（val と heldout で別の言い回し）
  - split=comp : 学習で見ていない 2 操作の組み合わせ（val と heldout で別の組み合わせ）

参照値として、指示を無視した場合の軌道 no_edit_traj（編集前パラメータでターゲットに生成）も出力する。
"""

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PARAM_RANGES = {
    "ease_in": (0.4, 3.5),
    "accel_shift": (0.2, 0.8),
    "overshoot": (0.0, 0.28),
    "wobble_amp": (0.0, 0.14),
    "wobble_freq": (1.0, 4.0),
    "arc_bend": (-0.35, 0.35),
}


def clip(name: str, v: float) -> float:
    lo, hi = PARAM_RANGES[name]
    return round(float(min(hi, max(lo, v))), 4)


# ---------------------------------------------------------------------------
# 軌道生成（Phase 2 の gen_motion.py と同一）
# ---------------------------------------------------------------------------
def synthesize_trajectory(
    start: Tuple[float, float],
    goal: Tuple[float, float],
    params: Dict[str, float],
    num_frames: int = 32,
) -> List[List[float]]:
    t = np.linspace(0.0, 1.0, num_frames, dtype=np.float64)
    p = params["ease_in"]
    c = params["accel_shift"]
    s = np.where(
        t < c,
        c * np.power(np.clip(t / max(c, 1e-4), 0.0, 1.0), p),
        1.0 - (1.0 - c) * np.power(np.clip((1.0 - t) / max(1.0 - c, 1e-4), 0.0, 1.0), max(0.5, 2.2 - 0.3 * p)),
    )
    overshoot = params["overshoot"]
    bounce = overshoot * np.sin(np.pi * np.power(t, 1.8) * 2.0) * np.power(t, 2.5) * (1.0 - t) * 4.0
    s_total = s + bounce
    s_total[0] = 0.0
    s_total[-1] = 1.0

    dx = goal[0] - start[0]
    dy = goal[1] - start[1]
    length = math.hypot(dx, dy) + 1e-6
    nx, ny = -dy / length, dx / length
    envelope = np.sin(np.pi * t)
    lateral = (
        params["arc_bend"] * envelope
        + params["wobble_amp"] * envelope * np.sin(2.0 * np.pi * params["wobble_freq"] * t + params["wobble_phase"])
    ) * length
    xs = start[0] + dx * s_total + nx * lateral
    ys = start[1] + dy * s_total + ny * lateral
    return [[round(float(x), 5), round(float(y), 5)] for x, y in zip(xs, ys)]


def describe_nuance_text(params: Dict[str, float]) -> str:
    """text_bridge 用の粗いキャプション（Phase 2 と同一）"""
    ease = "strong pause" if params["ease_in"] > 2.2 else ("moderate ease-in" if params["ease_in"] > 1.2 else "quick start")
    timing = "early surge" if params["accel_shift"] < 0.4 else ("late surge" if params["accel_shift"] > 0.6 else "mid surge")
    over = "large overshoot" if params["overshoot"] > 0.16 else ("slight overshoot" if params["overshoot"] > 0.06 else "no overshoot")
    wob = "strong wobble" if params["wobble_amp"] > 0.08 else ("subtle rhythm" if params["wobble_amp"] > 0.03 else "smooth line")
    arc = "left arc" if params["arc_bend"] > 0.12 else ("right arc" if params["arc_bend"] < -0.12 else "straight path")
    return f"{ease}, {timing}, {over}, {wob}, {arc}"


# ---------------------------------------------------------------------------
# 編集操作: (グループ, 適用可能条件, 編集関数)
#   同じグループ（同じパラメータ系）の操作は 1 つの指示の中で併用しない
# ---------------------------------------------------------------------------
OPS = {
    "pause_stronger": ("pause", lambda p: p["ease_in"] < 2.6, lambda p: {"ease_in": clip("ease_in", p["ease_in"] * 1.6 + 0.3)}),
    "pause_weaker": ("pause", lambda p: p["ease_in"] > 1.2, lambda p: {"ease_in": clip("ease_in", p["ease_in"] * 0.5)}),
    "surge_earlier": ("surge", lambda p: p["accel_shift"] > 0.4, lambda p: {"accel_shift": clip("accel_shift", p["accel_shift"] - 0.2)}),
    "surge_later": ("surge", lambda p: p["accel_shift"] < 0.6, lambda p: {"accel_shift": clip("accel_shift", p["accel_shift"] + 0.2)}),
    "overshoot_more": ("overshoot", lambda p: p["overshoot"] < 0.16, lambda p: {"overshoot": clip("overshoot", p["overshoot"] + 0.12)}),
    "overshoot_remove": ("overshoot", lambda p: p["overshoot"] > 0.08, lambda p: {"overshoot": 0.0}),
    "wobble_stronger": ("wobble", lambda p: p["wobble_amp"] < 0.08, lambda p: {"wobble_amp": clip("wobble_amp", p["wobble_amp"] + 0.06)}),
    "wobble_remove": ("wobble", lambda p: p["wobble_amp"] > 0.04, lambda p: {"wobble_amp": 0.0}),
    "wobble_faster": ("wobble", lambda p: p["wobble_amp"] > 0.04 and p["wobble_freq"] < 2.8, lambda p: {"wobble_freq": clip("wobble_freq", p["wobble_freq"] + 1.2)}),
    "arc_flip": ("arc", lambda p: abs(p["arc_bend"]) > 0.12, lambda p: {"arc_bend": clip("arc_bend", -p["arc_bend"])}),
    "arc_straighten": ("arc", lambda p: abs(p["arc_bend"]) > 0.12, lambda p: {"arc_bend": 0.0}),
}

# 言い回し: 各操作 8 通り。先頭 4 = 学習用, 次の 2 = 検証 (val_para) 用, 最後の 2 = 本番 (heldout para) 用
PHRASES = {
    "pause_stronger": [
        "make the pause at the start stronger", "hold back longer before moving", "add a longer wind-up at the beginning",
        "exaggerate the initial hesitation", "let it linger more before it gets going", "delay the take-off with a heavier anticipation",
        "give the start a more dramatic beat of stillness", "make it wait noticeably longer before setting off",
    ],
    "pause_weaker": [
        "make the start snappier", "cut down the pause at the beginning", "start moving right away with less hesitation",
        "reduce the wind-up before the motion", "get going promptly instead of lingering", "trim the anticipation at the outset",
        "drop most of the hesitation up front", "launch quickly without much of a hold",
    ],
    "surge_earlier": [
        "make the burst of speed happen earlier", "accelerate sooner", "move the surge toward the beginning",
        "bring the quick part forward in time", "have it speed up at an earlier moment", "shift the rush closer to the start",
        "let the acceleration kick in earlier", "put the fast stretch nearer the beginning",
    ],
    "surge_later": [
        "make the burst of speed happen later", "accelerate later", "move the surge toward the end",
        "push the quick part back in time", "have it speed up at a later moment", "shift the rush closer to the finish",
        "let the acceleration kick in later", "put the fast stretch nearer the end",
    ],
    "overshoot_more": [
        "add more overshoot at the end", "make it overshoot the target more", "exaggerate the bounce past the goal",
        "let it fly past the end point further before settling", "give the landing a bigger overrun", "make the arrival swing beyond the goal more",
        "increase how far it sails past the destination", "amplify the rebound at the finish",
    ],
    "overshoot_remove": [
        "remove the overshoot", "stop exactly at the target without bouncing", "make it land cleanly with no overrun",
        "get rid of the bounce at the end", "settle onto the goal without passing it", "eliminate the swing past the destination",
        "arrive precisely with zero rebound", "kill the overrun at the finish",
    ],
    "wobble_stronger": [
        "make the side-to-side wobble stronger", "add more sway along the way", "increase the lateral shaking",
        "exaggerate the wiggle during the motion", "let it weave more from side to side", "boost the rhythmic swaying",
        "make the path jitter sideways more noticeably", "give the movement a heavier oscillation",
    ],
    "wobble_remove": [
        "remove the wobble", "make the motion smooth without swaying", "get rid of the side-to-side shaking",
        "stop the wiggle along the path", "keep it steady with no weaving", "eliminate the lateral oscillation",
        "smooth out the jitter completely", "travel without any rhythmic sway",
    ],
    "wobble_faster": [
        "make the wobble faster", "speed up the side-to-side rhythm", "increase the frequency of the sway",
        "make the wiggle more rapid", "let it weave back and forth more quickly", "quicken the oscillation",
        "tighten the rhythm of the swaying", "make the jitter flicker at a higher rate",
    ],
    "arc_flip": [
        "curve to the other side", "flip the direction of the arc", "mirror the bend of the path",
        "make it bow the opposite way", "reverse which side the path bulges toward", "swap the curvature to the other side",
        "bend the route the other way around", "turn the arc inside out",
    ],
    "arc_straighten": [
        "straighten the path", "remove the curve", "make it travel in a straight line",
        "flatten out the arc", "take the direct route without bowing", "eliminate the bend in the path",
        "go straight instead of curving", "iron out the curvature",
    ],
}
KEEP_PHRASES = [
    "keep the motion exactly as it is", "copy the nuance without changes", "reproduce the same feel",
    "leave the style untouched", "transfer it unchanged", "preserve every detail of the timing",
    "do not alter the character of the motion", "carry the style over as is",
]
PHRASE_SLICES = {"train": slice(0, 4), "val": slice(4, 6), "heldout": slice(6, 8)}

GROUPS = ["pause", "surge", "overshoot", "wobble", "arc"]
ALL_PAIRS = [(a, b) for i, a in enumerate(GROUPS) for b in GROUPS[i + 1 :]]
COMP_PAIRS = {
    "val": [("pause", "wobble"), ("surge", "arc")],
    "heldout": [("overshoot", "arc"), ("pause", "surge")],
}
TRAIN_PAIRS = [p for p in ALL_PAIRS if p not in COMP_PAIRS["val"] and p not in COMP_PAIRS["heldout"]]

CONNECTORS = ["{a}, and {b}", "{a}. Also, {b}", "{a}; {b}"]


def sentence(text: str) -> str:
    return text[0].upper() + text[1:] + "."


def sample_params(rng: random.Random) -> Dict[str, float]:
    return {
        "ease_in": round(rng.uniform(0.5, 3.2), 4),
        "accel_shift": round(rng.uniform(0.25, 0.75), 4),
        "overshoot": round(rng.uniform(0.0, 0.25), 4),
        "wobble_amp": round(rng.uniform(0.0, 0.13), 4),
        "wobble_freq": round(rng.uniform(1.0, 3.8), 4),
        "wobble_phase": round(rng.uniform(0.0, 2.0 * math.pi), 4),
        "arc_bend": round(rng.uniform(-0.32, 0.32), 4),
    }


def pick_op(group: str, params: Dict[str, float], rng: random.Random):
    cands = [name for name, (g, ok, _) in OPS.items() if g == group and ok(params)]
    return rng.choice(cands) if cands else None


def generate_sample(idx: int, rng: random.Random, split: str, phrase_set: str, kind: str) -> Dict:
    """kind: keep | single | pair（pair は split に応じた組み合わせ集合から選ぶ）"""
    while True:
        params = sample_params(rng)
        if kind == "keep":
            ops = []
        elif kind == "single":
            group = rng.choice(GROUPS)
            op = pick_op(group, params, rng)
            ops = [op] if op else None
        else:
            pairs = TRAIN_PAIRS if split in ("train", "iid", "para") else COMP_PAIRS[phrase_set]
            ga, gb = rng.choice(pairs)
            oa, ob = pick_op(ga, params, rng), pick_op(gb, params, rng)
            ops = [oa, ob] if oa and ob else None
        if ops is not None:
            break

    phrase_slice = PHRASE_SLICES["train" if split in ("train", "iid", "comp") else phrase_set]
    if not ops:
        instruction = sentence(rng.choice(KEEP_PHRASES[phrase_slice]))
    else:
        texts = [rng.choice(PHRASES[op][phrase_slice]) for op in ops]
        rng.shuffle(texts)
        if len(texts) == 1:
            instruction = sentence(texts[0])
        else:
            instruction = sentence(rng.choice(CONNECTORS).format(a=texts[0], b=texts[1]))

    edited = dict(params)
    for op in ops:
        edited.update(OPS[op][2](params))

    ref_start = (round(rng.uniform(0.1, 0.4), 3), round(rng.uniform(0.1, 0.9), 3))
    ref_goal = (round(rng.uniform(0.6, 0.9), 3), round(rng.uniform(0.1, 0.9), 3))
    tgt_start = (round(rng.uniform(0.05, 0.95), 3), round(rng.uniform(0.05, 0.95), 3))
    while True:
        tgt_goal = (round(rng.uniform(0.05, 0.95), 3), round(rng.uniform(0.05, 0.95), 3))
        if math.hypot(tgt_goal[0] - tgt_start[0], tgt_goal[1] - tgt_start[1]) > 0.35:
            break

    return {
        "id": f"{split}_{idx:05d}",
        "split": split,
        "instruction": instruction,
        "ops": ops,
        "nuance_caption": describe_nuance_text(params),
        "ref_traj": synthesize_trajectory(ref_start, ref_goal, params),
        "target_start": list(tgt_start),
        "target_goal": list(tgt_goal),
        "target_traj": synthesize_trajectory(tgt_start, tgt_goal, edited),
        "no_edit_traj": synthesize_trajectory(tgt_start, tgt_goal, params),
        "params": params,
        "params_edited": edited,
    }


KIND_WEIGHTS = {
    "train": [("keep", 0.1), ("single", 0.45), ("pair", 0.45)],
    "iid": [("keep", 0.1), ("single", 0.45), ("pair", 0.45)],
    "para": [("keep", 0.1), ("single", 0.45), ("pair", 0.45)],
    "comp": [("pair", 1.0)],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=["train", "iid", "para", "comp"])
    parser.add_argument("--phrase_set", default="train", choices=["train", "val", "heldout"],
                        help="para/comp で使う言い回し・組み合わせの集合（val か heldout）")
    parser.add_argument("--num_samples", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.split in ("para", "comp") and args.phrase_set == "train":
        parser.error("--split para/comp requires --phrase_set val or heldout")

    rng = random.Random(args.seed)
    kinds, weights = zip(*KIND_WEIGHTS[args.split])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for i in range(args.num_samples):
            kind = rng.choices(kinds, weights=weights)[0]
            f.write(json.dumps(generate_sample(i, rng, args.split, args.phrase_set, kind), ensure_ascii=False) + "\n")
    print(f"[gen_instructed_motion] {args.split}/{args.phrase_set}: {args.num_samples} samples -> {out}")


if __name__ == "__main__":
    main()
