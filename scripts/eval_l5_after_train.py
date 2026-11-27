"""Compare the freshly trained L5 checkpoint against the 16,500-step baseline.

Evaluation is the 120-reaction prefix of Blind300 with identical code, reranker and
search budget; only the macro-transformer checkpoint differs, so the delta is
attributable to the extra training. Run after training finishes.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\auto_study_guideance_c_backup\orgchem_mech")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch

import orgchem_mech.chem.l5_macro_transformer as l5
from eval_multi_blind_suites import eval_suite

VOCAB = ROOT / "models" / "l5_macro_vocab.json"
SUITE = ROOT / "data" / "splits" / "blind_test_300.jsonl"
CKPTS = [
    ("step16500_baseline", ROOT / "models" / "l5_macro_transformer_149m_step16500_backup.pt"),
    ("newly_trained", ROOT / "models" / "l5_macro_transformer_149m.pt"),
]


def load(path: Path) -> dict:
    vocab = l5.SmilesVocab.load(VOCAB)
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    model = l5.MacroReactionTransformer(vocab_size=len(vocab), dropout=0.0, **ck["config"])
    model.load_state_dict(ck["model_state"])
    dev = torch.device("cuda")
    model = model.to(dev, dtype=torch.bfloat16).eval()
    l5._L5_MODEL, l5._L5_VOCAB, l5._L5_DEVICE, l5._L5_LOADED = model, vocab, dev, True
    return {"step": int(ck.get("step", -1)), "val_loss": round(float(ck.get("val_loss", -1)), 6)}


def main() -> None:
    results = {}
    for tag, path in CKPTS:
        if not path.exists():
            print(f"[skip] {tag}: {path} missing")
            continue
        meta = load(path)
        t0 = time.perf_counter()
        r = eval_suite(SUITE, beam_search_only=True, max_items=120)
        r["wall_s"] = round(time.perf_counter() - t0, 1)
        results[tag] = {**meta, **r}
        print(
            f"[{tag}] l5_step={meta['step']} val_loss={meta['val_loss']} | "
            f"Top-1 {r['top1']}/{r['n']} = {r['top1_pct']}% | "
            f"Top-4 {r['top4']}/{r['n']} = {r['top4_pct']}% | "
            f"gate {r['mech_gate_pct']}% | {r['wall_s']}s",
            flush=True,
        )

    if len(results) == 2:
        a = results["step16500_baseline"]
        b = results["newly_trained"]
        d1 = b["top1_pct"] - a["top1_pct"]
        d4 = b["top4_pct"] - a["top4_pct"]
        verdict = "IMPROVED" if d1 > 0 else ("TIE" if d1 == 0 else "WORSE")
        print(f"delta Top-1 {d1:+.2f} pp | delta Top-4 {d4:+.2f} pp -> {verdict}", flush=True)
        if b["top1"] > 61:
            print("gate: Top-1 above 61/120 -> run the full 918-reaction three-seed evaluation", flush=True)
        else:
            print("gate: Top-1 not above 61/120 -> hold the manuscript numbers at 34.10%", flush=True)

    out = ROOT / "out" / "tmp" / "eval_after_train.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved -> {out}", flush=True)


if __name__ == "__main__":
    main()