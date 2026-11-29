"""Table of a wave's results (one line per run), from runs/<name>/samples/*.json and log.csv.

Usage: python scripts/summarize_wave.py configs/W1.tsv [--out results/W1/summary.md]
Prints a Markdown table; with --out also writes it and a summary.json next to it.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from lro.config import read_wave
from lro.training import RUNS_DIR


def fmt_xi(s: dict, k: str = "xi") -> str:
    if s.get(k) is None:
        return "n/a"
    c = s[f"{k}_censored"]
    if c == "above":
        v = f"≥ {s[k]:.0f}"
    elif c == "below":
        v = f"≤ {s[k]:.0f}"
    else:
        v = f"{s[k]:.0f} [{s[f'{k}_ci'][0]:.0f}, {s[f'{k}_ci'][1]:.0f}]"
    return v + (" †" if s.get(f"{k}_unreliable") else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wave")
    ap.add_argument("--out")
    args = ap.parse_args()
    rows, raw = [], []
    for cfg in read_wave(args.wave):
        run = RUNS_DIR / cfg.name
        jsons = sorted((run / "samples").glob("*.json"), key=lambda p: p.stat().st_mtime)
        log = list(csv.DictReader(open(run / "log.csv"))) if (run / "log.csv").exists() else []
        last = log[-1] if log else {}
        val = [r["val_loss"] for r in log if r.get("val_loss")]
        s = json.loads(jsons[-1].read_text()) if jsons else {}
        raw.append({"run": cfg.name, "step": last.get("step"), **s})
        rows.append([cfg.family, "U-Net" if cfg.receptive_field is None else str(cfg.receptive_field),
                     cfg.objective, str(cfg.seed), last.get("step", "-"),
                     val[-1] if val else "-",
                     f"{s['count_ratio']:.3f}" if s else "-",
                     f"{100 * s['clean_fraction']:.1f} %" if s else "-",
                     f"{s['sigma_loc_a']:.3f}" if s.get("sigma_loc_a") is not None else "-",
                     fmt_xi(s) if s else "-", fmt_xi(s, "xi08") if s else "-"])
    head = ["Famille", "R (px)", "Méthode", "Seed", "Pas", "Perte val", "Points / données",
            "Taches propres", "σ_loc (a)", "ξ_1/2 (px)", "ξ_0.8 (px)"]
    md = "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                   + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"
    print(md)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md)
        out.with_suffix(".json").write_text(json.dumps(raw, indent=2))


if __name__ == "__main__":
    main()
