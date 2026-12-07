#!/usr/bin/env python3
"""Generate CAD STLs (peripheral + neck) and run automated design-rule checks."""

from __future__ import annotations

import json
from pathlib import Path

from phantom.geometry import export_phantom_stls, load_design_config
from phantom.rules import evaluate_design_rules, render_fit_report


def main() -> int:
    configs = [
        Path("configs/design_peripheral.yaml"),
        Path("configs/design_neck.yaml"),
    ]
    cad_dir = Path("reports/cad")
    cad_summaries = {}
    rule_reports = []

    for cfg_path in configs:
        cfg = load_design_config(cfg_path)
        name = cfg["phantom_name"]
        print(f"[CAD] Building {name} from {cfg_path}...")
        cad_summaries[name] = export_phantom_stls(cfg_path, cad_dir)
        results = evaluate_design_rules(cfg)
        rule_reports.append((name, results))

    fit_path = Path("reports/fit_report.md")
    ok = render_fit_report(rule_reports, fit_path)
    (cad_dir / "cad_summary.json").write_text(json.dumps(cad_summaries, indent=2) + "\n", encoding="utf-8")
    print(f"[DRC] Wrote {fit_path} (overall={'PASS' if ok else 'FAIL'})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
