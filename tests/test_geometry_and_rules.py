from copy import deepcopy
from pathlib import Path

from phantom.geometry import export_phantom_stls, load_design_config, vessel_centerline_depth_mm
from phantom.rules import evaluate_design_rules


def test_vessel_centerline_depth_uses_top_spec():
    assert vessel_centerline_depth_mm({"diameter_mm": 5.0, "depth_to_top_mm": 7.5}) == 10.0


def test_passing_design_rules_for_both_configs():
    for path in (Path("configs/design_peripheral.yaml"), Path("configs/design_neck.yaml")):
        cfg = load_design_config(path)
        results = evaluate_design_rules(cfg)
        statuses = {r.rule_id: r.status for r in results}
        assert all(s in ("PASS", "WARN") for s in statuses.values()), results
        assert statuses["DRC-01"] == "PASS"
        assert statuses["DRC-02"] == "PASS"
        assert statuses["DRC-03"] == "PASS"
        assert statuses["DRC-05"] == "PASS"


def test_failing_design_rules_caught():
    base = load_design_config(Path("configs/design_peripheral.yaml"))

    # Fail DRC-01 (exceeds printer bed)
    c1 = deepcopy(base)
    c1["block"]["length_mm"] = 300.0
    r1 = {r.rule_id: r.status for r in evaluate_design_rules(c1)}
    assert r1["DRC-01"] == "FAIL"

    # Fail DRC-02 (wall margin < 3 mm)
    c2 = deepcopy(base)
    c2["vessels"][0]["depth_to_top_mm"] = 1.0
    r2 = {r.rule_id: r.status for r in evaluate_design_rules(c2)}
    assert r2["DRC-02"] == "FAIL"

    # Fail DRC-03 (needle OD > D/3)
    c3 = deepcopy(base)
    c3["vessels"][0]["diameter_mm"] = 2.0
    r3 = {r.rule_id: r.status for r in evaluate_design_rules(c3)}
    assert r3["DRC-03"] == "FAIL"

    # Fail DRC-04 (attenuation > dynamic range)
    c4 = deepcopy(base)
    c4["acoustics"]["probe_frequency_mhz"] = 25.0
    c4["acoustics"]["attenuation_db_cm_mhz"] = 1.0
    r4 = {r.rule_id: r.status for r in evaluate_design_rules(c4)}
    assert r4["DRC-04"] == "FAIL"


def test_cadquery_stl_export_watertight_and_volume_match(tmp_path: Path):
    for cfg in (Path("configs/design_peripheral.yaml"), Path("configs/design_neck.yaml")):
        meta = export_phantom_stls(cfg, tmp_path)
        for part_name, chk in meta["mesh_checks"].items():
            assert chk["is_watertight"] is True, f"{cfg.name}:{part_name} not watertight"
            assert chk["volume_rel_error"] < 0.01, f"{cfg.name}:{part_name} volume mismatch: {chk}"
