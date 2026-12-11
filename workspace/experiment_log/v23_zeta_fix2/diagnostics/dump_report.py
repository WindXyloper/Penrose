#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 v23_zeta_fix2/report.json 的全部判据数字压成一份紧凑摘要（只读）。"""
import json
import sys

PATH = r"F:\Penrose\workspace\experiment_log\v23_zeta_fix2\report.json"
d = json.load(open(PATH, encoding="utf-8"))
print("checks_passed", d.get("checks_passed"), "/", d.get("checks_total"), "gate", d.get("gate_rc"))
for g in ("g6_1", "g6_2", "g6_3", "g6_4"):
    for c in d[g].get("checks", []):
        det = dict(c.get("detail") or {})
        keep = {}
        for k, v in det.items():
            if isinstance(v, (int, float, str, bool)) or v is None:
                keep[k] = v
        print(f"[{g}] {c['name']} = {c['pass']}")
        print("   ", json.dumps(keep, ensure_ascii=False, sort_keys=True)[:1200])
c1 = [c for c in d["g6_1"]["checks"] if c["name"] == "g6_1_atlas_compile_exact_and_fast"][0]["detail"]
print("COMPILE collapsed_u_count", c1.get("collapsed_u_count"),
      "keys", c1.get("num_superposed_keys"), "constraints", c1.get("num_constraints"),
      "rel_err", c1.get("rel_err"), "components", c1.get("num_components"))
print("COMPONENTS", json.dumps(c1.get("component_rel_errs") or [], ensure_ascii=False)[:1500])
g4 = [c for c in d["g6_4"]["checks"] if c["name"] == "g6_4_adversarial_json_header_immunity"][0]["detail"]
print("XML_ATTR", json.dumps(g4.get("drift_attribution_xml_log") or {}, ensure_ascii=False)[:800])
g3 = [c for c in d["g6_3"]["checks"] if c["name"] == "g6_3_bidirectional_gravitational_inversion"][0]["detail"]
print("INV", json.dumps({k: g3.get(k) for k in
                         ("accuracy", "accuracy_single_start", "num_starts", "mean_energy_ratio",
                          "num_discriminative_feats", "coord_nearest_accuracy")},
                        ensure_ascii=False))
print("MARGINS", json.dumps({k: (g3.get("observation_margins") or {}).get(k) for k in
                             ("mean_distance_to_true_author", "mean_distance_to_wrong_authors",
                              "margin_wrong_minus_true", "num_observations")}, ensure_ascii=False))
f3 = [c for c in d["g6_3"]["checks"] if c["name"] == "g6_3_unseen_work_style_attribution"][0]["detail"]
print("ATTR", json.dumps({k: f3.get(k) for k in ("accuracy", "per_class_recall", "luxun_recall")},
                         ensure_ascii=False))
tr = [c for c in d["g6_3"]["checks"] if c["name"] == "g6_3_style_unbound_from_objects"][0]["detail"]
print("TRAP", json.dumps({k: tr.get(k) for k in
                          ("style_ratio_meso_macro", "object_trap_accuracy", "num_object_traps",
                           "num_object_misled")}, ensure_ascii=False))
f4 = [c for c in d["g6_4"]["checks"] if c["name"] == "g6_4_zero_filter_format_awareness"][0]["detail"]
print("FMT", json.dumps({k: f4.get(k) for k in
                         ("format_accuracy", "per_class_recall", "vacuum_ratio_plain",
                          "query_bus_strictly_orthogonal")}, ensure_ascii=False))
sys.stdout.flush()
