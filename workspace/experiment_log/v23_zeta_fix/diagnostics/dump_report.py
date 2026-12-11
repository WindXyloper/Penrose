#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 report.json 里本轮 9 条红判据的关键数字全部摊开（只读，不改任何结果）。"""
import json
import sys

PATH = r"F:\Penrose\workspace\experiment_log\v23_zeta_fix\report.json"
with open(PATH, "r", encoding="utf-8") as f:
    d = json.load(f)


def detail(group: str) -> dict:
    return {c["name"]: c.get("detail", {}) for c in d[group].get("checks", [])}


g1, g2, g3, g4 = detail("g6_1"), detail("g6_2"), detail("g6_3"), detail("g6_4")
print("== g6_1 compile ==")
print(json.dumps(g1["g6_1_atlas_compile_exact_and_fast"], ensure_ascii=False, indent=1))
print("== g6_1 transductive ==")
print(json.dumps(g1["g6_1_transductive_generalization_beats_baselines"], ensure_ascii=False, indent=1))
print("== g6_1 inductive ==")
print(json.dumps({k: v for (k, v) in g1["g6_1_inductive_coldstart_s3_generalization"].items()
                  if k != "refined_sample"}, ensure_ascii=False, indent=1))
print("== g6_1 version/hoax ==")
vh = g1["g6_1_versioned_semilattice_and_hoax_debunking"]
print(json.dumps({"version": vh.get("version"), "version_small": vh.get("version_small_modules"),
                  "committed": vh.get("committed_domains"), "control": vh.get("control_domain"),
                  "known": vh.get("num_known_entities_in_hoax"),
                  "hoax_suspicious": vh.get("hoax", {}).get("suspicious"),
                  "hoax_control": vh.get("hoax", {}).get("control"),
                  "sep": vh.get("hoax", {}).get("separation_ratio")},
                 ensure_ascii=False, indent=1))
print("== g6_2 ==")
for name, det in g2.items():
    print(name, json.dumps(det, ensure_ascii=False)[:400])
print("== g6_3 ==")
print("A", json.dumps(g3["g6_3_unseen_work_style_attribution"], ensure_ascii=False))
print("B", json.dumps({k: g3["g6_3_style_unbound_from_objects"][k] for k in
                       ("style_ratio_meso_macro", "micro_ratio", "object_trap_accuracy",
                        "num_object_traps", "num_object_misled")}, ensure_ascii=False))
c = g3["g6_3_bidirectional_gravitational_inversion"]
print("C", json.dumps({k: c.get(k) for k in ("accuracy", "mean_energy_init", "mean_energy_final",
                                             "mean_energy_ratio", "coord_nearest_accuracy",
                                             "mean_displacement_norm")}, ensure_ascii=False))
print("C.margins", json.dumps(c.get("observation_margins"), ensure_ascii=False)[:700])
print("C.field", json.dumps(c.get("forward_field", {}).get("signature_diagnostics"),
                            ensure_ascii=False)[:900])
print("== g6_4 ==")
print("INV", json.dumps(g4["g6_4_json_wrapper_content_invariance"], ensure_ascii=False))
print("ADV", json.dumps(g4["g6_4_adversarial_json_header_immunity"], ensure_ascii=False))
print("FMT", json.dumps({k: g4["g6_4_zero_filter_format_awareness"][k] for k in
                         ("format_accuracy", "per_class_recall", "vacuum_ratio_plain",
                          "query_bus_strictly_orthogonal", "field_stats")}, ensure_ascii=False))
sys.stdout.flush()
