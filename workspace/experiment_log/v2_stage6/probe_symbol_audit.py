#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""临时静态自检（纯 ast，不 import torch）：确认重构未吞掉任何函数定义。"""
from __future__ import annotations

import ast
import os
import sys

ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

EXPECTED = {
    "penrose_v2/wavepacket_layer.py": {
        "module": [
            "canonicalize_unique_samples",
        ],
        "TorusWavepacketLayer": [
            "append_packet",
            "features",
            "forward",
            "field_step",
            "to_dict",
            "from_dict",
            "save",
            "load",
            "strip_training_ledger",
            "_bounded_support_mask",
            "localized_forward",
            "effective_coupling",
            "solve_closed_form",
            "snap_to_torus_lattice",
            "summary",
            "packet_kappa_total",
            "snapshot_params",
            "load_params",
            "_params",
        ],
    },
    "penrose_v2/wavepacket_trainer.py": {
        "module": [],
        "DiffusionWavepacketTrainer": [
            "fit",
            "_diffused_batch",
            "_propose_best_packet",
            "_geometric_dof",
            "_layer_geometric_dof",
            "_is_collinear_last",
            "_closed_form_scores",
            "_oblique_kappa_estimate",
            "_effective_support",
            "_vacuum_env",
            "_geometric_kappa",
            "_oblique_geometric_kappa",
            "_scan_axis",
            "_scan_pairs",
            "_concentrated_dims",
            "_varying_dims",
            "_candidates",
            "_refine_varpro",
            "_rel_err",
            "_stage_cap",
        ],
    },
    "penrose_v2/wavepacket_algebra.py": {
        "module": [
            "packet_key",
            "merge_wavepacket_layers",
            "incremental_update",
            "unlearn_wavepacket_samples",
            "_layer_constraint_pairs",
            "_detect_conflicts",
            "_prune_dead_packets",
            "_inverse_particle_kappa",
            "_grow_on_residual",
            "_blank_layer_like",
            "_copy_packet",
            "_clone_layer",
        ],
    },
    "penrose_v2/wavepacket_mpu.py": {
        "module": [],
    },
    "penrose_v2/mpu_engine.py": {
        "module": [
            "mpu_step_vector",
            "_manifold_to_payload",
            "_manifold_from_payload",
            "_field_registry",
            "_field_to_payload",
            "_field_from_payload",
        ],
        "PinTable": ["add", "add_many", "query_top1", "to_dict", "from_dict"],
        "PenroseV2Machine": [
            "set_pulse_table",
            "set_pin_table",
            "attach_base_field",
            "attach_ctx_field",
            "_layers",
            "_field_layers",
            "nearest_expert",
            "_pin_event",
            "tick",
            "run_until_idle",
            "run_episode",
            "snapshot",
            "save_checkpoint",
            "load_checkpoint",
        ],
    },
    "penrose_v2/bitplane_forest.py": {
        "module": ["mask_low_bits", "mask_keep_bits", "leaf_relative_linf_weights"],
        "BitPlaneLeaf": [
            "masked_weights",
            "forward",
            "strip_ledger",
            "keep_mask",
            "to_dict",
            "from_dict",
        ],
        "BitPlaneTree": [
            "build",
            "route_batch",
            "forward",
            "refit_leaves",
            "strip_training_ledgers",
            "to_dict",
            "from_dict",
            "_node_to_payload",
            "_node_from_payload",
        ],
        "ResidualBitPlaneForest": [
            "forward",
            "field_step",
            "expert_gid",
            "route_weights",
            "fit_residual",
            "evaluate",
            "merge_forests",
            "strip_training_ledgers",
            "to_dict",
            "from_dict",
            "save",
            "load",
            "summary",
        ],
    },
    "penrose_v2/affine_semilattice.py": {
        "module": [
            "canonicalize_constraint",
            "intersect_affine_constraints",
            "forest_affine_intersect",
            "hierarchical_forest_solve",
        ],
    },
    "test_remote.py": {
        "module": [
            "_sha256_of_self",
            "main",
        ],
    },
    "tests/common.py": {
        "module": [
            "_device",
            "_task_specs",
            "_to_samples",
            "_perturb",
        ],
    },
    "tests/stage1.py": {
        "module": [
            "_vacuum_probe",
            "_check_stdio_contracts",
            "_exp_1a",
            "_make_layer",
            "_merge_method_table",
            "_exp_1b",
            "pairwise_min_distance",
        ],
    },
    "tests/stage2.py": {
        "module": ["_exp_2"],
    },
    "tests/stage3.py": {
        "module": [
            "_stage3_files",
            "_stage3_local_corpus",
            "_stage3_read_stream",
            "_stage3_geometry",
            "_stage3_build_layer",
            "_stage3_machine",
            "_stage3_evaluate",
            "_stage3_probes",
            "_stage3_continue",
            "_stage3_run",
            "_stage3_shortcut",
            "_exp_3",
        ],
    },
    "tests/stage4.py": {
        "module": [
            "_v21_pipeline",
            "_v21_axes_for",
            "_v21_exp_a",
            "_v21_exp_b",
            "_v21_exp_c",
            "_v21_exp_d",
            "_v21_exp_d_tail",
            "_v21_exp_e",
            "_exp_4",
        ],
    },
    "tests/stage5.py": {
        "module": [
            "_v22_rel",
            "_v22_zero_frac",
            "_v22_spec_field",
            "_v22_exp_w1",
            "_v22_torus_l2",
            "_v22_exp_w2",
            "_v22_exp_w3",
            "_v22_task_label",
            "_v22_sequence_pairs",
            "_v22_state",
            "_v22_listen_states",
            "_v22_output_states",
            "_v22_pin_table",
            "_v22_pulse_table",
            "_v22_machine",
            "_v22_run_episode",
            "_v22_closed_loop",
            "_v22_exp_w4",
            "_exp_5",
        ],
        "_V22StepAdapter": ["__init__", "field_step"],
    },
    "tests/stage6.py": {
        "module": [
            "_e6_machine_contract",
            "_e6_pair_groups",
            "_e6_fit",
            "_e6_ledger_covers",
            "_e6_merge_algebra",
            "_e6_mixed_fixture",
            "_e6_unlearn",
            "_e6_semilattice_bugs",
            "_exp_6",
        ],
    },
}


def names_in(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=path)
    module_level, classes = set(), {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            module_level.add(node.name)
        elif isinstance(node, ast.ClassDef):
            classes[node.name] = {
                item.name for item in node.body if isinstance(item, ast.FunctionDef)
            }
    return module_level, classes


def main() -> int:
    missing = []
    for rel, spec in EXPECTED.items():
        path = os.path.join(ROOT, rel)
        module_level, classes = names_in(path)
        for name in spec.get("module", []):
            if name not in module_level:
                missing.append(f"{rel}::<module>::{name}")
        for cls, methods in spec.items():
            if cls == "module":
                continue
            actual = classes.get(cls)
            if actual is None:
                missing.append(f"{rel}::class {cls} MISSING")
                continue
            for name in methods:
                if name not in actual:
                    missing.append(f"{rel}::{cls}.{name}")
    if missing:
        print("[SYMBOL-AUDIT FAILED]")
        for item in missing:
            print(f"  - {item}")
        return 1
    print("[SYMBOL-AUDIT PASS] 全部期望的函数/方法定义均在位。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
