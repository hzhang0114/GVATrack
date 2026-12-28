#!/usr/bin/env python3
"""Unified evaluation script for GVATrack on Anti-UAV410, DUT Anti-UAV, and CST-AntiUAV (Tables 1, 3–6).

Evaluates the locked model weights without target-domain retraining or threshold tuning.
Supports both decoupled `continuous` and `empty_on_absent` output protocols as well as
all Table 4, Table 5, and Table 6 ablation modes.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from typing import Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import torch

from gvatrack.backbone.mv2_adapter import (
    RoiGridSampler,
    build_and_load_mv2_network,
    ensure_mixformerv2_path,
)
from gvatrack.data.datasets import load_sequences
from gvatrack.data.splits import DEFAULT_SPLITS_DIR, load_split_manifests
from gvatrack.models.ccv import load_ccv_head
from gvatrack.models.tc_grn import load_tc_grn
from gvatrack.tracker.gvatrack_tracker import VALID_MODES, run_sequence
from gvatrack.utils.metrics import (
    aggregate_sequence_metrics,
    compute_jump_events_audit,
    compute_presence_confusion,
    evaluate_sequence,
)


def max_consecutive_absence(exist: List[int]) -> int:
    best = cur = 0
    for e in exist:
        if int(e) == 0:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def load_inference_params(config_path: Path) -> dict:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if "inference" in raw:
        return dict(raw["inference"])
    if "params" in raw:
        return dict(raw["params"])
    return dict(raw)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True, help="Directory containing `<seq>/IR_label.json` folders")
    p.add_argument("--backbone-ckpt", type=Path, required=True, help="Adapted MixFormerV2-B checkpoint")
    p.add_argument("--tcgrn-ckpt", type=Path, default=None, help="TC-GRN checkpoint (required unless baseline/fixed_z0/agt_only)")
    p.add_argument("--ccv-ckpt", type=Path, default=None, help="CCV checkpoint (required for agt_only/no_presence/gvatrack)")
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "gvatrack_default.json")
    p.add_argument("--out-dir", type=Path, required=True, help="Directory to save per-sequence metrics and summary JSON")
    p.add_argument("--mv2-root", type=Path, default=None, help="Path to cloned MixFormerV2 repository")
    p.add_argument("--mode", choices=VALID_MODES, default="gvatrack")
    p.add_argument("--output-mode", choices=("continuous", "empty_on_absent", "both"), default="both")
    p.add_argument(
        "--agt-policy",
        choices=("fixed_z0", "agt_150", "agt_60", "periodic_200"),
        default=None,
        help="Optional override of template update policy (Table 5 ablations)",
    )
    p.add_argument("--verify-online-tpl", action="store_true", help="Ablation: verify candidates with (z0, zu) instead of (z0, z0)")
    p.add_argument("--no-box-refine", action="store_true", help="Ablation: use raw TC-GRN candidate box instead of refined local box")
    p.add_argument("--uncalibrated-ccv", action="store_true", help="Ablation: disable CCV temperature/bias calibration")
    p.add_argument("--dataset-name", type=str, default="antiuav410_test")
    p.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    p.add_argument("--save-predictions", action="store_true", help="Write per-sequence JSON predictions to out_dir/predictions")
    return p.parse_args()


def main():
    args = parse_args()
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    ensure_mixformerv2_path(args.mv2_root)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    params = load_inference_params(args.config)
    if args.agt_policy is not None:
        params["agt_policy"] = args.agt_policy
    if args.verify_online_tpl:
        params["verify_clean_z0"] = False
    if args.no_box_refine:
        params["verify_refine_box"] = False
    if args.uncalibrated_ccv:
        params["uncal_ccv_head"] = True

    net, _ = build_and_load_mv2_network(
        ckpt_path=args.backbone_ckpt,
        device=device,
        mv2_root=args.mv2_root,
        yaml_name="288_depth8_score",
        search_factor=float(params["search_factor"]),
        template_factor=float(params["template_factor"]),
        freeze=True,
    )
    roi_sampler = RoiGridSampler(pool_size=4).to(device).eval()

    detector = None
    if args.mode in ("tc_grn_only", "no_presence", "gvatrack"):
        if args.tcgrn_ckpt is None:
            raise ValueError(f"--tcgrn-ckpt is required for mode={args.mode}")
        detector, _ = load_tc_grn(net.backbone, args.tcgrn_ckpt, device=device, require_explicit_config=True)

    ccv_head = None
    if args.mode in ("agt_only", "no_presence", "gvatrack"):
        if args.ccv_ckpt is None:
            raise ValueError(f"--ccv-ckpt is required for mode={args.mode}")
        ccv_head, _ = load_ccv_head(args.ccv_ckpt, device=device, expected_scalar_dim=13)

    source_map = None
    if args.dataset_name == "antiuav410_test" and (args.splits_dir / "test120_source_groups.csv").is_file():
        source_map = load_split_manifests(args.splits_dir)["test120"]

    seqs = load_sequences(args.data_dir, source_group_map=source_map, split_name=args.dataset_name)
    if not seqs:
        raise RuntimeError(f"No sequences found under {args.data_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    eval_modes = ("continuous", "empty_on_absent") if args.output_mode == "both" else (args.output_mode,)
    per_seq_by_mode: Dict[str, List[dict]] = {m: [] for m in eval_modes}
    rows_by_id: Dict[str, List[dict]] = {}
    total_tcgrn_calls = 0

    for idx, seq in enumerate(seqs, 1):
        sid = seq["id"]
        rows, stats = run_sequence(
            network=net,
            roi_sampler=roi_sampler,
            sequence=seq,
            mode=args.mode,
            detector=detector,
            ccv_head=ccv_head,
            params=params,
            device=device,
            use_cached_fwd=True,
        )
        rows_by_id[sid] = rows
        total_tcgrn_calls += int(stats["tcgrn_calls"])

        boxes = [r["box"] for r in rows]
        present = [True if i == 0 else bool(r["present"]) for i, r in enumerate(rows)]
        max_abs_run = max_consecutive_absence(seq["exist"])
        has_any_abs = any(int(e) == 0 for e in seq["exist"])

        for om in eval_modes:
            met = evaluate_sequence(boxes, present, seq["gt_rect"], seq["exist"], output_mode=om)
            per_seq_by_mode[om].append(
                {
                    "id": sid,
                    "source_group": seq["source_group"],
                    "frames": len(rows),
                    "has_absence": int(has_any_abs),
                    "long_absence_ge50": int(max_abs_run >= 50),
                    "AUC": float(met["AUC"]),
                    "P": float(met["P"]),
                    "P_Norm": float(met["P_Norm"]),
                    "SA": float(met["SA"]),
                    "model_seconds": float(stats["total_track_seconds"]),
                    "fps": float(stats["fps"]),
                    "tcgrn_calls": int(stats["tcgrn_calls"]),
                    "jumps": int(stats["jumps"]),
                    "absent_preds": int(stats["absent_preds"]),
                    "tpl_updates": int(stats["tpl_updates"]),
                }
            )

        if args.save_predictions:
            pred_dir = args.out_dir / "predictions"
            pred_dir.mkdir(parents=True, exist_ok=True)
            (pred_dir / f"{sid}.json").write_text(
                json.dumps({"res": boxes, "present": [int(p) for p in present]}),
                encoding="utf-8",
            )

        if idx % 10 == 0 or idx == len(seqs):
            m0 = per_seq_by_mode[eval_modes[0]][-1]
            print(
                f"[{idx}/{len(seqs)}] {sid}: SA={m0['SA']*100:.2f}% AUC={m0['AUC']*100:.2f}% "
                f"P={m0['P']*100:.2f}% FPS={m0['fps']:.2f}",
                flush=True,
            )

    summary = {
        "dataset": args.dataset_name,
        "mode": args.mode,
        "agt_policy": params.get("agt_policy"),
        "presence_confusion": compute_presence_confusion(seqs, rows_by_id),
        "resync_audit": compute_jump_events_audit(seqs, rows_by_id, total_tcgrn_calls),
        "results": {},
    }

    fields = [
        "id", "source_group", "frames", "has_absence", "long_absence_ge50",
        "AUC", "P", "P_Norm", "SA", "fps", "tcgrn_calls", "jumps", "absent_preds", "tpl_updates",
    ]
    for om in eval_modes:
        rows_m = per_seq_by_mode[om]
        csv_p = args.out_dir / f"per_sequence_{om}.csv"
        with csv_p.open("w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            for r in rows_m:
                wr.writerow({k: r[k] for k in fields})

        ov = aggregate_sequence_metrics(rows_m)
        long_rows = [r for r in rows_m if r["long_absence_ge50"] == 1]
        any_abs_rows = [r for r in rows_m if r["has_absence"] == 1]
        vis_rows = [r for r in rows_m if r["has_absence"] == 0]
        summary["results"][om] = {
            "overall": ov,
            "visibility_groups": {
                "long_absence_ge50": aggregate_sequence_metrics(long_rows) if long_rows else None,
                "any_absence": aggregate_sequence_metrics(any_abs_rows) if any_abs_rows else None,
                "always_visible": aggregate_sequence_metrics(vis_rows) if vis_rows else None,
            },
        }

    out_json = args.out_dir / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
