#!/usr/bin/env python3
"""Stage 2: Decoupled training and calibration of TC-GRN and CCV on frozen MixFormerV2-B (Section 4.1).

Strictly adheres to the source-video-group disjoint split of Anti-UAV410 train:
  - Training subset   : 154 sequences / 59 source video groups (`splits/train_fit_154.csv`)
  - Calibration subset:  46 sequences / 11 source video groups (`splits/train_cal_46.csv`)
  - Official validation and test sets are never accessed during training or calibration.

Pipeline stages (`--stage all` or run sequentially):
  1. `rollout`     : Collect frozen-backbone closed-loop trajectories on Anti-UAV410 train (200 seqs)
                     to identify out-of-window events and construct CCV training/calibration samples.
  2. `train-tcgrn` : Train TC-GRN (8.17M params, 14 epochs, AdamW, EMA 0.999) on the 154-seq training
                     subset with aligned cls + CIoU + DFL + Top-16 OHEM + auxiliary spatial similarity loss.
  3. `train-ccv`   : Freeze TC-GRN and backbone; train CCV (0.56M params, 25 epochs, AdamW, BCE loss)
                     on rollout positives and hard negatives, and fit temperature/bias scaling on the
                     46-seq calibration subset.
  4. `calibrate`   : Calibrate inference thresholds (`tau_det`, `tau_verify`, `tau_abs`), trigger rule,
                     AGT update interval, and causal presence hysteresis strictly on the 46-seq
                     calibration subset.
"""

import argparse
import gzip
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from gvatrack.backbone.mv2_adapter import (
    SCALAR_FEATURE_NAMES,
    RoiGridSampler,
    build_and_load_mv2_network,
    build_causal_scalar_features,
    clip_box_margin,
    edge_1d_stats_torch,
    ensure_mixformerv2_path,
    forward_mv2_cached_with_features,
    map_box_back_around,
    module_state_sha256,
    sha256_file,
)
from gvatrack.data.datasets import (
    CalibrationAuditDataset,
    TCGRNTrainDataset,
    build_cal_audit_items,
    build_train_rollout_index,
    frame_path,
    letterbox_full_frame,
    load_image_rgb,
    normalize_tensor,
)
from gvatrack.data.splits import DEFAULT_SPLITS_DIR, group_partition, load_split_manifests
from gvatrack.models.agt import AGTTemplateController
from gvatrack.models.ccv import (
    CCVHead,
    load_ccv_head,
    select_candidates_from_dets,
    update_presence_hysteresis,
)
from gvatrack.models.tc_grn import (
    TCGRNDetector,
    TCGRNEMA,
    TCGRNLoss,
    box_iou_pairwise,
    decode_topk_detections,
    load_tc_grn,
    probe_detector_structure,
)
from gvatrack.tracker.gvatrack_tracker import GVATrackPreprocessor, run_sequence, verify_candidates
from gvatrack.utils.metrics import box_iou_single, evaluate_sequence


def set_seed(seed: int = 3407):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _compute_auroc(probs: np.ndarray, labels: np.ndarray) -> float:
    pos = probs[labels == 1]
    neg = probs[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    p = pos[:, None]
    n = neg[None, :]
    return float(((p > n).sum() + 0.5 * (p == n).sum()) / float(len(pos) * len(neg)))


def _compute_brier_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    brier = float(np.mean((probs - labels) ** 2))
    ece = 0.0
    n = max(len(probs), 1)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (probs >= lo) & (probs <= hi if hi == 1.0 else probs < hi)
        if m.any():
            ece += (float(m.sum()) / n) * abs(float(labels[m].mean()) - float(probs[m].mean()))
    return brier, float(ece)


def _quantile_sorted(vals: List[float], q: float, default: float) -> float:
    if not vals:
        return float(default)
    s = sorted(float(v) for v in vals)
    idx = min(max(int(round(q * (len(s) - 1))), 0), len(s) - 1)
    return float(s[idx])


@torch.inference_mode()
def rollout_train_trajectories(
    network,
    roi_sampler: RoiGridSampler,
    cfg,
    splits: dict,
    train_dir: Path,
    rollout_dir: Path,
    device: torch.device,
    seed: int = 3407,
    resume: bool = True,
) -> dict:
    """Resumable frozen-backbone closed-loop rollout over Anti-UAV410/train (200 sequences)."""
    from lib.train.data.processing_utils import sample_target
    from lib.utils.box_ops import box_cxcywh_to_xyxy

    rng = random.Random(seed)
    preprocessor = GVATrackPreprocessor(device)

    labels_dir = rollout_dir / "train_rollouts" / "labels"
    seq_cache_dir = rollout_dir / "ccv_seq_cache"
    labels_dir.mkdir(parents=True, exist_ok=True)
    seq_cache_dir.mkdir(parents=True, exist_ok=True)
    ccv_feat_path = rollout_dir / "ccv_features.pt"

    train_meta: Dict[str, Tuple[str, str]] = {}
    for sid, grp in sorted(splits["train_fit"].items()):
        assert group_partition(grp) == "fit", f"Partition mismatch for fit {sid}: {grp}"
        train_meta[sid] = ("fit", grp)
    for sid, grp in sorted(splits["train_cal"].items()):
        assert group_partition(grp) == "calibration", f"Partition mismatch for cal {sid}: {grp}"
        train_meta[sid] = ("calibration", grp)
    assert len(train_meta) == 200, f"Expected 200 train sequences, got {len(train_meta)}"

    if resume and ccv_feat_path.exists() and len(list(labels_dir.glob("*.json.gz"))) == 200:
        summary_p = rollout_dir / "rollout_summary.json"
        if summary_p.exists():
            print(f"[Rollout] Reusing cached 200 sequence rollouts from {rollout_dir}", flush=True)
            return json.loads(summary_p.read_text(encoding="utf-8"))

    search_size = int(cfg.TEST.SEARCH_SIZE)
    search_factor = float(cfg.TEST.SEARCH_FACTOR)
    template_size = int(cfg.TEST.TEMPLATE_SIZE)
    template_factor = float(cfg.TEST.TEMPLATE_FACTOR)
    update_interval = 200

    run_sids = sorted(train_meta.keys())
    t0 = time.perf_counter()
    total_frames = 0
    resumed_cnt = 0

    for idx, sid in enumerate(run_sids, 1):
        part, group = train_meta[sid]
        lbl_file = labels_dir / f"{sid}.json.gz"
        cache_file = seq_cache_dir / f"{sid}.pt"
        if resume and lbl_file.exists() and cache_file.exists():
            resumed_cnt += 1
            continue

        ir = json.loads((train_dir / sid / "IR_label.json").read_text(encoding="utf-8"))
        exist, gt_rect = ir["exist"], ir["gt_rect"]
        T = len(gt_rect)
        init_box = [float(v) for v in gt_rect[0]]

        img0 = load_image_rgb(frame_path(train_dir, sid, 0))
        z0_patch, _, _ = sample_target(img0, init_box, template_factor, output_sz=template_size)
        z0_tensor = preprocessor.process(z0_patch)
        online_template = z0_tensor
        network.set_online(z0_tensor, online_template)
        state_box = list(init_box)
        max_pred_score = -1.0
        online_max_template = z0_tensor

        rows_out = [
            {"frame": 0, "box": init_box, "present": True, "template_updated": False, "gt_present": bool(exist[0]), "iou": 1.0}
        ]
        pos_pool, drift_pool, abs_pool, hard_bg_pool, pos_diag = [], [], [], [], []

        for fr in range(1, T):
            img = load_image_rgb(frame_path(train_dir, sid, fr))
            prev_box = rows_out[-1]["box"]
            H, W = img.shape[:2]
            ex = bool(exist[fr])
            gb = [float(v) for v in gt_rect[fr]]
            valid_gt = ex and len(gb) == 4 and gb[2] > 0 and gb[3] > 0

            x_patch, resize_factor, _ = sample_target(img, state_box, search_factor, output_sz=search_size)
            search = preprocessor.process(x_patch)
            out_dict, s_feat, t_feat = forward_mv2_cached_with_features(
                network, search, softmax=True, run_score_head=True
            )

            pred_boxes = out_dict["pred_boxes"].view(-1, 4)
            score_logit = float(out_dict["pred_scores"].view(-1)[0].item())
            mv2_score = float(torch.sigmoid(out_dict["pred_scores"].view(-1)[0]).item())
            pred_px = (pred_boxes.mean(dim=0) * float(search_size) / float(resize_factor)).tolist()
            final_box = clip_box_margin(
                map_box_back_around(state_box, pred_px, resize_factor, search_size),
                H, W, margin=10,
            )

            pl, rl, el = edge_1d_stats_torch(out_dict["prob_l"])
            pr, rr, er = edge_1d_stats_torch(out_dict["prob_r"])
            pt, rt, et = edge_1d_stats_torch(out_dict["prob_t"])
            pb, rb, eb = edge_1d_stats_torch(out_dict["prob_b"])
            pl_f, pr_f, pt_f, pb_f = float(pl[0].item()), float(pr[0].item()), float(pt[0].item()), float(pb[0].item())
            rl_f, rr_f, rt_f, rb_f = float(rl[0].item()), float(rr[0].item()), float(rt[0].item()), float(rb[0].item())
            el_f, er_f, et_f, eb_f = float(el[0].item()), float(er[0].item()), float(et[0].item()), float(eb[0].item())

            state_box = final_box
            if mv2_score > 0.5 and mv2_score > max_pred_score:
                zp, _, _ = sample_target(img, state_box, template_factor, output_sz=template_size)
                online_max_template = preprocessor.process(zp)
                max_pred_score = mv2_score

            updated = False
            if fr % update_interval == 0:
                online_template = online_max_template
                network.set_online(z0_tensor, online_template)
                max_pred_score = -1.0
                online_max_template = z0_tensor
                updated = True

            iou = box_iou_single(final_box, gb) if valid_gt else 0.0
            rows_out.append(
                {
                    "frame": fr,
                    "box": [float(v) for v in final_box],
                    "present": True,
                    "template_updated": updated,
                    "gt_present": ex,
                    "iou": float(iou) if valid_gt else None,
                }
            )

            want_pos = valid_gt and iou >= 0.50 and (fr % 8 == 0)
            want_drift = valid_gt and iou < 0.10 and (fr % 2 == 0)
            want_abs = not ex

            if want_pos or want_drift or want_abs:
                bbox_xyxy = box_cxcywh_to_xyxy(pred_boxes.mean(dim=0, keepdim=True))
                roi_feat = roi_sampler(s_feat, bbox_xyxy)[0].half().cpu()
                tpl_feat = F.adaptive_avg_pool2d(t_feat, (4, 4))[0].half().cpu()
                sc = build_causal_scalar_features(
                    pl_f, pr_f, pt_f, pb_f, rl_f, rr_f, rt_f, rb_f, el_f, er_f, et_f, eb_f,
                    score_logit, final_box, prev_box,
                )
                peak_mean = 0.25 * (pl_f + pr_f + pt_f + pb_f)
                psr_mean = 0.25 * (rl_f + rr_f + rt_f + rb_f)
                if want_pos:
                    pos_pool.append((roi_feat, tpl_feat, sc, 1.0, 1.0, "positive"))
                    pos_diag.append((peak_mean, psr_mean, mv2_score))
                    if rng.random() < 0.20 and len(hard_bg_pool) < 35:
                        ang = rng.uniform(0.0, 2.0 * math.pi)
                        shift = rng.uniform(2.5, 4.5) * max(gb[2], gb[3], 18.0)
                        bw, bh = max(16.0, gb[2]), max(16.0, gb[3])
                        bx = max(0.0, min(float(W) - bw, gb[0] + math.cos(ang) * shift))
                        by = max(0.0, min(float(H) - bh, gb[1] + math.sin(ang) * shift))
                        bx_bg = [bx, by, bw, bh]
                        if box_iou_single(bx_bg, gb) < 0.02:
                            xp_bg, rf_bg, _ = sample_target(img, bx_bg, search_factor, output_sz=search_size)
                            s_bg = preprocessor.process(xp_bg)
                            out_bg, sf_bg, tf_bg = forward_mv2_cached_with_features(
                                network, s_bg, softmax=True, run_score_head=True
                            )
                            pb_bg = out_bg["pred_boxes"].view(-1, 4)
                            sl_bg = float(out_bg["pred_scores"].view(-1)[0].item())
                            px_bg = (pb_bg.mean(dim=0) * float(search_size) / float(rf_bg)).tolist()
                            fb_bg = clip_box_margin(
                                map_box_back_around(bx_bg, px_bg, rf_bg, search_size),
                                H, W, margin=10,
                            )
                            if box_iou_single(fb_bg, gb) < 0.05:
                                pl2, rl2, el2 = edge_1d_stats_torch(out_bg["prob_l"])
                                pr2, rr2, er2 = edge_1d_stats_torch(out_bg["prob_r"])
                                pt2, rt2, et2 = edge_1d_stats_torch(out_bg["prob_t"])
                                pb2, rb2, eb2 = edge_1d_stats_torch(out_bg["prob_b"])
                                roi_bg = roi_sampler(sf_bg, box_cxcywh_to_xyxy(pb_bg.mean(dim=0, keepdim=True)))[0].half().cpu()
                                tpl_bg = F.adaptive_avg_pool2d(tf_bg, (4, 4))[0].half().cpu()
                                sc_bg = build_causal_scalar_features(
                                    float(pl2[0].item()), float(pr2[0].item()), float(pt2[0].item()), float(pb2[0].item()),
                                    float(rl2[0].item()), float(rr2[0].item()), float(rt2[0].item()), float(rb2[0].item()),
                                    float(el2[0].item()), float(er2[0].item()), float(et2[0].item()), float(eb2[0].item()),
                                    sl_bg, fb_bg, prev_box,
                                )
                                hard_bg_pool.append((roi_bg, tpl_bg, sc_bg, 0.0, 1.0, "shifted_crop_negative"))
                elif want_drift:
                    drift_pool.append((roi_feat, tpl_feat, sc, 0.0, 1.5, "drift_negative"))
                elif want_abs:
                    abs_pool.append((roi_feat, tpl_feat, sc, 0.0, 1.2, "absent_negative"))

        total_frames += T
        tmp_lbl = labels_dir / f".{sid}.tmp.json.gz"
        with gzip.open(tmp_lbl, "wt", encoding="utf-8") as f:
            json.dump({"id": sid, "source_video_group": group, "rows": rows_out}, f)
        os.replace(tmp_lbl, lbl_file)

        rng.shuffle(pos_pool)
        rng.shuffle(drift_pool)
        rng.shuffle(abs_pool)
        rng.shuffle(hard_bg_pool)
        chosen = pos_pool[:120] + drift_pool[:120] + abs_pool[:120] + hard_bg_pool[:30]
        seq_payload = {
            "part": part,
            "roi": [x[0] for x in chosen],
            "tpl": [x[1] for x in chosen],
            "scalar": [x[2] for x in chosen],
            "label": [x[3] for x in chosen],
            "weight": [x[4] for x in chosen],
            "cat": [x[5] for x in chosen],
            "pos_diag": pos_diag,
            "frames": T,
        }
        tmp_pt = seq_cache_dir / f".{sid}.tmp.pt"
        torch.save(seq_payload, tmp_pt)
        os.replace(tmp_pt, cache_file)

        if idx % 20 == 0 or idx == len(run_sids):
            print(
                f"[Rollout] {idx}/{len(run_sids)} (resumed={resumed_cnt}, {time.perf_counter()-t0:.1f}s) | last={sid}",
                flush=True,
            )

    buckets = {
        "fit": {"roi": [], "tpl": [], "scalar": [], "label": [], "weight": [], "cat": [], "pos_diag": []},
        "calibration": {"roi": [], "tpl": [], "scalar": [], "label": [], "weight": [], "cat": [], "pos_diag": []},
    }
    for sid in run_sids:
        sp = torch.load(seq_cache_dir / f"{sid}.pt", map_location="cpu")
        bk = buckets[sp["part"]]
        for k in bk:
            bk[k].extend(sp[k])

    tensor_buckets = {}
    for pk in ("fit", "calibration"):
        b = buckets[pk]
        tensor_buckets[pk] = {
            "roi": torch.stack(b["roi"], dim=0),
            "tpl": torch.stack(b["tpl"], dim=0),
            "scalar": torch.tensor(b["scalar"], dtype=torch.float32),
            "label": torch.tensor(b["label"], dtype=torch.float32),
            "weight": torch.tensor(b["weight"], dtype=torch.float32),
            "cat": b["cat"],
            "pos_diag": b["pos_diag"],
        }
    torch.save(tensor_buckets, ccv_feat_path)
    summary = {
        "fit_n": int(len(buckets["fit"]["label"])),
        "cal_n": int(len(buckets["calibration"]["label"])),
        "total_frames": int(total_frames),
        "rollout_seconds": round(time.perf_counter() - t0, 1),
    }
    (rollout_dir / "rollout_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


@torch.inference_mode()
def audit_tc_grn_on_cal(
    detector: TCGRNDetector,
    loader: DataLoader,
    items: list,
    device: torch.device,
) -> dict:
    detector.eval()
    all_dets = [None] * len(items)
    all_gt_lb = [None] * len(items)

    for z0, zu, full_img, gt_xyxy, _, idxs in loader:
        z0 = z0.to(device, non_blocking=True)
        zu = zu.to(device, non_blocking=True)
        full_img = full_img.to(device, non_blocking=True)
        out = detector(z0, full_img, online_template=zu)
        dets = decode_topk_detections(out["pred_boxes"].float(), out["pred_scores"].float(), topk=5, iou_thresh=0.45)
        for idx_t, d, g in zip(idxs.tolist(), dets, gt_xyxy):
            all_dets[idx_t] = d.cpu()
            all_gt_lb[idx_t] = g.cpu().unsqueeze(0)

    def summarize_subset(tag: str):
        indices = [i for i, it in enumerate(items) if it["kind"] == "pos" and tag in it["tags"]]
        if not indices:
            return {"count": 0}
        rec = {f"r_top{k}_iou{t}": 0 for k in (1, 3, 5) for t in ("03", "05")}
        for i in indices:
            gt, d = all_gt_lb[i], all_dets[i]
            if len(d) == 0:
                continue
            ious = box_iou_pairwise(d[:, :4], gt.expand(len(d), 4)).tolist()
            for k in (1, 3, 5):
                m_iou = max(ious[:k])
                if m_iou >= 0.3:
                    rec[f"r_top{k}_iou03"] += 1
                if m_iou >= 0.5:
                    rec[f"r_top{k}_iou05"] += 1
        n = float(len(indices))
        out_s = {"count": len(indices)}
        for k in (1, 3, 5):
            out_s[f"recall_top{k}_iou03"] = rec[f"r_top{k}_iou03"] / n
            out_s[f"recall_top{k}_iou05"] = rec[f"r_top{k}_iou05"] / n
        return out_s

    pos_indices = [i for i, it in enumerate(items) if it["kind"] == "pos"]
    pos_max_scores, pos_hit_top5_scores = [], []
    for i in pos_indices:
        gt, d = all_gt_lb[i], all_dets[i]
        if len(d) == 0:
            pos_max_scores.append(0.0)
            continue
        pos_max_scores.append(float(d[0, 4].item()))
        ious = box_iou_pairwise(d[:, :4], gt.expand(len(d), 4)).tolist()
        for j in range(min(5, len(d))):
            if ious[j] >= 0.3:
                pos_hit_top5_scores.append(float(d[j, 4].item()))
                break

    gen_stats = summarize_subset("general")
    small_stats = summarize_subset("small")
    cat2_stats = summarize_subset("cat2")

    abs_indices = [i for i, it in enumerate(items) if it["kind"] == "absent"]
    mis_indices = [i for i, it in enumerate(items) if it["kind"] == "mismatch"]
    abs_max = np.array([float(all_dets[i][0, 4]) if len(all_dets[i]) else 0.0 for i in abs_indices], dtype=np.float64)
    mis_max = np.array([float(all_dets[i][0, 4]) if len(all_dets[i]) else 0.0 for i in mis_indices], dtype=np.float64)

    pos_arr = np.array(pos_hit_top5_scores if pos_hit_top5_scores else pos_max_scores, dtype=np.float64)
    best_tau, best_obj = 0.24, -1e9
    for th in np.linspace(0.24, 0.62, 39):
        tpr = float((pos_arr >= th).mean()) if len(pos_arr) else 0.0
        fpr_abs = float((abs_max >= th).mean()) if len(abs_max) else 0.0
        fpr_mis = float((mis_max >= th).mean()) if len(mis_max) else 0.0
        obj = tpr - 0.40 * fpr_abs - 0.50 * fpr_mis
        if obj > best_obj:
            best_obj = obj
            best_tau = float(th)

    tau_abs = float(np.percentile(abs_max, 50)) if len(abs_max) else 0.08
    tau_abs = min(tau_abs, best_tau * 0.75)
    fpr_at = lambda arr, th: float((arr >= th).mean()) if len(arr) else 0.0

    sel_score = (
        0.40 * cat2_stats.get("recall_top5_iou03", 0.0)
        + 0.30 * small_stats.get("recall_top5_iou03", 0.0)
        + 0.20 * gen_stats.get("recall_top1_iou03", 0.0)
        + 0.10 * (1.0 - fpr_at(mis_max, best_tau))
        - 0.20 * fpr_at(abs_max, best_tau)
        - 0.10 * fpr_at(mis_max, best_tau)
    )
    return {
        "selection_score": float(sel_score),
        "general_visible": gen_stats,
        "small_lt10px": small_stats,
        "out_of_window": cat2_stats,
        "absent_fpr": fpr_at(abs_max, best_tau),
        "mismatch_fpr": fpr_at(mis_max, best_tau),
        "calibrated_thresholds": {"tau_det": float(best_tau), "tau_abs": float(tau_abs)},
    }


def train_tc_grn(
    args,
    network,
    index: dict,
    cal_items: list,
    cal_loader: DataLoader,
    mv2_locked_sha: str,
    out_dir: Path,
    device: torch.device,
) -> Tuple[Path, dict]:
    """Stage 2.1: Train TC-GRN (14 epochs, AdamW, EMA) on the 154-seq training subset."""
    weights_dir = out_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = weights_dir / "tc_grn_best.pt"

    backbone = network.backbone
    bb_sha_before = module_state_sha256(backbone)
    net_sha_before = module_state_sha256(network)

    ch = (128, 192, 256)
    tap_blocks = tuple(int(x.strip()) for x in str(args.tap_blocks).split(",") if x.strip())
    enable_p2 = not bool(args.disable_p2)

    detector = TCGRNDetector(backbone, ch=ch, reg_max=16, enable_p2=enable_p2, tap_blocks=tap_blocks).to(device)
    eval_detector = TCGRNDetector(backbone, ch=ch, reg_max=16, enable_p2=enable_p2, tap_blocks=tap_blocks).to(device).eval()
    eval_detector.requires_grad_(False)
    probe = probe_detector_structure(detector, device)
    cfg_meta = {"ch": list(ch), "reg_max": 16, "enable_p2": bool(enable_p2), "tap_blocks": list(tap_blocks)}

    trainable = [p for p in detector.parameters() if p.requires_grad]
    print(
        f"[Stage 2.1 TC-GRN] enable_p2={enable_p2} tap_blocks={tap_blocks} "
        f"trainable_params={sum(p.numel() for p in trainable):,}",
        flush=True,
    )

    train_ds = TCGRNTrainDataset(index["fit"], args.train_dir, epoch_size=args.tcgrn_epoch_size, seed=args.seed)
    ema = TCGRNEMA(detector, decay=0.999)
    criterion = TCGRNLoss(reg_max=16).to(device)
    optimizer = torch.optim.AdamW(trainable, lr=args.tcgrn_lr, weight_decay=5e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16)

    steps_per_ep = max(1, (args.tcgrn_epoch_size // args.tcgrn_bs) // args.tcgrn_accum)
    total_opt_steps = max(1, args.tcgrn_epochs * steps_per_ep)
    warmup = min(400, total_opt_steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda st: float(st + 1) / float(max(warmup, 1))
        if st < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / float(max(total_opt_steps - warmup, 1)))),
    )

    eval_epochs = set(int(x) for x in args.tcgrn_eval_epochs.split(",") if x.strip())
    best_sel = -1e9
    best_audit = None

    for epoch in range(1, args.tcgrn_epochs + 1):
        train_ds.set_epoch(epoch - 1)
        loader = DataLoader(
            train_ds, batch_size=args.tcgrn_bs, shuffle=False,
            num_workers=args.workers, pin_memory=True, drop_last=True,
        )
        detector.train()
        ep_t0 = time.perf_counter()
        loss_sum = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, (z0, zu, full_img, gt_xyxy, gt_valid, sk) in enumerate(loader, 1):
            z0 = z0.to(device, non_blocking=True)
            zu = zu.to(device, non_blocking=True)
            full_img = full_img.to(device, non_blocking=True)
            gt_xyxy = gt_xyxy.to(device, non_blocking=True)
            gt_valid = gt_valid.to(device, non_blocking=True)
            sk = sk.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=args.fp16, dtype=torch.float16):
                out = detector(z0, full_img, online_template=zu)
                loss, _ = criterion(
                    {k: v.float() if isinstance(v, torch.Tensor) else v for k, v in out.items()},
                    gt_xyxy, gt_valid, sample_kind=sk,
                )
            scaler.scale(loss / float(args.tcgrn_accum)).backward()
            loss_sum += float(loss.item())

            if step % args.tcgrn_accum == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 10.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                ema.update(detector)
                optimizer.zero_grad(set_to_none=True)

        assert module_state_sha256(backbone) == bb_sha_before, "Frozen backbone mutated during TC-GRN training!"
        assert module_state_sha256(network) == net_sha_before, "Frozen network mutated during TC-GRN training!"
        avg_loss = loss_sum / max(len(loader), 1)
        ep_sec = time.perf_counter() - ep_t0

        if epoch in eval_epochs or epoch == args.tcgrn_epochs:
            ema.copy_to(eval_detector)
            audit = audit_tc_grn_on_cal(eval_detector, cal_loader, cal_items, device)
            print(
                f"[TC-GRN Ep {epoch:02d}/{args.tcgrn_epochs}] loss={avg_loss:.4f} sel={audit['selection_score']:.4f} "
                f"tau_det={audit['calibrated_thresholds']['tau_det']:.2f} ({ep_sec:.1f}s)",
                flush=True,
            )
            if audit["selection_score"] > best_sel:
                best_sel = audit["selection_score"]
                best_audit = {"epoch": epoch, **audit}
                torch.save(
                    {
                        "epoch": epoch,
                        "base_checkpoint_sha256": mv2_locked_sha,
                        "backbone_sha256": bb_sha_before,
                        "ema_state_dict": ema.state_dict(),
                        "config": cfg_meta,
                        "probe": probe,
                        "audit": best_audit,
                    },
                    best_ckpt,
                )
        else:
            print(f"[TC-GRN Ep {epoch:02d}/{args.tcgrn_epochs}] loss={avg_loss:.4f} ({ep_sec:.1f}s)", flush=True)

    return best_ckpt, best_audit


def train_and_calibrate_ccv(
    rollout_dir: Path,
    weights_dir: Path,
    device: torch.device,
    seed: int = 3407,
    epochs: int = 25,
) -> Tuple[Path, dict]:
    """Stage 2.2: Train CCV with BCE loss on the 154-seq fit split and fit temp/bias on the 46-seq cal split."""
    set_seed(seed)
    data = torch.load(rollout_dir / "ccv_features.pt", map_location="cpu")
    fit, cal = data["fit"], data["calibration"]

    cal_pos_diag = cal.get("pos_diag", [])
    peak_lo = _quantile_sorted([d[0] for d in cal_pos_diag], 0.10, default=0.15)
    psr_lo = _quantile_sorted([d[1] for d in cal_pos_diag], 0.10, default=3.0)
    score_p10 = _quantile_sorted([d[2] for d in cal_pos_diag], 0.10, default=0.35)

    cal_sc_logits = cal["scalar"][:, 8].numpy()
    cal_mv2_probs = 1.0 / (1.0 + np.exp(-cal_sc_logits))
    cal_y_np = cal["label"].numpy()
    best_sc_th, best_youden = float(min(max(score_p10, 0.25), 0.55)), -1e9
    for th in np.linspace(0.20, 0.60, 41):
        neg_catch = float(np.mean(cal_mv2_probs[cal_y_np == 0] < th)) if (cal_y_np == 0).any() else 0.0
        pos_false = float(np.mean(cal_mv2_probs[cal_y_np == 1] < th)) if (cal_y_np == 1).any() else 0.0
        youden = neg_catch - 1.5 * pos_false
        if youden > best_youden:
            best_youden = youden
            best_sc_th = float(th)

    fit_y = fit["label"]
    n_pos = float((fit_y == 1).sum().item())
    n_neg = float((fit_y == 0).sum().item())
    sw = fit["weight"].clone()
    sw[fit_y == 0] *= n_pos / max(n_neg, 1.0)

    model = CCVHead(in_dim=768, proj_dim=192, num_heads=4, scalar_dim=13).to(device)
    model.set_scalar_stats(
        fit["scalar"].mean(dim=0).to(device),
        fit["scalar"].std(dim=0, unbiased=False).clamp(min=1e-5).to(device),
    )

    loader = DataLoader(TensorDataset(fit["roi"], fit["tpl"], fit["scalar"], fit_y, sw), batch_size=256, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    def eval_logits(d):
        model.eval()
        out = []
        with torch.inference_mode():
            for i in range(0, len(d["scalar"]), 512):
                out.append(
                    model.forward_logits(
                        d["roi"][i : i + 512].to(device).float(),
                        d["tpl"][i : i + 512].to(device).float(),
                        d["scalar"][i : i + 512].to(device),
                    ).cpu()
                )
        return torch.cat(out, dim=0)

    best_loss = float("inf")
    best_sd = None
    for ep in range(1, epochs + 1):
        model.train()
        for r, t, s, y, w in loader:
            r, t, s, y, w = r.to(device).float(), t.to(device).float(), s.to(device), y.to(device), w.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model.forward_logits(r, t, s)
            loss = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        c_log = eval_logits(cal)
        c_loss = float(F.binary_cross_entropy_with_logits(c_log, cal["label"]).item())
        c_auc = _compute_auroc(torch.sigmoid(c_log).numpy(), cal_y_np)
        if c_loss < best_loss:
            best_loss = c_loss
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, 15, 20, epochs):
            print(f"[Stage 2.2 CCV Ep {ep:02d}/{epochs}] cal NLL={c_loss:.4f} AUROC={c_auc:.4f}", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()

    # Temperature and bias calibration on the 46-seq calibration subset (Eq. 5)
    c_logits = eval_logits(cal).to(device)
    c_y_t = cal["label"].to(device)
    log_temp = nn.Parameter(torch.zeros(1, device=device))
    bias = nn.Parameter(torch.zeros(1, device=device))
    cal_opt = torch.optim.Adam([log_temp, bias], lr=0.05)
    for _ in range(150):
        cal_opt.zero_grad()
        tv = torch.exp(log_temp.clamp(-1.6, 2.3))
        bv = bias.clamp(-6.0, 6.0)
        F.binary_cross_entropy_with_logits((c_logits + bv) / tv, c_y_t).backward()
        cal_opt.step()
    cal_temp = float(torch.exp(log_temp.detach().clamp(-1.6, 2.3)).item())
    cal_bias = float(bias.detach().clamp(-6.0, 6.0).item())
    model.set_calibration(cal_temp, cal_bias)

    cal_probs = torch.sigmoid((c_logits + cal_bias) / cal_temp).cpu().numpy()
    brier, ece = _compute_brier_ece(cal_probs, cal_y_np)
    auroc = _compute_auroc(cal_probs, cal_y_np)

    # F0.5 threshold tau_tpl for AGT admission strictly on calibration subset
    pos_mask, neg_mask = (cal_y_np == 1), (cal_y_np == 0)
    best_tpl = (0.0, 0.85)
    for th in np.unique(np.round(cal_probs, 4)):
        pred = cal_probs >= th
        tp = int((pred & pos_mask).sum())
        fp = int((pred & neg_mask).sum())
        fn = int(((~pred) & pos_mask).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f05 = 1.25 * prec * rec / (0.25 * prec + rec) if (prec + rec) > 0 else 0.0
        if (f05, float(th)) > best_tpl:
            best_tpl = (f05, float(th))

    thresholds = {
        "peak_lo": float(peak_lo),
        "psr_lo": float(psr_lo),
        "score_lo": float(best_sc_th),
        "tau_tpl": float(min(max(best_tpl[1], 0.70), 0.92)),
    }
    weights_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = weights_dir / "ccv_head.pt"
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "config": {
                "in_dim": 768,
                "proj_dim": 192,
                "num_heads": 4,
                "scalar_dim": 13,
                "scalar_names": list(SCALAR_FEATURE_NAMES),
            },
            "calibration": {"temp": cal_temp, "bias": cal_bias},
            "thresholds": thresholds,
            "seed": seed,
        },
        ckpt_path,
    )
    print(f"[Stage 2.2 CCV Done] AUROC={auroc:.4f} Brier={brier:.4f} ECE={ece:.4f}", flush=True)
    return ckpt_path, {"auroc": auroc, "brier": brier, "ece": ece, "thresholds": thresholds}


@torch.inference_mode()
def calibrate_inference_params(
    network,
    roi_sampler: RoiGridSampler,
    ccv_head: CCVHead,
    detector: TCGRNDetector,
    cfg,
    cal_index: dict,
    cal_items: list,
    train_dir: Path,
    base_thresholds: dict,
    tau_det: float,
    tau_abs: float,
    device: torch.device,
) -> dict:
    """Stage 2.3: Calibrate tau_verify, trigger rule, AGT interval, and presence hysteresis on cal46."""
    from lib.train.data.processing_utils import sample_target

    preprocessor = GVATrackPreprocessor(device)
    cal_seqs_meta = cal_index["seqs"]
    search_size = int(cfg.TEST.SEARCH_SIZE)
    search_factor = float(cfg.TEST.SEARCH_FACTOR)
    template_size = int(cfg.TEST.TEMPLATE_SIZE)
    template_factor = float(cfg.TEST.TEMPLATE_FACTOR)

    max_per_group = 350
    cat2_all = [it for it in cal_items if "cat2" in it["tags"]]
    cat2_items = cat2_all[:: max(1, len(cat2_all) // max_per_group)][:max_per_group]
    abs_all = [it for it in cal_items if "absent" in it["tags"]]
    abs_items = abs_all[:: max(1, len(abs_all) // max_per_group)][:max_per_group]
    mis_all = [it for it in cal_items if "mismatch" in it["tags"]]
    mis_items = mis_all[:: max(1, len(mis_all) // max_per_group)][:max_per_group]

    def eval_verify_items(items, is_pos: bool):
        records = []
        for it in items:
            tpl_meta = cal_seqs_meta[it["tpl_seq"]]
            img0 = load_image_rgb(frame_path(train_dir, it["tpl_seq"], 0))
            z0_p, _, _ = sample_target(img0, tpl_meta["init_box"], template_factor, output_sz=template_size)
            z0_t = preprocessor.process(z0_p)

            full_img = load_image_rgb(frame_path(train_dir, it["seq"], it["frame"]))
            H, W = full_img.shape[:2]
            full_lb, lb_scale, lb_ox, lb_oy = letterbox_full_frame(full_img, (512, 640))
            full_t = normalize_tensor(full_lb).unsqueeze(0).to(device)
            det_out = detector(z0_t, full_t, online_template=z0_t)
            dets = decode_topk_detections(
                det_out["pred_boxes"].float(), det_out["pred_scores"].float(), topk=5, iou_thresh=0.45
            )[0].cpu()
            cands, scores = select_candidates_from_dets(
                dets.tolist(), W, H, lb_scale, lb_ox, lb_oy,
                tau_det=tau_det, adaptive_relax=True, max_topk=5, relax_factor=0.75, relax_cap=3,
            )
            verified = verify_candidates(
                network, roi_sampler, ccv_head, preprocessor, z0_t,
                full_img, cands, scores, sample_target,
                search_factor=search_factor, search_size=search_size,
                min_cand_wh=20.0, device=device,
            )
            max_rel = max([v["p_rel"] for v in verified], default=0.0)
            recs = [
                {"p_rel": float(v["p_rel"]), "iou": float(box_iou_single(v["box"], it["gt_box"])) if is_pos else 0.0}
                for v in verified
            ]
            records.append({"max_rel": float(max_rel), "verified": recs})
        return records

    cat2_rec = eval_verify_items(cat2_items, True)
    abs_rec = eval_verify_items(abs_items, False)
    mis_rec = eval_verify_items(mis_items, False)

    best_tau_verify, best_obj = 0.50, -1e9
    for th in np.linspace(0.50, 0.96, 47):
        hit_rec = float(np.mean([any(v["p_rel"] >= th and v["iou"] >= 0.3 for v in r["verified"]) for r in cat2_rec])) if cat2_rec else 0.0
        abs_fp = float(np.mean([r["max_rel"] >= th for r in abs_rec])) if abs_rec else 0.0
        mis_fp = float(np.mean([r["max_rel"] >= th for r in mis_rec])) if mis_rec else 0.0
        obj = hit_rec - 0.8 * abs_fp - 0.5 * mis_fp
        if obj > best_obj:
            best_obj = obj
            best_tau_verify = float(th)

    base_params = {
        "search_size": search_size,
        "search_factor": search_factor,
        "template_size": template_size,
        "template_factor": template_factor,
        "update_interval": 200,
        "tcgrn_fp16": False,
        "peak_lo": float(base_thresholds["peak_lo"]),
        "psr_lo": float(base_thresholds["psr_lo"]),
        "score_lo": float(base_thresholds["score_lo"]),
        "tau_tpl": float(base_thresholds["tau_tpl"]),
        "tau_anchor": 0.55,
        "tpl_min_streak": 5,
        "tau_det": float(tau_det),
        "tau_abs": float(tau_abs),
        "tau_verify": float(best_tau_verify),
        "enter_streak": 3,
        "cooldown_frames": 5,
        "min_cand_wh": 20.0,
    }

    cal_seqs = []
    for sid in sorted(cal_seqs_meta.keys()):
        meta = cal_seqs_meta[sid]
        ir = json.loads((train_dir / sid / "IR_label.json").read_text(encoding="utf-8"))
        cal_seqs.append(
            {
                "id": sid,
                "init_bbox": meta["init_box"],
                "frames": [str(frame_path(train_dir, sid, i)) for i in range(meta["num_frames"])],
                "exist": ir["exist"],
                "gt_rect": ir["gt_rect"],
            }
        )

    # Select trigger rule and AGT policy on the 46-seq calibration subset
    best_trig, best_trig_score = None, -1e9
    trig_trajs = {}
    for op in ("score_or_corner_and", "corner_and", "and"):
        p_try = {**base_params, "trigger_op": op, "agt_policy": "fixed_z0"}
        aucs, op_trajs = [], []
        tot_calls = tot_fr = 0
        for seq in cal_seqs:
            rows, st = run_sequence(
                network, roi_sampler, seq, mode="no_presence",
                detector=detector, ccv_head=ccv_head, params=p_try, device=device, use_cached_fwd=True,
            )
            m = evaluate_sequence([r["box"] for r in rows], [True] * len(rows), seq["gt_rect"], seq["exist"])
            aucs.append(float(m["AUC"]))
            op_trajs.append((seq, rows))
            tot_calls += st["tcgrn_calls"]
            tot_fr += st["tracked_frames"]
        mean_auc = float(np.mean(aucs) * 100.0)
        call_pct = 100.0 * tot_calls / max(tot_fr, 1)
        trig_trajs[op] = (mean_auc, op_trajs)
        sel_val = mean_auc - 0.02 * call_pct - max(0.0, call_pct - 25.0) * 0.1
        if sel_val > best_trig_score:
            best_trig_score = sel_val
            best_trig = op

    best_menu_auc = -1e9
    chosen_pol, trajs = "fixed_z0", trig_trajs[best_trig][1]
    for pol in AGTTemplateController.VALID_POLICIES:
        if pol == "fixed_z0":
            mean_auc, cur_trajs = trig_trajs[best_trig]
        else:
            p_try = {**base_params, "trigger_op": best_trig, "agt_policy": pol}
            aucs, cur_trajs = [], []
            for seq in cal_seqs:
                rows, _ = run_sequence(
                    network, roi_sampler, seq, mode="no_presence",
                    detector=detector, ccv_head=ccv_head, params=p_try, device=device, use_cached_fwd=True,
                )
                m = evaluate_sequence([r["box"] for r in rows], [True] * len(rows), seq["gt_rect"], seq["exist"])
                aucs.append(float(m["AUC"]))
                cur_trajs.append((seq, rows))
            mean_auc = float(np.mean(aucs) * 100.0)
        if mean_auc > best_menu_auc:
            best_menu_auc = mean_auc
            chosen_pol, trajs = pol, cur_trajs

    # Calibrate presence hysteresis parameters on the 46-seq calibration subset
    candidates = []
    for tau_abs_scale in (0.85, 1.00):
        for tau_rel_abs in (0.35, 0.45, 0.55):
            for tau_ema_abs in (0.40, 0.50, 0.60, 0.70):
                pres_cfg = {
                    "enable_presence_gating": True,
                    "tau_abs": float(base_params["tau_abs"]) * tau_abs_scale,
                    "tau_verify": float(base_params["tau_verify"]),
                    "presence_k_enter": 1,
                    "presence_tau_rel_abs": tau_rel_abs,
                    "presence_tau_ema_abs": tau_ema_abs,
                    "presence_tau_recover": 0.50,
                    "presence_latched": True,
                }
                sa_vals, vis_tot, vis_fa, abs_tot, abs_hit = [], 0, 0, 0, 0
                for seq, rows in trajs:
                    in_abs = False
                    pres_out = [True]
                    for fr_idx, r in enumerate(rows[1:], 1):
                        pres, in_abs = update_presence_hysteresis(
                            active_lost=bool(r["reloc_active"]),
                            jumped=bool(r["jumped"]),
                            lost_streak=int(r["lost_streak"]),
                            det_max=r["det_max"],
                            max_v_rel=r["max_v_rel"],
                            p_rel_local=float(r["p_rel"]),
                            p_rel_ema=float(r["p_rel_ema"]),
                            in_absent=in_abs,
                            params=pres_cfg,
                        )
                        pres_out.append(bool(pres))
                        if bool(seq["exist"][fr_idx]):
                            vis_tot += 1
                            if not pres:
                                vis_fa += 1
                        else:
                            abs_tot += 1
                            if not pres:
                                abs_hit += 1
                    sa_vals.append(float(evaluate_sequence([r["box"] for r in rows], pres_out, seq["gt_rect"], seq["exist"])["SA"]))
                candidates.append(
                    {
                        "presence_cfg": pres_cfg,
                        "sa_pct": float(np.mean(sa_vals) * 100.0),
                        "vis_fa": vis_fa / max(vis_tot, 1),
                        "abs_rec": abs_hit / max(abs_tot, 1),
                    }
                )

    chosen_pres = None
    for vfa_lim, rec_lim in ((0.015, 0.40), (0.025, 0.35), (0.030, 0.00)):
        feas = [c for c in candidates if c["vis_fa"] <= vfa_lim and c["abs_rec"] >= rec_lim]
        if feas:
            chosen_pres = max(feas, key=lambda c: c["sa_pct"])
            break
    if chosen_pres is None:
        chosen_pres = max(candidates, key=lambda c: c["sa_pct"])

    return {
        **base_params,
        "trigger_op": best_trig,
        "agt_policy": chosen_pol,
        **chosen_pres["presence_cfg"],
    }


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-dir", type=Path, required=True, help="Path to Anti-UAV410/train (200 sequences)")
    p.add_argument("--backbone-ckpt", type=Path, required=True, help="Frozen Stage-1 MixFormerV2-B checkpoint")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for trained modules & config")
    p.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    p.add_argument("--mv2-root", type=Path, default=None)
    p.add_argument("--stage", choices=("all", "rollout", "train-tcgrn", "train-ccv", "calibrate"), default="all")
    p.add_argument("--tcgrn-epochs", type=int, default=14)
    p.add_argument("--tcgrn-epoch-size", type=int, default=14000)
    p.add_argument("--tcgrn-bs", type=int, default=4)
    p.add_argument("--tcgrn-accum", type=int, default=4)
    p.add_argument("--tcgrn-lr", type=float, default=2e-4)
    p.add_argument("--tcgrn-eval-epochs", type=str, default="2,4,6,8,10,12,13,14")
    p.add_argument("--tap-blocks", type=str, default="2,5,7")
    p.add_argument("--disable-p2", action="store_true")
    p.add_argument("--ccv-epochs", type=int, default=25)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=3407)
    return p.parse_args()


def main():
    args = parse_args()
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    set_seed(args.seed)
    ensure_mixformerv2_path(args.mv2_root)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rollout_dir = args.out_dir / "rollout"
    weights_dir = args.out_dir / "weights"

    splits = load_split_manifests(args.splits_dir)
    mv2_sha = sha256_file(args.backbone_ckpt)
    net, cfg = build_and_load_mv2_network(
        ckpt_path=args.backbone_ckpt,
        device=device,
        mv2_root=args.mv2_root,
        yaml_name="288_depth8_score",
        search_factor=4.5,
        template_factor=2.0,
        freeze=True,
    )
    roi_sampler = RoiGridSampler(pool_size=4).to(device).eval()

    if args.stage in ("all", "rollout"):
        rollout_train_trajectories(
            net, roi_sampler, cfg, splits, args.train_dir, rollout_dir, device,
            seed=args.seed, resume=args.resume,
        )
        if args.stage == "rollout":
            return

    index = build_train_rollout_index(rollout_dir, args.train_dir)
    cal_items = build_cal_audit_items(index["calibration"], seed=args.seed)
    cal_ds = CalibrationAuditDataset(cal_items, index["calibration"]["seqs"], args.train_dir)
    cal_loader = DataLoader(cal_ds, batch_size=16, shuffle=False, num_workers=args.workers, pin_memory=True)

    tcgrn_ckpt = weights_dir / "tc_grn_best.pt"
    ccv_ckpt = weights_dir / "ccv_head.pt"

    if args.stage in ("all", "train-tcgrn"):
        tcgrn_ckpt, best_audit = train_tc_grn(
            args, net, index, cal_items, cal_loader, mv2_sha, args.out_dir, device
        )
        if args.stage == "train-tcgrn":
            return
    else:
        best_audit = torch.load(tcgrn_ckpt, map_location="cpu")["audit"]

    if args.stage in ("all", "train-ccv"):
        ccv_ckpt, _ = train_and_calibrate_ccv(
            rollout_dir, weights_dir, device, seed=args.seed, epochs=args.ccv_epochs
        )
        if args.stage == "train-ccv":
            return

    if args.stage in ("all", "calibrate"):
        ccv_head, ccv_payload = load_ccv_head(ccv_ckpt, device=device, expected_scalar_dim=13)
        detector, _ = load_tc_grn(net.backbone, tcgrn_ckpt, device=device, require_explicit_config=True)
        locked_params = calibrate_inference_params(
            network=net,
            roi_sampler=roi_sampler,
            ccv_head=ccv_head,
            detector=detector,
            cfg=cfg,
            cal_index=index["calibration"],
            cal_items=cal_items,
            train_dir=args.train_dir,
            base_thresholds=ccv_payload["thresholds"],
            tau_det=float(best_audit["calibrated_thresholds"]["tau_det"]),
            tau_abs=float(best_audit["calibrated_thresholds"]["tau_abs"]),
            device=device,
        )
        out_cfg = args.out_dir / "calibrated_inference_config.json"
        out_cfg.write_text(json.dumps({"inference": locked_params}, indent=2) + "\n", encoding="utf-8")
        print(f"=== Stage 2 Complete -> saved calibrated config to {out_cfg} ===", flush=True)


if __name__ == "__main__":
    main()
