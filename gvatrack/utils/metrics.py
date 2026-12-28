"""Exact OPE (AUC, P, NP), State Accuracy (SA/mSA, Eq. 8), and cluster-paired bootstrap (Section 4.2).

Pure NumPy implementation requiring no external evaluation repository.
Supports both decoupled `continuous` and `empty_on_absent` evaluation protocols.
"""

from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np


def box_iou_single(b1: Sequence[float], b2: Sequence[float]) -> float:
    x0_1, y0_1, w1, h1 = [float(x) for x in b1]
    x0_2, y0_2, w2, h2 = [float(x) for x in b2]
    ox0 = max(x0_1, x0_2)
    oy0 = max(y0_1, y0_2)
    ox1 = min(x0_1 + w1, x0_2 + w2)
    oy1 = min(y0_1 + h1, y0_2 + h2)
    if ox1 <= ox0 or oy1 <= oy0:
        return 0.0
    inter = (ox1 - ox0) * (oy1 - oy0)
    return inter / max(w1 * h1 + w2 * h2 - inter, 1e-12)


def evaluate_sequence(
    boxes: Sequence[Sequence[float]],
    present: Sequence[bool],
    gt_rect: Sequence[Sequence[float]],
    exist: Sequence[int],
    output_mode: str = "continuous",
    return_curves: bool = False,
) -> Dict[str, object]:
    """Compute exact Anti-UAV410 / DUT / CST OPE and State Accuracy (Eq. 8).

    Args:
        boxes: Per-frame `[x, y, w, h]` predicted boxes (or `[]` for absent frames).
        present: Per-frame boolean presence predictions `v_hat_t`.
        gt_rect: Per-frame ground-truth `[x, y, w, h]` boxes.
        exist: Per-frame ground-truth visibility flags `{0, 1}`.
        output_mode: `"continuous"` evaluates OPE on continuous location estimates `b_hat_t`
            and SA on `(b_hat_t, v_hat_t)`; `"empty_on_absent"` zeros out predicted boxes
            where `v_hat_t == False` prior to both OPE and SA.
        return_curves: Whether to include 21-point success, 51-point precision, and
            51-point normalized precision curves.
    """
    if output_mode not in ("continuous", "empty_on_absent"):
        raise ValueError(f"Unknown output_mode: {output_mode}")
    assert len(boxes) == len(present) == len(gt_rect) == len(exist)

    # State Accuracy (SA, Eq. 8)
    sa_vals = []
    for i, (b, p, g, e) in enumerate(zip(boxes, present, gt_rect, exist)):
        pred = [float(v) for v in b] if (p or i == 0) else []
        if not bool(e):
            sa_vals.append(1.0 if len(pred) in (0, 1) else 0.0)
        else:
            if len(g) < 4 or sum(g) == 0:
                continue
            sa_vals.append(box_iou_single(pred, g) if len(pred) == 4 else 0.0)
    sa = float(np.mean(sa_vals)) if sa_vals else 0.0

    # Dense prediction matrix for OPE (AUC, P@20px, NP@0.2)
    if output_mode == "empty_on_absent":
        eff_boxes = [b if (p or i == 0) else [] for i, (b, p) in enumerate(zip(boxes, present))]
    else:
        eff_boxes = boxes

    dense = np.array([b if len(b) == 4 else [0.0, 0.0, 0.0, 0.0] for b in eff_boxes], dtype=np.float64)
    anno = np.array([g if len(g) == 4 else [0.0, 0.0, 0.0, 0.0] for g in gt_rect], dtype=np.float64)
    dense[0] = anno[0]

    # Success (AUC) & Precision (P@20px)
    x1 = np.maximum(dense[:, 0], anno[:, 0])
    y1 = np.maximum(dense[:, 1], anno[:, 1])
    x2 = np.minimum(dense[:, 0] + dense[:, 2], anno[:, 0] + anno[:, 2])
    y2 = np.minimum(dense[:, 1] + dense[:, 3], anno[:, 1] + anno[:, 3])
    inter = np.maximum(x2 - x1, 0.0) * np.maximum(y2 - y1, 0.0)
    union = np.prod(dense[:, 2:], axis=1) + np.prod(anno[:, 2:], axis=1) - inter
    ious = np.clip(inter / (union + np.finfo(float).eps), 0.0, 1.0)
    valid_gt = np.sum(anno > 0, axis=1) == 4
    ious[~valid_gt] = -1.0

    c1 = dense[:, :2] + (dense[:, 2:] - 1.0) / 2.0
    c2 = anno[:, :2] + (anno[:, 2:] - 1.0) / 2.0
    ce = np.sqrt(np.sum((c1 - c2) ** 2, axis=1))
    ce[~valid_gt] = -1.0

    thr_iou = np.linspace(0.0, 1.0, 21)[None, :]
    thr_ce = np.arange(0, 51)[None, :]
    succ_curve = np.mean(ious[:, None] > thr_iou, axis=0)
    prec_curve = np.mean(ce[:, None] <= thr_ce, axis=0)
    auc = float(np.mean(succ_curve))
    p20 = float(prec_curve[20])

    # Normalized Precision (NP@0.2, matching standard PyTracking / Anti-UAV410 protocol)
    pred_ff = dense.copy()
    for i in range(1, len(pred_ff)):
        if pred_ff[i, 2] <= 0.0 or pred_ff[i, 3] <= 0.0 or not np.isfinite(pred_ff[i]).all():
            pred_ff[i] = pred_ff[i - 1]
    valid_norm = (anno[:, 2] > 0.0) & (anno[:, 3] > 0.0)
    wh = np.where(valid_norm[:, None], anno[:, 2:], 1.0)
    pc = pred_ff[:, :2] + 0.5 * (pred_ff[:, 2:] - 1.0)
    ac = anno[:, :2] + 0.5 * (anno[:, 2:] - 1.0)
    norm_err = np.sqrt(np.sum(((pc - ac) / wh) ** 2, axis=1))
    norm_err = np.where(valid_norm, norm_err, -1.0)

    thr_norm = np.arange(0, 51, dtype=np.float64) / 100.0
    norm_curve = np.mean(norm_err[:, None] <= thr_norm[None, :], axis=0)
    p_norm = float(norm_curve[20])

    out: Dict[str, object] = {
        "AUC": auc,
        "P": p20,
        "P_Norm": p_norm,
        "SA": sa,
        "P_Norm_curve_AUC": float(np.mean(norm_curve)),
    }
    if return_curves:
        out["success_curve"] = succ_curve.tolist()
        out["precision_curve"] = prec_curve.tolist()
        out["norm_precision_curve"] = norm_curve.tolist()
    return out


def aggregate_sequence_metrics(per_seq_rows: Sequence[dict]) -> dict:
    """Macro-average per-sequence AUC, P, NP, SA (%), and aggregate runtime counters."""
    n = max(len(per_seq_rows), 1)
    tot_t = sum(float(x.get("model_seconds", 0.0)) for x in per_seq_rows)
    tot_f = sum(max(int(x.get("frames", 1)) - 1, 0) for x in per_seq_rows)
    return {
        "n_sequences": len(per_seq_rows),
        "frames": sum(int(x.get("frames", 0)) for x in per_seq_rows),
        "AUC_pct": 100.0 * sum(float(x["AUC"]) for x in per_seq_rows) / n,
        "SA_pct": 100.0 * sum(float(x["SA"]) for x in per_seq_rows) / n,
        "P20_pct": 100.0 * sum(float(x["P"]) for x in per_seq_rows) / n,
        "P_Norm_pct": 100.0 * sum(float(x["P_Norm"]) for x in per_seq_rows) / n,
        "fps": float(tot_f / tot_t) if tot_t > 0 else 0.0,
        "tcgrn_calls": sum(int(x.get("tcgrn_calls", 0)) for x in per_seq_rows),
        "jumps": sum(int(x.get("jumps", 0)) for x in per_seq_rows),
        "absent_preds": sum(int(x.get("absent_preds", 0)) for x in per_seq_rows),
        "tpl_updates": sum(int(x.get("tpl_updates", 0)) for x in per_seq_rows),
    }


def compute_presence_confusion(seqs: Sequence[dict], rows_by_id: Dict[str, List[dict]]) -> dict:
    """Compute frame-level absence recall and visible false-absence rate over update frames."""
    tp_vis = fn_vis = tn_abs = fp_abs = 0
    for seq in seqs:
        sid = seq["id"]
        rows = rows_by_id[sid]
        for i in range(1, len(rows)):
            ex = int(seq["exist"][i])
            pr = 1 if bool(rows[i]["present"]) else 0
            if ex == 1:
                if pr == 1:
                    tp_vis += 1
                else:
                    fn_vis += 1
            else:
                if pr == 0:
                    tn_abs += 1
                else:
                    fp_abs += 1
    return {
        "tracked_frames": tp_vis + fn_vis + tn_abs + fp_abs,
        "visible_update_frames": tp_vis + fn_vis,
        "absent_frames": tn_abs + fp_abs,
        "tp_vis": tp_vis,
        "fn_vis_false_absent": fn_vis,
        "tn_abs_recalled": tn_abs,
        "fp_abs_missed": fp_abs,
        "abs_recall_pct": 100.0 * tn_abs / max(tn_abs + fp_abs, 1),
        "vis_fa_pct": 100.0 * fn_vis / max(tp_vis + fn_vis, 1),
    }


def compute_jump_events_audit(
    seqs: Sequence[dict],
    rows_by_id: Dict[str, List[dict]],
    total_tcgrn_calls: int,
) -> dict:
    """Audit global resynchronization accuracy (IoU >= 0.3 / 0.5 and 30-frame post-jump IoU)."""
    tot_jumps = vis_jumps = abs_jumps = 0
    jump_ious: List[float] = []
    post30_ious: List[float] = []

    for seq in seqs:
        sid = seq["id"]
        rows = rows_by_id[sid]
        gt_rect = seq["gt_rect"]
        exist = seq["exist"]
        T = len(rows)
        ov = []
        gt_valid = []
        for idx in range(T):
            ex = bool(exist[idx])
            g = gt_rect[idx]
            gv = ex and len(g) == 4 and float(g[2]) > 0.0 and float(g[3]) > 0.0
            gt_valid.append(gv)
            ov.append(box_iou_single(rows[idx]["box"], g) if gv else 0.0)

        for idx in range(1, T):
            if not rows[idx].get("jumped"):
                continue
            tot_jumps += 1
            ex = bool(exist[idx])
            gv = gt_valid[idx]
            end_t = min(T, idx + 30)
            p30_vals = [ov[k] for k in range(idx, end_t) if gt_valid[k]]
            p30_mean = float(np.mean(p30_vals)) if p30_vals else None
            if gv:
                vis_jumps += 1
                jump_ious.append(float(ov[idx]))
                if p30_mean is not None:
                    post30_ious.append(p30_mean)
            elif not ex:
                abs_jumps += 1

    j_arr = np.asarray(jump_ious, dtype=np.float64)
    p30_arr = np.asarray(post30_ious, dtype=np.float64)
    return {
        "total_tcgrn_calls": int(total_tcgrn_calls),
        "total_jumps": int(tot_jumps),
        "visible_jumps": int(vis_jumps),
        "absent_frame_false_jumps": int(abs_jumps),
        "visible_jump_iou_ge03_pct": 100.0 * float((j_arr >= 0.30).mean()) if len(j_arr) else 0.0,
        "visible_jump_iou_ge05_pct": 100.0 * float((j_arr >= 0.50).mean()) if len(j_arr) else 0.0,
        "visible_jump_mean_iou": float(j_arr.mean()) if len(j_arr) else 0.0,
        "post_jump_30f_mean_iou": float(p30_arr.mean()) if len(p30_arr) else 0.0,
    }


def paired_cluster_bootstrap(
    control_rows: Sequence[dict],
    candidate_rows: Sequence[dict],
    source_by_id: Optional[Dict[str, str]] = None,
    draws: int = 10_000,
    seed: int = 3407,
) -> dict:
    """Cluster-paired bootstrap 95% confidence intervals (10,000 draws, Section 4.2)."""
    ctrl = {
        r["id"]: (
            r.get("source_group", r["id"]),
            np.array([float(r["AUC"]), float(r["SA"]), float(r["P"]), float(r["P_Norm"])], dtype=np.float64),
        )
        for r in control_rows
    }
    cand = {
        r["id"]: (
            r.get("source_group", r["id"]),
            np.array([float(r["AUC"]), float(r["SA"]), float(r["P"]), float(r["P_Norm"])], dtype=np.float64),
        )
        for r in candidate_rows
    }
    names = sorted(set(ctrl) & set(cand))
    if len(names) != len(ctrl) or len(names) != len(cand):
        raise ValueError(f"Mismatched sequence IDs: ctrl={len(ctrl)}, cand={len(cand)}, inter={len(names)}")

    grouped = defaultdict(list)
    for idx, name in enumerate(names):
        grp = source_by_id.get(name) if source_by_id else None
        if not grp:
            grp = cand[name][0] or name
        grouped[grp].append(idx)
    sources = sorted(grouped)

    delta = np.round(
        100.0 * (np.stack([cand[n][1] for n in names]) - np.stack([ctrl[n][1] for n in names])),
        12,
    )
    blocks = [grouped[s] for s in sources]
    counts = np.array([len(b) for b in blocks], dtype=np.float64)
    sums = np.stack([delta[b].sum(axis=0) for b in blocks])

    sampled = np.random.default_rng(seed).integers(len(sources), size=(draws, len(sources)))
    draws_arr = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)[:, None]
    ci = np.percentile(draws_arr, [2.5, 97.5], axis=0)
    means = delta.mean(axis=0)

    metric_names = ("AUC", "SA", "P20", "P_Norm")
    return {
        "n_sequences": len(names),
        "n_clusters": len(sources),
        "draws": int(draws),
        "seed": int(seed),
        "metrics_pp": {
            m: {"mean": float(means[i]), "ci95": ci[:, i].tolist()}
            for i, m in enumerate(metric_names)
        },
    }
