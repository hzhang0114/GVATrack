"""Closed-loop GVATrack dual-branch tracking engine (Sections 3.1–3.3).

Supported modes (aligning directly with Tables 1 and 4–6):
  - `baseline`     : MixFormerV2-B local tracker with periodic 200-frame highest-score update (Table 4 ID 1)
  - `fixed_z0`     : Local tracker with permanently fixed initial template `z0`
  - `agt_only`     : Local branch + CCV local reliability + AGT template control (Table 4 ID 2)
  - `tc_grn_only`  : Fixed `z0` + on-demand TC-GRN raw top-1 resync without CCV (Table 4 ID 3)
  - `no_presence`  : Full TC-GRN + CCV verification + AGT with presence prediction disabled (Table 6 Row 3)
  - `gvatrack`     : Full GVATrack with decoupled box estimation and presence prediction (Table 4 ID 5)
"""

from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from gvatrack.backbone.mv2_adapter import (
    RoiGridSampler,
    build_causal_scalar_features,
    clip_box_margin,
    edge_1d_stats_torch,
    extract_template_only_features,
    forward_mv2_cached_with_features,
    forward_mv2_with_features,
    map_box_back_around,
)
from gvatrack.data.datasets import letterbox_full_frame, load_image_rgb, normalize_tensor
from gvatrack.models.agt import AGTTemplateController, CausalTrajectoryTracker
from gvatrack.models.ccv import (
    select_candidates_from_dets,
    select_verified_candidate,
    update_presence_hysteresis,
)
from gvatrack.models.tc_grn import decode_topk_detections


VALID_MODES = (
    "baseline",
    "fixed_z0",
    "agt_only",
    "tc_grn_only",
    "no_presence",
    "gvatrack",
)


class GVATrackPreprocessor:
    """GPU image normalization matching MixFormerV2."""

    def __init__(self, device: torch.device):
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def process(self, img_arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(img_arr).to(self.device, non_blocking=False).float()
        t = t.permute(2, 0, 1).unsqueeze(0) / 255.0
        return (t - self.mean) / self.std


@torch.inference_mode()
def extract_candidate_descriptors_batch(
    backbone,
    preprocessor: GVATrackPreprocessor,
    image_rgb: np.ndarray,
    boxes_xywh: List[List[float]],
    z0_tensor: torch.Tensor,
    sample_target_fn,
    template_factor: float = 2.0,
    template_size: int = 128,
    min_desc_wh: float = 1.0,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[np.ndarray]]:
    """Extract normalized candidate template prototypes under symmetric `(z0, zk)` context (Section 3.3)."""
    if not boxes_xywh:
        return [], [], []
    z_list = []
    for bx, by, bw, bh in boxes_xywh:
        bw = max(float(bw), float(min_desc_wh))
        bh = max(float(bh), float(min_desc_wh))
        patch, _, _ = sample_target_fn(
            image_rgb, [float(bx), float(by), bw, bh], template_factor, output_sz=template_size
        )
        z_list.append(preprocessor.process(patch))
    zk_batch = torch.cat(z_list, dim=0)
    z0_batch = z0_tensor.expand(len(z_list), -1, -1, -1)
    feat_out = extract_template_only_features(backbone, z0_batch, zk_batch)
    raw_list = [feat_out["raw_ot"][i : i + 1].detach().cpu() for i in range(len(z_list))]
    unit_list = [feat_out["unit_ot"][i].detach().cpu().numpy().astype(np.float32) for i in range(len(z_list))]
    return z_list, raw_list, unit_list


@torch.inference_mode()
def verify_candidates(
    network,
    roi_sampler: RoiGridSampler,
    ccv_head,
    preprocessor: GVATrackPreprocessor,
    z0_tensor: torch.Tensor,
    image: np.ndarray,
    candidates_xyxy: List[List[float]],
    det_scores: List[float],
    sample_target_fn,
    search_factor: float = 4.5,
    search_size: int = 288,
    min_cand_wh: float = 20.0,
    device: Optional[torch.device] = None,
    verify_tpl2: Optional[torch.Tensor] = None,
) -> List[dict]:
    """Batch-verify TC-GRN proposals under clean `(z0, z0)` anchor reference (Section 3.2, Fig. 4)."""
    from lib.utils.box_ops import box_cxcywh_to_xyxy

    M = len(candidates_xyxy)
    if M == 0:
        return []
    H, W = image.shape[:2]
    if device is None:
        device = z0_tensor.device

    srch_list, cand_states, resize_factors, raw_boxes = [], [], [], []
    for x1, y1, x2, y2 in candidates_xyxy:
        cx = 0.5 * (float(x1) + float(x2))
        cy = 0.5 * (float(y1) + float(y2))
        raw_w = max(float(x2) - float(x1), 1.0)
        raw_h = max(float(y2) - float(y1), 1.0)
        raw_boxes.append(clip_box_margin([float(x1), float(y1), raw_w, raw_h], H, W, margin=10))
        cw = max(float(x2) - float(x1), min_cand_wh)
        ch = max(float(y2) - float(y1), min_cand_wh)
        c_state = [cx - 0.5 * cw, cy - 0.5 * ch, cw, ch]
        patch, rf, _ = sample_target_fn(image, c_state, search_factor, output_sz=search_size)
        srch_list.append(preprocessor.process(patch))
        cand_states.append(c_state)
        resize_factors.append(rf)

    srch_batch = torch.cat(srch_list, dim=0)
    z0_batch = z0_tensor.expand(M, -1, -1, -1)
    tpl2_batch = z0_batch if verify_tpl2 is None else verify_tpl2.expand(M, -1, -1, -1)

    # Stateless forward so cached local online template states are never mutated
    out_dict, s_feat, t_feat = forward_mv2_with_features(
        network, z0_batch, tpl2_batch, srch_batch, softmax=True, run_score_head=True
    )
    pred_boxes = out_dict["pred_boxes"].view(M, 4)
    score_logits = out_dict["pred_scores"].view(M)

    pl, rl, el = edge_1d_stats_torch(out_dict["prob_l"])
    pr, rr, er = edge_1d_stats_torch(out_dict["prob_r"])
    pt, rt, et = edge_1d_stats_torch(out_dict["prob_t"])
    pb, rb, eb = edge_1d_stats_torch(out_dict["prob_b"])

    pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)
    roi_feat = roi_sampler(s_feat, pred_xyxy)
    tpl_feat = F.adaptive_avg_pool2d(t_feat, (4, 4))

    scalars = []
    mapped_boxes = []
    for i in range(M):
        pb_list = (pred_boxes[i] * float(search_size) / float(resize_factors[i])).tolist()
        bx = clip_box_margin(
            map_box_back_around(cand_states[i], pb_list, resize_factors[i], search_size),
            H, W, margin=10,
        )
        mapped_boxes.append(bx)
        scalars.append(
            build_causal_scalar_features(
                peak_l=float(pl[i].item()), peak_r=float(pr[i].item()),
                peak_t=float(pt[i].item()), peak_b=float(pb[i].item()),
                psr_l=float(rl[i].item()), psr_r=float(rr[i].item()),
                psr_t=float(rt[i].item()), psr_b=float(rb[i].item()),
                entropy_l=float(el[i].item()), entropy_r=float(er[i].item()),
                entropy_t=float(et[i].item()), entropy_b=float(eb[i].item()),
                score_logit=float(score_logits[i].item()),
                box=bx,
                prev_box=cand_states[i],
            )
        )

    sc_t = torch.tensor(scalars, dtype=torch.float32, device=device)
    rel_probs = ccv_head(roi_feat, tpl_feat, sc_t).tolist()
    verified = []
    for i in range(M):
        verified.append(
            {
                "box": mapped_boxes[i],
                "raw_box": raw_boxes[i],
                "det_score": float(det_scores[i]),
                "p_rel": float(rel_probs[i]),
                "mv2_score": float(torch.sigmoid(score_logits[i]).item()),
                "cand_idx": i,
            }
        )
    return verified


@torch.inference_mode()
def run_sequence(
    network,
    roi_sampler: RoiGridSampler,
    sequence: dict,
    mode: str = "gvatrack",
    detector=None,
    ccv_head=None,
    params: Optional[dict] = None,
    device: Optional[torch.device] = None,
    use_cached_fwd: bool = True,
) -> Tuple[List[dict], dict]:
    """Run closed-loop GVATrack inference on a single video sequence."""
    from lib.train.data.processing_utils import sample_target
    from lib.utils.box_ops import box_cxcywh_to_xyxy

    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode {mode}; expected one of {VALID_MODES}")

    params = params or {}
    if device is None:
        device = next(network.parameters()).device

    search_size = int(params.get("search_size", 288))
    search_factor = float(params.get("search_factor", 4.5))
    template_size = int(params.get("template_size", 128))
    template_factor = float(params.get("template_factor", 2.0))
    update_interval = int(params.get("update_interval", 200))
    use_tcgrn_fp16 = bool(params.get("tcgrn_fp16", False))

    use_local_stats = mode not in ("baseline", "fixed_z0")
    use_ccv = mode in ("agt_only", "no_presence", "gvatrack")
    use_tc_grn = mode in ("tc_grn_only", "no_presence", "gvatrack")
    use_presence = mode == "gvatrack"

    if use_ccv and ccv_head is None:
        raise ValueError(f"Mode {mode} requires ccv_head")
    if use_tc_grn and detector is None:
        raise ValueError(f"Mode {mode} requires TC-GRN detector")

    trigger_op = str(params.get("trigger_op", "corner_and"))
    score_lo = float(params.get("score_lo", 0.36))
    peak_lo = float(params.get("peak_lo", 0.4229844734072685))
    psr_lo = float(params.get("psr_lo", 636.2598190307617))
    tau_det = float(params.get("tau_det", 0.24))
    tau_verify = float(params.get("tau_verify", 0.50))
    enter_streak = int(params.get("enter_streak", 3))
    cooldown_frames = int(params.get("cooldown_frames", 5))
    min_cand_wh = float(params.get("min_cand_wh", 20.0))
    verify_clean_z0 = bool(params.get("verify_clean_z0", True))
    verify_refine_box = bool(params.get("verify_refine_box", True))
    uncal_ccv_head = bool(params.get("uncal_ccv_head", False))

    preprocessor = GVATrackPreprocessor(device)
    img0 = load_image_rgb(Path(sequence["frames"][0]))
    z0_patch, _, _ = sample_target(img0, sequence["init_bbox"], template_factor, output_sz=template_size)
    z0_tensor = preprocessor.process(z0_patch)
    online_template = z0_tensor
    if use_cached_fwd:
        network.set_online(z0_tensor, online_template)

    state_box = [float(v) for v in sequence["init_bbox"]]
    max_pred_score = -1.0
    online_max_template = z0_tensor

    traj_tracker = CausalTrajectoryTracker(window=10)
    traj_tracker.reset(state_box)

    raw_tpl_policy = str(params.get("agt_policy", "agt_150"))
    is_periodic_200 = (raw_tpl_policy == "periodic_200") and (mode not in ("baseline", "fixed_z0"))
    tpl_policy = "fixed_z0" if (not use_ccv or is_periodic_200) else raw_tpl_policy
    agt_ctrl = AGTTemplateController(
        policy=tpl_policy,
        tau_tpl=float(params.get("tau_tpl", 0.8931000232696533)),
        tau_anchor=float(params.get("tau_anchor", 0.55)),
        min_stable_streak=int(params.get("tpl_min_streak", 5)),
    )

    z0_unit_anchor = None
    if agt_ctrl.policy != "fixed_z0":
        init_feat = extract_template_only_features(network.backbone, z0_tensor, z0_tensor)
        z0_unit_anchor = init_feat["unit_ot"][0].detach().cpu().numpy()

    orig_cal = None
    if uncal_ccv_head and ccv_head is not None:
        orig_cal = (float(ccv_head.cal_temp.item()), float(ccv_head.cal_bias.item()))
        ccv_head.set_calibration(1.0, 0.0)

    active_lost = False
    bad_streak = 0
    cooldown = 0
    lost_streak = 0
    in_absent = False

    tcgrn_calls = 0
    jumps = 0
    absent_preds = 0
    tpl_updates = 0
    tpl_check_calls = 0
    cand_counts: List[int] = []

    rows = [
        {
            "frame": 0,
            "box": list(state_box),
            "present": True,
            "template_updated": False,
            "reloc_active": False,
            "jumped": False,
            "lost_streak": 0,
            "p_rel": 1.0,
            "p_rel_ema": 1.0,
            "det_max": None,
            "max_v_rel": None,
            "mv2_score": 1.0,
            "track_seconds": 0.0,
        }
    ]

    try:
        for frame_id, fp in enumerate(sequence["frames"][1:], 1):
            image = load_image_rgb(Path(fp))
            prev_box = rows[-1]["box"]
            H, W = image.shape[:2]

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            tick = time.perf_counter()

            # 1. Local tracking branch
            x_patch, resize_factor, _ = sample_target(image, state_box, search_factor, output_sz=search_size)
            search = preprocessor.process(x_patch)

            if use_cached_fwd:
                out_dict, s_feat, t_feat = forward_mv2_cached_with_features(
                    network, search, softmax=True, run_score_head=True
                )
            else:
                out_dict, s_feat, t_feat = forward_mv2_with_features(
                    network, z0_tensor, online_template, search, softmax=True, run_score_head=True
                )

            pred_boxes = out_dict["pred_boxes"].view(-1, 4)
            score_logit = float(out_dict["pred_scores"].view(-1)[0].item())
            mv2_score = float(torch.sigmoid(out_dict["pred_scores"].view(-1)[0]).item())
            pred_box = (pred_boxes.mean(dim=0) * float(search_size) / float(resize_factor)).tolist()
            local_box = clip_box_margin(
                map_box_back_around(state_box, pred_box, resize_factor, search_size),
                H, W, margin=10,
            )

            peak_mean = 1.0
            psr_mean = 10.0
            p_rel_local = 1.0

            if use_local_stats:
                pl, rl, el = edge_1d_stats_torch(out_dict["prob_l"])
                pr, rr, er = edge_1d_stats_torch(out_dict["prob_r"])
                pt, rt, et = edge_1d_stats_torch(out_dict["prob_t"])
                pb, rb, eb = edge_1d_stats_torch(out_dict["prob_b"])
                pl_f, pr_f = float(pl[0].item()), float(pr[0].item())
                pt_f, pb_f = float(pt[0].item()), float(pb[0].item())
                rl_f, rr_f = float(rl[0].item()), float(rr[0].item())
                rt_f, rb_f = float(rt[0].item()), float(rb[0].item())
                el_f, er_f = float(el[0].item()), float(er[0].item())
                et_f, eb_f = float(et[0].item()), float(eb[0].item())
                peak_mean = 0.25 * (pl_f + pr_f + pt_f + pb_f)
                psr_mean = 0.25 * (rl_f + rr_f + rt_f + rb_f)

                if use_ccv:
                    bbox_xyxy = box_cxcywh_to_xyxy(pred_boxes.mean(dim=0, keepdim=True))
                    roi_feat = roi_sampler(s_feat, bbox_xyxy)
                    tpl_feat = F.adaptive_avg_pool2d(t_feat, (4, 4))
                    sc = build_causal_scalar_features(
                        pl_f, pr_f, pt_f, pb_f,
                        rl_f, rr_f, rt_f, rb_f,
                        el_f, er_f, et_f, eb_f,
                        score_logit,
                        local_box,
                        prev_box,
                    )
                    sc_t = torch.tensor([sc], dtype=torch.float32, device=device)
                    p_rel_local = float(ccv_head(roi_feat, tpl_feat, sc_t)[0].item())

            final_box = local_box
            present = True
            updated = False
            jumped = False
            det_max = None
            max_v_rel = None
            chosen = None
            p_rel_ema = 1.0
            chosen_cand_idx = None
            jump_raw_box = None
            jump_refined_box = None

            if mode == "baseline":
                state_box = local_box
                if mv2_score > 0.5 and mv2_score > max_pred_score:
                    z_p, _, _ = sample_target(image, state_box, template_factor, output_sz=template_size)
                    online_max_template = preprocessor.process(z_p)
                    max_pred_score = mv2_score
                if frame_id % update_interval == 0:
                    online_template = online_max_template
                    if use_cached_fwd:
                        network.set_online(z0_tensor, online_template)
                    max_pred_score = -1.0
                    online_max_template = z0_tensor
                    tpl_updates += 1
                    updated = True
            elif mode == "fixed_z0":
                state_box = local_box
            else:
                # 2. Boundary degradation detection and on-demand global trigger (Section 3.1)
                if trigger_op == "and":
                    is_local_bad = (mv2_score < score_lo) and (peak_mean < peak_lo) and (psr_mean < psr_lo)
                elif trigger_op == "corner_and":
                    is_local_bad = (peak_mean < peak_lo) and (psr_mean < psr_lo)
                elif trigger_op == "score_or_corner_and":
                    is_local_bad = (mv2_score < score_lo) or ((peak_mean < peak_lo) and (psr_mean < psr_lo))
                else:
                    is_local_bad = (mv2_score < score_lo) or (peak_mean < peak_lo) or (psr_mean < psr_lo)

                if cooldown > 0:
                    cooldown -= 1
                if not active_lost:
                    bad_streak = bad_streak + 1 if is_local_bad else 0
                    if cooldown == 0 and bad_streak >= enter_streak:
                        active_lost = True
                        lost_streak = 0

                if mode == "agt_only":
                    state_box = local_box
                    if active_lost:
                        lost_streak += 1
                        if (not is_local_bad) and (p_rel_local >= tau_verify):
                            active_lost = False
                            bad_streak = 0
                            lost_streak = 0
                            in_absent = False
                    else:
                        in_absent = False
                elif active_lost:
                    lost_streak += 1
                    local_recover_ok = (not is_local_bad) and ((not use_ccv) or (p_rel_local >= tau_verify))
                    if local_recover_ok:
                        active_lost = False
                        bad_streak = 0
                        lost_streak = 0
                        in_absent = False
                        state_box = local_box
                    else:
                        # 3. On-demand TC-GRN global retrieval
                        tcgrn_calls += 1
                        full_lb, lb_scale, lb_ox, lb_oy = letterbox_full_frame(image, (512, 640))
                        full_t = normalize_tensor(full_lb).unsqueeze(0).to(device)
                        with torch.cuda.amp.autocast(enabled=use_tcgrn_fp16, dtype=torch.float16):
                            det_out = detector(z0_tensor, full_t, online_template=online_template)
                        dets = decode_topk_detections(
                            det_out["pred_boxes"].float(),
                            det_out["pred_scores"].float(),
                            topk=5,
                            iou_thresh=0.45,
                        )[0].cpu()
                        det_max = float(dets[0, 4].item()) if len(dets) > 0 else 0.0
                        cands_xyxy, cands_scores = select_candidates_from_dets(
                            dets.tolist(), W, H, lb_scale, lb_ox, lb_oy,
                            tau_det=tau_det, adaptive_relax=True, max_topk=5, relax_factor=0.75, relax_cap=3,
                        )
                        cand_counts.append(len(cands_xyxy))

                        if not use_ccv:
                            # Table 4 Setting 3: TC-GRN without CCV
                            if len(dets) > 0 and det_max >= tau_det:
                                rx1, ry1, rx2, ry2 = [float(v) for v in dets[0, :4].tolist()]
                                x1 = (rx1 - lb_ox) / lb_scale
                                y1 = (ry1 - lb_oy) / lb_scale
                                x2 = (rx2 - lb_ox) / lb_scale
                                y2 = (ry2 - lb_oy) / lb_scale
                                final_box = clip_box_margin([x1, y1, x2 - x1, y2 - y1], H, W, margin=10)
                                state_box = final_box
                                chosen_cand_idx = 0
                                jump_raw_box = list(final_box)
                                jump_refined_box = list(final_box)
                                online_template = z0_tensor
                                if use_cached_fwd:
                                    network.set_online(z0_tensor, z0_tensor)
                                active_lost = False
                                bad_streak = 0
                                lost_streak = 0
                                in_absent = False
                                cooldown = cooldown_frames
                                jumped = True
                                jumps += 1
                            else:
                                state_box = local_box
                        else:
                            # 4. CCV verification under clean (z0, z0) reference + resync (Section 3.2)
                            verified = verify_candidates(
                                network, roi_sampler, ccv_head, preprocessor, z0_tensor,
                                image, cands_xyxy, cands_scores, sample_target,
                                search_factor=search_factor, search_size=search_size,
                                min_cand_wh=min_cand_wh, device=device,
                                verify_tpl2=(None if verify_clean_z0 else online_template),
                            )
                            max_v_rel = max([v["p_rel"] for v in verified], default=0.0)
                            chosen = select_verified_candidate(
                                verified=verified,
                                tau_verify=tau_verify,
                                det_score_weight=0.25,
                            )
                            if chosen is not None:
                                chosen_cand_idx = int(chosen["cand_idx"])
                                jump_refined_box = list(chosen["box"])
                                jump_raw_box = list(chosen["raw_box"])
                                final_box = jump_refined_box if verify_refine_box else jump_raw_box
                                state_box = final_box
                                # AGT priority reset to clean initial template z0 (Section 3.3, Eq. 7)
                                online_template = z0_tensor
                                if use_cached_fwd:
                                    network.set_online(z0_tensor, z0_tensor)
                                agt_ctrl.reset_on_jump(frame_id)
                                if is_periodic_200:
                                    online_max_template = z0_tensor
                                    max_pred_score = -1.0
                                active_lost = False
                                bad_streak = 0
                                lost_streak = 0
                                in_absent = False
                                cooldown = cooldown_frames
                                jumped = True
                                jumps += 1
                            else:
                                state_box = local_box
                else:
                    in_absent = False
                    state_box = local_box

                # 5. EMA reliability update & decoupled presence hysteresis (Section 3.2, Eq. 6)
                p_for_traj = chosen["p_rel"] if (jumped and chosen is not None) else p_rel_local
                traj_stats = traj_tracker.update(p_for_traj, final_box, jumped=jumped)
                p_rel_ema = float(traj_stats["p_rel_ema"])

                if active_lost and (not jumped) and use_presence:
                    present, in_absent = update_presence_hysteresis(
                        active_lost=True,
                        jumped=False,
                        lost_streak=lost_streak,
                        det_max=det_max,
                        max_v_rel=max_v_rel,
                        p_rel_local=p_rel_local,
                        p_rel_ema=p_rel_ema,
                        in_absent=in_absent,
                        params=params,
                    )
                    if not present:
                        absent_preds += 1

                # 6. Online template maintenance (AGT or Table 5 periodic baseline)
                if is_periodic_200:
                    if jumped:
                        pass
                    elif active_lost or cooldown > 0:
                        if frame_id % update_interval == 0:
                            max_pred_score = -1.0
                            online_max_template = z0_tensor
                    else:
                        if mv2_score > 0.5 and mv2_score > max_pred_score:
                            z_p, _, _ = sample_target(image, state_box, template_factor, output_sz=template_size)
                            online_max_template = preprocessor.process(z_p)
                            max_pred_score = mv2_score
                        if frame_id % update_interval == 0:
                            online_template = online_max_template
                            if use_cached_fwd:
                                network.set_online(z0_tensor, online_template)
                            max_pred_score = -1.0
                            online_max_template = z0_tensor
                            tpl_updates += 1
                            updated = True
                elif (not active_lost) and (not jumped) and (cooldown == 0) and (agt_ctrl.policy != "fixed_z0"):
                    if agt_ctrl.should_update(
                        frame_id=frame_id,
                        active_lost=False,
                        cooldown=0,
                        p_rel_local=p_rel_local,
                        stable_streak=int(traj_stats["stable_streak"]),
                        cos_cur_z0=None,
                    ):
                        tpl_check_calls += 1
                        z_l, _, unit_l = extract_candidate_descriptors_batch(
                            network.backbone, preprocessor, image, [state_box], z0_tensor,
                            sample_target, template_factor=template_factor, template_size=template_size,
                        )
                        cos_cur_z0 = float(np.dot(unit_l[0], z0_unit_anchor))
                        if cos_cur_z0 >= agt_ctrl.tau_anchor:
                            online_template = z_l[0]
                            if use_cached_fwd:
                                network.set_online(z0_tensor, online_template)
                            agt_ctrl.mark_updated(frame_id)
                            tpl_updates += 1
                            updated = True

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            seconds = time.perf_counter() - tick

            row_entry = {
                "frame": frame_id,
                "box": [float(v) for v in final_box],
                "present": bool(present),
                "template_updated": bool(updated),
                "reloc_active": bool(active_lost),
                "jumped": bool(jumped),
                "lost_streak": int(lost_streak),
                "p_rel": float(p_rel_local),
                "p_rel_ema": float(p_rel_ema),
                "det_max": det_max,
                "max_v_rel": max_v_rel,
                "mv2_score": float(mv2_score),
                "track_seconds": float(seconds),
            }
            if jumped:
                row_entry["cand_idx"] = chosen_cand_idx
                row_entry["jump_det_score"] = (
                    float(chosen["det_score"])
                    if chosen is not None
                    else (float(det_max) if det_max is not None else None)
                )
                row_entry["jump_p_rel"] = float(chosen["p_rel"]) if chosen is not None else None
                row_entry["jump_raw_box"] = jump_raw_box
                row_entry["jump_refined_box"] = jump_refined_box
            rows.append(row_entry)
    finally:
        if orig_cal is not None and ccv_head is not None:
            ccv_head.set_calibration(orig_cal[0], orig_cal[1])

    tracked = max(len(rows) - 1, 1)
    tot_time = float(sum(r["track_seconds"] for r in rows[1:]))
    return rows, {
        "mode": mode,
        "tracked_frames": tracked,
        "total_track_seconds": tot_time,
        "fps": float(tracked / max(tot_time, 1e-6)),
        "tcgrn_calls": int(tcgrn_calls),
        "tcgrn_call_rate_pct": 100.0 * tcgrn_calls / tracked,
        "jumps": int(jumps),
        "absent_preds": int(absent_preds),
        "tpl_updates": int(tpl_updates),
        "tpl_check_calls": int(tpl_check_calls),
        "cand_counts": [int(c) for c in cand_counts],
    }
