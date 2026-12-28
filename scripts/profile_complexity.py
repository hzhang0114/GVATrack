#!/usr/bin/env python3
"""Profile parameter counts, thop GMACs, and single-GPU FP32 latencies for GVATrack (Table 2)."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gvatrack.backbone.mv2_adapter import (
    RoiGridSampler,
    build_and_load_mv2_network,
    count_backbone_params,
    ensure_mixformerv2_path,
    extract_template_only_features,
    forward_mv2_cached_with_features,
)
from gvatrack.models.ccv import CCVHead
from gvatrack.models.tc_grn import TCGRNDetector


class _LocalWrapper(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, search):
        return forward_mv2_cached_with_features(self.network, search, softmax=True, run_score_head=True)[0]["pred_boxes"]


class _TCGRNWrapper(nn.Module):
    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def forward(self, z0, full, zu):
        return self.detector(z0, full, online_template=zu)["pred_scores"]


class _AGTWrapper(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, z0, zk):
        return extract_template_only_features(self.backbone, z0, zk)["unit_ot"]


class _CCVWrapper(nn.Module):
    def __init__(self, ccv_head):
        super().__init__()
        self.ccv_head = ccv_head

    def forward(self, roi, tpl, sc):
        return self.ccv_head(roi, tpl, sc)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone-ckpt", type=Path, required=True, help="MixFormerV2-B checkpoint")
    p.add_argument("--mv2-root", type=Path, default=None)
    p.add_argument("--trigger-rate", type=float, default=0.1831, help="Empirical global trigger rate (18.31% on Anti-UAV410)")
    p.add_argument("--mean-cands", type=float, default=2.24, help="Mean verified candidates per TC-GRN call")
    p.add_argument("--tpl-check-rate", type=float, default=0.0033, help="Empirical AGT anchor check rate per frame")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=100)
    return p.parse_args()


def main():
    args = parse_args()
    torch.set_num_threads(1)
    ensure_mixformerv2_path(args.mv2_root)
    from thop import profile
    from lib.utils.box_ops import box_cxcywh_to_xyxy

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net, _ = build_and_load_mv2_network(
        ckpt_path=args.backbone_ckpt,
        device=device,
        mv2_root=args.mv2_root,
        yaml_name="288_depth8_score",
        search_factor=4.5,
        template_factor=2.0,
        freeze=True,
    )
    roi_sampler = RoiGridSampler(pool_size=4).to(device).eval()
    detector = TCGRNDetector(net.backbone, ch=(128, 192, 256), reg_max=16, enable_p2=True, tap_blocks=(2, 5, 7)).to(device).eval()
    ccv_head = CCVHead(in_dim=768, proj_dim=192, num_heads=4, scalar_dim=13).to(device).eval()

    p_base = count_backbone_params(net)["total"]
    p_tcgrn = detector.trainable_parameter_count()
    p_ccv = sum(p.numel() for p in ccv_head.parameters())

    z0 = torch.randn(1, 3, 128, 128, device=device)
    sr = torch.randn(1, 3, 288, 288, device=device)
    full = torch.randn(1, 3, 512, 640, device=device)
    sc13 = torch.zeros(1, 13, device=device)
    net.set_online(z0, z0)

    def bench(fn):
        for _ in range(args.warmup):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ts = []
        for _ in range(args.iters):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            fn()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ts.append((time.perf_counter() - t0) * 1000.0)
        return {"mean_ms": round(float(np.mean(ts)), 3), "p50_ms": round(float(np.median(ts)), 3)}

    with torch.inference_mode():
        _, s_f, t_f = forward_mv2_cached_with_features(net, sr, softmax=True, run_score_head=True)
        roi_ex = roi_sampler(s_f, torch.tensor([[0.25, 0.25, 0.75, 0.75]], device=device))
        tpl_ex = F.adaptive_avg_pool2d(t_f, (4, 4))

        def run_local_plus_ccv():
            oo, sff, tff = forward_mv2_cached_with_features(net, sr, softmax=True, run_score_head=True)
            bb = box_cxcywh_to_xyxy(oo["pred_boxes"].view(-1, 4).mean(dim=0, keepdim=True))
            return ccv_head(roi_sampler(sff, bb), F.adaptive_avg_pool2d(tff, (4, 4)), sc13)

        t_local = bench(lambda: forward_mv2_cached_with_features(net, sr, softmax=True, run_score_head=True))
        t_local_ccv = bench(run_local_plus_ccv)
        t_tcgrn = bench(lambda: detector(z0, full, online_template=z0))
        t_agt = bench(lambda: extract_template_only_features(net.backbone, z0, z0))

        mac_local, _ = profile(_LocalWrapper(net).eval(), inputs=(sr,), verbose=False)
        mac_ccv, _ = profile(_CCVWrapper(ccv_head).eval(), inputs=(roi_ex, tpl_ex, sc13), verbose=False)
        mac_tcgrn, _ = profile(_TCGRNWrapper(detector).eval(), inputs=(z0, full, z0), verbose=False)
        mac_agt, _ = profile(_AGTWrapper(net.backbone).eval(), inputs=(z0, z0), verbose=False)

    gmac_local = float(mac_local) / 1e9
    gmac_ccv = float(mac_ccv) / 1e9
    gmac_tcgrn = float(mac_tcgrn) / 1e9
    gmac_agt = float(mac_agt) / 1e9
    gmac_local_ccv = gmac_local + gmac_ccv
    weighted_gmacs = (
        gmac_local_ccv
        + args.trigger_rate * gmac_tcgrn
        + args.trigger_rate * args.mean_cands * gmac_local_ccv
        + args.tpl_check_rate * gmac_agt
    )

    report = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "params": {
            "backbone_M": round(p_base / 1e6, 2),
            "tc_grn_M": round(p_tcgrn / 1e6, 2),
            "ccv_M": round(p_ccv / 1e6, 2),
            "agt_M": 0.0,
            "total_M": round((p_base + p_tcgrn + p_ccv) / 1e6, 2),
        },
        "gmacs": {
            "local_branch": round(gmac_local, 4),
            "ccv_head": round(gmac_ccv, 6),
            "tc_grn_global": round(gmac_tcgrn, 4),
            "agt_anchor_check": round(gmac_agt, 4),
            "empirical_frame_averaged": round(weighted_gmacs, 2),
        },
        "latency_ms": {
            "local_branch": t_local,
            "local_plus_ccv": t_local_ccv,
            "tc_grn_global": t_tcgrn,
            "agt_anchor_check": t_agt,
        },
    }
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
