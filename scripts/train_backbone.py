#!/usr/bin/env python3
"""Stage 1: Domain adaptation of the shared MixFormerV2-B backbone on Anti-UAV410 (Section 4.1).

Two-phase training on Anti-UAV410 train (200 sequences):
  - Phase 1 (20 epochs): fine-tunes backbone (0.1x lr) and localization head (1.0x lr)
    with 2.0 * CIoU + 5.0 * L1 loss.
  - Phase 2 (10 epochs): freezes backbone and localization head (verified by SHA-256),
    and trains the local score head (MlpScoreDecoder) with BCEWithLogitsLoss.

After Stage 1 finishes, all backbone and local head parameters are frozen for Stage 2
(TC-GRN and CCV training in `scripts/train_gvatrack.py`).
"""

import argparse
from collections import OrderedDict
import json
import os
from pathlib import Path
import random
import sys
import time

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
from torch.nn.utils import clip_grad_norm_

from gvatrack.backbone.mv2_adapter import (
    build_and_load_mv2_network,
    ensure_mixformerv2_path,
    load_mv2_config,
    module_state_sha256,
    sha256_file,
)


def set_seed(seed: int = 3407):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_antiuav410_train_dataset(train_root: Path):
    from lib.train.dataset.base_video_dataset import BaseVideoDataset

    class AntiUAV410TrainDataset(BaseVideoDataset):
        """Read-only Anti-UAV410/train (200 seqs) dataset compatible with MixFormerV2 TrackingSampler."""

        def __init__(self, root: Path):
            super().__init__("AntiUAV410_train", str(root), image_loader=None)
            self.labels = sorted(root.glob("*/IR_label.json"))
            if len(self.labels) != 200:
                raise RuntimeError(f"Expected 200 training sequences under {root}, found {len(self.labels)}")
            self.sequence_list = [p.parent.name for p in self.labels]
            self.seq_meta = []
            for lp in self.labels:
                obj = json.loads(lp.read_text(encoding="utf-8"))
                boxes = torch.tensor(obj["gt_rect"], dtype=torch.float32)
                present = torch.tensor(obj["exist"], dtype=torch.bool)
                valid = (boxes[:, 2] >= 1.0) & (boxes[:, 3] >= 1.0)
                self.seq_meta.append({"bbox": boxes, "valid": valid, "visible": present & valid})

        def is_video_sequence(self):
            return True

        def get_name(self):
            return "AntiUAV410_train"

        def has_occlusion_info(self):
            return True

        def get_num_sequences(self):
            return len(self.labels)

        def get_sequence_info(self, seq_id):
            return self.seq_meta[seq_id]

        def get_frames(self, seq_id, frame_ids, anno=None):
            folder = self.labels[seq_id].parent
            frames = []
            for idx in frame_ids:
                p = folder / f"{int(idx) + 1:06d}.jpg"
                img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if img is None:
                    raise OSError(f"Cannot read {p}")
                frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            src = self.seq_meta[seq_id] if anno is None else anno
            ann_out = {k: [v[int(i)].clone() for i in frame_ids] for k, v in src.items()}
            meta = OrderedDict(
                (k, None) for k in ("object_class_name", "motion_class", "major_class", "root_class", "motion_adverb")
            )
            return frames, ann_out, meta

    return AntiUAV410TrainDataset(train_root)


def make_train_loader(train_ds, cfg, train_score: bool, samples_per_epoch: int, batch_size: int, num_workers: int):
    from lib.train.data import LTRLoader, processing, sampler
    import lib.train.data.transforms as tfm

    transform_joint = tfm.Transform(
        tfm.ToGrayscale(probability=0.05),
        tfm.RandomHorizontalFlip(probability=0.5),
    )
    transform_train = tfm.Transform(
        tfm.ToTensorAndJitter(0.2),
        tfm.RandomHorizontalFlip_Norm(probability=0.5),
        tfm.Normalize(mean=cfg.DATA.MEAN, std=cfg.DATA.STD),
    )
    output_sz = {"template": int(cfg.DATA.TEMPLATE.SIZE), "search": int(cfg.DATA.SEARCH.SIZE)}
    search_factor = {"template": float(cfg.DATA.TEMPLATE.FACTOR), "search": float(cfg.DATA.SEARCH.FACTOR)}
    center_jit = {"template": float(cfg.DATA.TEMPLATE.CENTER_JITTER), "search": float(cfg.DATA.SEARCH.CENTER_JITTER)}
    scale_jit = {"template": float(cfg.DATA.TEMPLATE.SCALE_JITTER), "search": float(cfg.DATA.SEARCH.SCALE_JITTER)}

    proc = processing.MixformerProcessing(
        search_area_factor=search_factor,
        output_sz=output_sz,
        center_jitter_factor=center_jit,
        scale_jitter_factor=scale_jit,
        mode="sequence",
        transform=transform_train,
        joint_transform=transform_joint,
        settings=None,
        train_score=train_score,
    )
    ds = sampler.TrackingSampler(
        datasets=[train_ds],
        p_datasets=[1],
        samples_per_epoch=samples_per_epoch,
        max_gap=list(cfg.DATA.MAX_SAMPLE_INTERVAL),
        num_search_frames=1,
        num_template_frames=2,
        processing=proc,
        frame_sample_mode="trident_pro",
        train_cls=train_score,
        pos_prob=0.5,
    )
    return LTRLoader(
        "train",
        ds,
        training=True,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        stack_dim=1,
        pin_memory=True,
    )


def save_ckpt(path: Path, net: nn.Module, epoch: int, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "epoch": epoch,
            "net": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "meta": meta,
        },
        tmp,
    )
    os.replace(tmp, path)


def run_phase1(args, cfg, train_ds, out_dir: Path, device: torch.device) -> Path:
    from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy, ciou_loss

    print("=== Stage 1 Phase 1: MixFormerV2-B Localization Fine-Tuning (20 epochs) ===", flush=True)
    net, _ = build_and_load_mv2_network(
        ckpt_path=args.pretrained_ckpt,
        device=device,
        mv2_root=args.mv2_root,
        yaml_name="288_depth8_score",
        search_factor=float(cfg.DATA.SEARCH.FACTOR),
        template_factor=float(cfg.DATA.TEMPLATE.FACTOR),
        freeze=False,
    )
    for n, p in net.named_parameters():
        if n.startswith("score_head.") or "pos_embed_s" in n or "pos_embed_t" in n:
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)

    param_dicts = [
        {"params": [p for n, p in net.named_parameters() if "backbone" not in n and p.requires_grad], "lr": args.lr},
        {"params": [p for n, p in net.named_parameters() if "backbone" in n and p.requires_grad], "lr": args.lr * 0.1},
    ]
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_drop_ep, gamma=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16)

    loader = make_train_loader(
        train_ds, cfg, train_score=False, samples_per_epoch=args.p1_samples,
        batch_size=args.bs, num_workers=args.workers,
    )
    ckpt_dir = out_dir / "phase1_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = ckpt_dir / "phase1_last.pth.tar"

    for ep in range(1, args.p1_epochs + 1):
        net.train()
        t_ep = time.perf_counter()
        loss_sum = ciou_sum = l1_sum = iou_sum = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, data in enumerate(loader, 1):
            t0_img = data["template_images"][0].to(device, non_blocking=True)
            t1_img = data["template_images"][1].to(device, non_blocking=True)
            s_img = data["search_images"][0].to(device, non_blocking=True)
            gt_xywh = data["search_anno"][0].to(device, non_blocking=True)
            gt_xyxy = box_xywh_to_xyxy(gt_xywh).clamp(0.0, 1.0)

            with torch.cuda.amp.autocast(enabled=args.fp16, dtype=torch.float16):
                out = net(t0_img, t1_img, s_img, softmax=True, run_score_head=False)
                pred_vec = box_cxcywh_to_xyxy(out["pred_boxes"]).view(-1, 4)
                c_loss, iou = ciou_loss(pred_vec.float(), gt_xyxy.float())
                if not torch.isfinite(c_loss):
                    c_loss = pred_vec.sum() * 0.0
                l1 = torch.nn.functional.l1_loss(pred_vec.float(), gt_xyxy.float())
                loss = (2.0 * c_loss + 5.0 * l1) / float(args.accum)

            scaler.scale(loss).backward()
            loss_sum += float(loss.item()) * float(args.accum)
            ciou_sum += float(c_loss.item())
            l1_sum += float(l1.item())
            iou_sum += float(iou.detach().mean().item())
            n_batches += 1

            if step_idx % args.accum == 0 or step_idx == len(loader):
                scaler.unscale_(optimizer)
                clip_grad_norm_(net.parameters(), 0.1)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        rec = {
            "epoch": ep,
            "lr_head": optimizer.param_groups[0]["lr"],
            "loss": loss_sum / max(n_batches, 1),
            "ciou": ciou_sum / max(n_batches, 1),
            "l1": l1_sum / max(n_batches, 1),
            "train_iou": iou_sum / max(n_batches, 1),
            "seconds": round(time.perf_counter() - t_ep, 1),
        }
        print(
            f"[Phase 1 Ep {ep:02d}/{args.p1_epochs}] loss={rec['loss']:.4f} "
            f"ciou={rec['ciou']:.4f} l1={rec['l1']:.4f} iou={rec['train_iou']:.4f} ({rec['seconds']}s)",
            flush=True,
        )
        save_ckpt(last_ckpt, net, ep, rec)
        if ep % 5 == 0 or ep == args.p1_epochs:
            save_ckpt(ckpt_dir / f"phase1_ep{ep:02d}.pth.tar", net, ep, rec)

    return last_ckpt


def run_phase2(args, cfg, train_ds, p1_ckpt: Path, out_dir: Path, device: torch.device) -> Path:
    print(f"=== Stage 1 Phase 2: Local Score Head Fine-Tuning (10 epochs) from {p1_ckpt} ===", flush=True)
    net, _ = build_and_load_mv2_network(
        ckpt_path=p1_ckpt,
        device=device,
        mv2_root=args.mv2_root,
        yaml_name="288_depth8_score",
        search_factor=float(cfg.DATA.SEARCH.FACTOR),
        template_factor=float(cfg.DATA.TEMPLATE.FACTOR),
        freeze=False,
    )
    sha_bb_before = module_state_sha256(net.backbone)
    sha_bh_before = module_state_sha256(net.box_head)

    for n, p in net.named_parameters():
        p.requires_grad_(n.startswith("score_head."))

    optimizer = torch.optim.AdamW([p for p in net.score_head.parameters()], lr=args.p2_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(args.p2_epochs - 2, 1), gamma=0.1)
    bce = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16)

    loader = make_train_loader(
        train_ds, cfg, train_score=True, samples_per_epoch=args.p2_samples,
        batch_size=args.bs, num_workers=args.workers,
    )
    ckpt_dir = out_dir / "phase2_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = out_dir / "mv2_base_locked.pth.tar"

    for ep in range(1, args.p2_epochs + 1):
        net.eval()
        net.score_head.train()
        t_ep = time.perf_counter()
        loss_sum = acc_sum = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, data in enumerate(loader, 1):
            t0_img = data["template_images"][0].to(device, non_blocking=True)
            t1_img = data["template_images"][1].to(device, non_blocking=True)
            s_img = data["search_images"][0].to(device, non_blocking=True)
            labels = data["label"].view(-1).to(device, non_blocking=True).float()

            with torch.cuda.amp.autocast(enabled=args.fp16, dtype=torch.float16):
                with torch.no_grad():
                    _, _, _, reg_tokens, _ = net.backbone(t0_img, t1_img, s_img)
                logits = net.score_head(reg_tokens.detach()).view(-1)
                loss = bce(logits.float(), labels) / float(args.accum)

            scaler.scale(loss).backward()
            loss_sum += float(loss.item()) * float(args.accum)
            preds = (logits.detach().sigmoid() >= 0.5).float()
            acc_sum += float((preds == labels).float().mean().item())
            n_batches += 1

            if step_idx % args.accum == 0 or step_idx == len(loader):
                scaler.unscale_(optimizer)
                clip_grad_norm_(net.score_head.parameters(), 0.1)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        assert module_state_sha256(net.backbone) == sha_bb_before, "Frozen backbone mutated in Phase 2!"
        assert module_state_sha256(net.box_head) == sha_bh_before, "Frozen box_head mutated in Phase 2!"
        rec = {
            "epoch": ep,
            "bce_loss": loss_sum / max(n_batches, 1),
            "acc": acc_sum / max(n_batches, 1),
            "seconds": round(time.perf_counter() - t_ep, 1),
        }
        print(
            f"[Phase 2 Ep {ep:02d}/{args.p2_epochs}] bce={rec['bce_loss']:.4f} "
            f"acc={rec['acc']:.4f} ({rec['seconds']}s)",
            flush=True,
        )
        if ep % 5 == 0 or ep == args.p2_epochs:
            save_ckpt(ckpt_dir / f"phase2_ep{ep:02d}.pth.tar", net, ep, rec)
        save_ckpt(final_ckpt, net, ep, rec)

    print(f"Saved adapted MixFormerV2-B checkpoint -> {final_ckpt} (SHA-256={sha256_file(final_ckpt)})", flush=True)
    return final_ckpt


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-dir", type=Path, required=True, help="Path to Anti-UAV410/train (200 sequences)")
    p.add_argument("--pretrained-ckpt", type=Path, required=True, help="Official MixFormerV2-B pretrained checkpoint")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints")
    p.add_argument("--mv2-root", type=Path, default=None, help="Path to cloned MixFormerV2 repo")
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--p2-lr", type=float, default=1e-4)
    p.add_argument("--p1-epochs", type=int, default=20)
    p.add_argument("--lr-drop-ep", type=int, default=15)
    p.add_argument("--p1-samples", type=int, default=6400)
    p.add_argument("--p2-epochs", type=int, default=10)
    p.add_argument("--p2-samples", type=int, default=4096)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--seed", type=int, default=3407)
    return p.parse_args()


def main():
    args = parse_args()
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    set_seed(args.seed)
    ensure_mixformerv2_path(args.mv2_root)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = load_mv2_config(
        mv2_root=args.mv2_root,
        yaml_name="288_depth8_score",
        search_factor=4.5,
        template_factor=2.0,
    )
    train_ds = build_antiuav410_train_dataset(args.train_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    p1_ckpt = run_phase1(args, cfg, train_ds, args.out_dir, device)
    run_phase2(args, cfg, train_ds, p1_ckpt, args.out_dir, device)


if __name__ == "__main__":
    main()
