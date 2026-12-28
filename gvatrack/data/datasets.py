"""Sequence loaders and TC-GRN training / calibration datasets (Section 3.1 & 4.1)."""

import gzip
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .splits import group_partition


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def frame_path(split_dir: Path, seq: str, frame_idx: int) -> Path:
    return split_dir / seq / f"{frame_idx + 1:06d}.jpg"


def load_image_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"Failed to read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def normalize_tensor(img_rgb: np.ndarray) -> torch.Tensor:
    t = img_rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
    t = (t - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(t)


def load_sequences(
    split_dir: Path,
    seq_filter: Optional[Sequence[str]] = None,
    source_group_map: Optional[Dict[str, str]] = None,
    split_name: Optional[str] = None,
) -> List[dict]:
    """Load Anti-UAV410, DUT Anti-UAV, or CST-AntiUAV sequences from `<split_dir>/<seq>/IR_label.json`.

    Supports both `gt_rect` (Anti-UAV410, DUT Anti-UAV) and `gt` (CST-AntiUAV) annotation keys.
    """
    split_dir = Path(split_dir)
    anno_files = sorted(split_dir.glob("*/IR_label.json"))
    filter_set = set(seq_filter) if seq_filter is not None else None
    seqs: List[dict] = []

    for ap in anno_files:
        sid = ap.parent.name
        if filter_set is not None and sid not in filter_set:
            continue
        anno = json.loads(ap.read_text(encoding="utf-8"))
        raw_gt = anno["gt_rect"] if "gt_rect" in anno else anno["gt"]
        exist = [int(v) for v in anno["exist"]]

        img_files = sorted(
            [
                p
                for p in ap.parent.iterdir()
                if not p.name.startswith(".") and p.suffix.lower() in (".jpg", ".jpeg", ".png")
            ],
            key=lambda p: int(p.stem),
        )
        if not img_files:
            for sub in ("img", "imgs", "IR", "frames"):
                sub_dir = ap.parent / sub
                if sub_dir.is_dir():
                    img_files = sorted(
                        [
                            p
                            for p in sub_dir.iterdir()
                            if not p.name.startswith(".") and p.suffix.lower() in (".jpg", ".jpeg", ".png")
                        ],
                        key=lambda p: int(p.stem),
                    )
                    if img_files:
                        break

        if not (len(img_files) == len(raw_gt) == len(exist)):
            raise ValueError(
                f"Length mismatch in {ap.parent}: frames={len(img_files)}, gt={len(raw_gt)}, exist={len(exist)}"
            )

        gt_rect = [
            [float(v) for v in r] if (isinstance(r, list) and len(r) == 4) else [0.0, 0.0, 0.0, 0.0]
            for r in raw_gt
        ]
        seqs.append(
            {
                "id": sid,
                "split": split_name or split_dir.name,
                "source_group": source_group_map.get(sid, sid) if source_group_map else sid,
                "init_bbox": list(gt_rect[0]),
                "frames": [str(p) for p in img_files],
                "gt_rect": gt_rect,
                "exist": exist,
            }
        )
    return seqs


def crop_template_patch(
    img_rgb: np.ndarray,
    init_box,
    template_factor: float = 2.0,
    output_sz: int = 128,
) -> np.ndarray:
    x, y, w, h = [float(v) for v in init_box]
    crop_sz = max(1, math.ceil(math.sqrt(max(w * h, 1e-6)) * template_factor))
    cx, cy = x + 0.5 * w, y + 0.5 * h
    x1 = int(round(cx - 0.5 * crop_sz))
    y1 = int(round(cy - 0.5 * crop_sz))
    x2, y2 = x1 + crop_sz, y1 + crop_sz

    H, W = img_rgb.shape[:2]
    pad_l, pad_t = max(0, -x1), max(0, -y1)
    pad_r, pad_b = max(0, x2 - W), max(0, y2 - H)
    crop = img_rgb[max(0, y1) : min(H, y2), max(0, x1) : min(W, x2)]
    if pad_l or pad_t or pad_r or pad_b:
        mean_val = tuple(int(round(v)) for v in img_rgb.mean(axis=(0, 1)))
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=mean_val)
    return cv2.resize(crop, (output_sz, output_sz), interpolation=cv2.INTER_LINEAR)


def letterbox_full_frame(img_rgb: np.ndarray, target_hw: Tuple[int, int] = (512, 640)):
    H, W = img_rgb.shape[:2]
    Ht, Wt = target_hw
    if (H, W) == (Ht, Wt):
        return img_rgb, 1.0, 0.0, 0.0
    scale = min(Ht / float(H), Wt / float(W))
    nh, nw = int(round(H * scale)), int(round(W * scale))
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((Ht, Wt, 3), int(round(img_rgb.mean())), dtype=np.uint8)
    oy, ox = (Ht - nh) // 2, (Wt - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas, scale, float(ox), float(oy)


def build_train_rollout_index(rollout_dir: Path, train_images: Path) -> Dict[str, dict]:
    """Build source-group-disjoint training (154 seqs) and calibration (46 seqs) indices."""
    labels_dir = rollout_dir / "train_rollouts" / "labels"
    label_files = sorted(labels_dir.glob("*.json.gz"))
    if len(label_files) != 200:
        raise RuntimeError(f"Expected 200 rollout label files under {labels_dir}, found {len(label_files)}")

    def empty_bucket():
        return {
            "seqs": {},
            "pos_by_seq": {},
            "good_tpl_by_seq": {},
            "small_records": [],
            "cat2_records": [],
            "abs_records": [],
            "groups": set(),
        }

    index = {"fit": empty_bucket(), "calibration": empty_bucket(), "all": empty_bucket()}

    for lf in label_files:
        with gzip.open(lf, "rt", encoding="utf-8") as f:
            ro = json.load(f)
        seq = ro["id"]
        group = ro["source_video_group"]
        part = group_partition(group)
        ir = json.loads((train_images / seq / "IR_label.json").read_text(encoding="utf-8"))
        exist, rects = ir["exist"], ir["gt_rect"]
        rows = ro["rows"]
        init_box = [float(v) for v in rows[0]["box"]]

        for target_key in (part, "all"):
            bk = index[target_key]
            bk["groups"].add(group)
            bk["seqs"][seq] = {"seq": seq, "group": group, "init_box": init_box, "num_frames": len(rows)}

        seq_pos = []
        seq_good_tpl = []
        for i in range(len(rows)):
            ex = bool(exist[i])
            if not ex:
                rec_abs = {"seq": seq, "group": group, "frame": i}
                index[part]["abs_records"].append(rec_abs)
                index["all"]["abs_records"].append(rec_abs)
                continue
            box = rects[i]
            if len(box) != 4 or box[2] <= 0 or box[3] <= 0:
                continue
            bx = [float(v) for v in box]
            area = bx[2] * bx[3]
            is_small = min(bx[2], bx[3]) < 10.0 or math.sqrt(area) < 10.0
            is_cat2 = False
            if i > 0 and rows[i].get("iou") is not None and float(rows[i]["iou"]) < 0.2:
                px, py, pw, ph = [float(v) for v in rows[i - 1]["box"]]
                crop_sz = math.ceil(math.sqrt(max(pw * ph, 1e-6)) * 4.5)
                cx, cy = px + 0.5 * pw, py + 0.5 * ph
                gx, gy = bx[0] + 0.5 * bx[2], bx[1] + 0.5 * bx[3]
                if abs(gx - cx) > 0.5 * crop_sz or abs(gy - cy) > 0.5 * crop_sz:
                    is_cat2 = True
            rec = {"seq": seq, "group": group, "frame": i, "gt_box": bx, "is_small": is_small, "is_cat2": is_cat2}
            seq_pos.append(rec)
            if area >= 16.0:
                seq_good_tpl.append((i, bx))
            for target_key in (part, "all"):
                if is_small:
                    index[target_key]["small_records"].append(rec)
                if is_cat2:
                    index[target_key]["cat2_records"].append(rec)

        if seq_pos:
            for target_key in (part, "all"):
                index[target_key]["pos_by_seq"][seq] = seq_pos
                index[target_key]["good_tpl_by_seq"][seq] = seq_good_tpl

    if index["fit"]["groups"] & index["calibration"]["groups"]:
        raise RuntimeError("Source-video group leakage between fit and calibration partitions")
    return index


def _jitter_brightness_contrast(img: np.ndarray, rng: random.Random, alpha_range, beta_range) -> np.ndarray:
    alpha = rng.uniform(*alpha_range)
    beta = rng.uniform(*beta_range)
    return np.clip(img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)


def _random_scale_aug(img: np.ndarray, gt_xyxy, gt_valid: bool, rng: random.Random, scale_range=(0.40, 1.35)):
    H, W = img.shape[:2]
    min_scale = scale_range[0]
    if gt_valid:
        gw = max(gt_xyxy[2] - gt_xyxy[0], 1.0)
        gh = max(gt_xyxy[3] - gt_xyxy[1], 1.0)
        min_scale = max(min_scale, 3.5 / min(gw, gh))
    s = rng.uniform(min(min_scale, scale_range[1]), scale_range[1])
    nh, nw = max(32, int(round(H * s))), max(32, int(round(W * s)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    if s >= 1.0:
        if gt_valid:
            gx1, gy1, gx2, gy2 = [v * s for v in gt_xyxy]
            max_ox = max(0, min(nw - W, int(math.floor(gx1 - 2))))
            min_ox = max(0, min(nw - W, int(math.ceil(gx2 + 2)) - W))
            max_oy = max(0, min(nh - H, int(math.floor(gy1 - 2))))
            min_oy = max(0, min(nh - H, int(math.ceil(gy2 + 2)) - H))
            ox = rng.randint(min(min_ox, max_ox), max(min_ox, max_ox)) if nw > W else 0
            oy = rng.randint(min(min_oy, max_oy), max(min_oy, max_oy)) if nh > H else 0
            new_box = [
                max(0.0, min(float(W), gx1 - ox)),
                max(0.0, min(float(H), gy1 - oy)),
                max(0.0, min(float(W), gx2 - ox)),
                max(0.0, min(float(H), gy2 - oy)),
            ]
        else:
            ox = rng.randint(0, max(0, nw - W))
            oy = rng.randint(0, max(0, nh - H))
            new_box = [0.0, 0.0, 0.0, 0.0]
        canvas = resized[oy : oy + H, ox : ox + W]
    else:
        bg_val = int(round(img.mean()))
        canvas = np.full((H, W, 3), bg_val, dtype=np.uint8)
        ox = rng.randint(0, max(0, W - nw))
        oy = rng.randint(0, max(0, H - nh))
        canvas[oy : oy + nh, ox : ox + nw] = resized
        if gt_valid:
            gx1, gy1, gx2, gy2 = [v * s for v in gt_xyxy]
            new_box = [gx1 + ox, gy1 + oy, gx2 + ox, gy2 + oy]
        else:
            new_box = [0.0, 0.0, 0.0, 0.0]
    return canvas, new_box


class TCGRNTrainDataset(Dataset):
    """Balanced dual-template TC-GRN training sampler (positives, out-of-window, tiny, absent, mismatch)."""

    def __init__(
        self,
        bucket_index: dict,
        train_images: Path,
        epoch_size: int = 14000,
        pos_frac: float = 0.70,
        abs_frac: float = 0.18,
        mismatch_frac: float = 0.12,
        seed: int = 3407,
    ):
        self.bk = bucket_index
        self.train_images = Path(train_images)
        self.epoch_size = int(epoch_size)
        self.pos_frac = pos_frac
        self.abs_frac = abs_frac
        self.mismatch_frac = mismatch_frac
        self.base_seed = seed
        self.seq_names = sorted(bucket_index["pos_by_seq"].keys())
        self.all_seq_names = sorted(bucket_index["seqs"].keys())
        self.samples: List[dict] = []
        self.epoch = 0
        self.set_epoch(0)

    def set_epoch(self, epoch: int):
        rng = random.Random(self.base_seed + epoch * 1009)
        n_pos = int(round(self.epoch_size * self.pos_frac))
        n_abs = int(round(self.epoch_size * self.abs_frac))
        n_mis = self.epoch_size - n_pos - n_abs

        samples = []
        n_unif = int(round(n_pos * 0.30))
        n_small = int(round(n_pos * 0.30))
        n_cat2 = n_pos - n_unif - n_small
        pos_by_seq = self.bk["pos_by_seq"]
        small_recs = self.bk["small_records"]
        cat2_recs = self.bk["cat2_records"]

        for _ in range(n_unif):
            seq = rng.choice(self.seq_names)
            seq_recs = pos_by_seq[seq]
            distant = [r for r in seq_recs if r["frame"] > 50]
            rec = rng.choice(distant if (distant and rng.random() < 0.75) else seq_recs)
            samples.append({"kind": "pos", "kind_id": 0, "tpl_seq": seq, **rec})
        for _ in range(n_small):
            rec = rng.choice(small_recs)
            samples.append({"kind": "pos", "kind_id": 0, "tpl_seq": rec["seq"], **rec})
        for _ in range(n_cat2):
            rec = rng.choice(cat2_recs)
            samples.append({"kind": "pos", "kind_id": 0, "tpl_seq": rec["seq"], **rec})

        abs_recs = self.bk["abs_records"]
        for _ in range(n_abs):
            rec = rng.choice(abs_recs)
            samples.append({"kind": "absent", "kind_id": 1, "tpl_seq": rec["seq"], **rec})

        for _ in range(n_mis):
            seq = rng.choice(self.seq_names)
            rec = rng.choice(pos_by_seq[seq])
            while True:
                other_seq = rng.choice(self.all_seq_names)
                if self.bk["seqs"][other_seq]["group"] != rec["group"]:
                    break
            samples.append({"kind": "mismatch", "kind_id": 2, "tpl_seq": other_seq, **rec})

        rng.shuffle(samples)
        self.samples = samples
        self.epoch = epoch

    def __len__(self):
        return len(self.samples)

    def _pick_online_template(self, tpl_seq: str, cur_frame: int, img0: np.ndarray, init_box, rng: random.Random):
        good_list = self.bk["good_tpl_by_seq"].get(tpl_seq, [])
        candidates = [item for item in good_list if abs(item[0] - cur_frame) >= 30]
        if candidates and rng.random() < 0.50:
            fr_u, box_u = rng.choice(candidates)
            img_u = load_image_rgb(frame_path(self.train_images, tpl_seq, fr_u))
            tf = 2.0 * rng.uniform(0.90, 1.10)
            return crop_template_patch(img_u, box_u, template_factor=tf, output_sz=128)
        tf0 = 2.0 * (rng.uniform(0.85, 1.15) if rng.random() < 0.5 else 1.0)
        return crop_template_patch(img0, init_box, template_factor=tf0, output_sz=128)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        rng = random.Random((self.base_seed + self.epoch * 100003 + idx) & 0xFFFFFFFF)

        tpl_seq = s["tpl_seq"]
        tpl_meta = self.bk["seqs"][tpl_seq]
        img0 = load_image_rgb(frame_path(self.train_images, tpl_seq, 0))
        tf0 = 2.0 * (rng.uniform(0.85, 1.15) if rng.random() < 0.5 else 1.0)
        z0 = crop_template_patch(img0, tpl_meta["init_box"], template_factor=tf0, output_sz=128)

        cur_fr = s["frame"] if s["kind"] != "mismatch" else 0
        zu = self._pick_online_template(tpl_seq, cur_fr, img0, tpl_meta["init_box"], rng)

        full_raw = load_image_rgb(frame_path(self.train_images, s["seq"], s["frame"]))
        full_img, scale, ox, oy = letterbox_full_frame(full_raw, (512, 640))

        gt_valid = s["kind"] == "pos"
        if gt_valid:
            x, y, w, h = s["gt_box"]
            gt_xyxy = [x * scale + ox, y * scale + oy, (x + w) * scale + ox, (y + h) * scale + oy]
        else:
            gt_xyxy = [0.0, 0.0, 0.0, 0.0]

        if rng.random() < 0.5:
            z0 = np.ascontiguousarray(cv2.flip(z0, 1))
            zu = np.ascontiguousarray(cv2.flip(zu, 1))
            full_img = np.ascontiguousarray(cv2.flip(full_img, 1))
            if gt_valid:
                W = 640.0
                gt_xyxy = [W - gt_xyxy[2], gt_xyxy[1], W - gt_xyxy[0], gt_xyxy[3]]

        if rng.random() < 0.8:
            full_img = _jitter_brightness_contrast(full_img, rng, (0.85, 1.15), (-15.0, 15.0))
            z0 = _jitter_brightness_contrast(z0, rng, (0.90, 1.10), (-10.0, 10.0))
            zu = _jitter_brightness_contrast(zu, rng, (0.90, 1.10), (-10.0, 10.0))

        if rng.random() < 0.75:
            full_img, gt_xyxy = _random_scale_aug(full_img, gt_xyxy, gt_valid, rng, (0.40, 1.35))

        return (
            normalize_tensor(z0),
            normalize_tensor(zu),
            normalize_tensor(full_img),
            torch.tensor(gt_xyxy, dtype=torch.float32),
            torch.tensor(gt_valid, dtype=torch.bool),
            torch.tensor(s["kind_id"], dtype=torch.long),
        )


class CalibrationAuditDataset(Dataset):
    """Deterministic evaluation set on the 46-sequence calibration partition."""

    def __init__(self, items: List[dict], cal_seqs: dict, train_images: Path):
        self.items = items
        self.cal_seqs = cal_seqs
        self.train_images = Path(train_images)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        tpl_meta = self.cal_seqs[it["tpl_seq"]]
        img0 = load_image_rgb(frame_path(self.train_images, it["tpl_seq"], 0))
        z0 = crop_template_patch(img0, tpl_meta["init_box"], template_factor=2.0, output_sz=128)
        full_raw = load_image_rgb(frame_path(self.train_images, it["seq"], it["frame"]))
        full_img, scale, ox, oy = letterbox_full_frame(full_raw, (512, 640))
        gt_valid = it["kind"] == "pos"
        if gt_valid:
            x, y, w, h = it["gt_box"]
            gt_xyxy = [x * scale + ox, y * scale + oy, (x + w) * scale + ox, (y + h) * scale + oy]
        else:
            gt_xyxy = [0.0, 0.0, 0.0, 0.0]
        return (
            normalize_tensor(z0),
            normalize_tensor(z0),
            normalize_tensor(full_img),
            torch.tensor(gt_xyxy, dtype=torch.float32),
            torch.tensor(gt_valid, dtype=torch.bool),
            idx,
        )


def build_cal_audit_items(
    cal_index: dict,
    max_general: int = 2500,
    max_mismatch: int = 1000,
    seed: int = 3407,
) -> List[dict]:
    rng = random.Random(seed)
    seen_pos = {}
    all_pos = [rec for _, recs in sorted(cal_index["pos_by_seq"].items()) for rec in recs]
    stride = max(1, len(all_pos) // max_general)
    for rec in all_pos[::stride][:max_general]:
        seen_pos[(rec["seq"], rec["frame"])] = {"kind": "pos", "tpl_seq": rec["seq"], "tags": {"general"}, **rec}
    for rec in cal_index["small_records"]:
        k = (rec["seq"], rec["frame"])
        if k in seen_pos:
            seen_pos[k]["tags"].add("small")
        else:
            seen_pos[k] = {"kind": "pos", "tpl_seq": rec["seq"], "tags": {"small"}, **rec}
    for rec in cal_index["cat2_records"]:
        k = (rec["seq"], rec["frame"])
        if k in seen_pos:
            seen_pos[k]["tags"].add("cat2")
        else:
            seen_pos[k] = {"kind": "pos", "tpl_seq": rec["seq"], "tags": {"cat2"}, **rec}
    items = list(seen_pos.values())
    for rec in cal_index["abs_records"]:
        items.append({"kind": "absent", "tpl_seq": rec["seq"], "tags": {"absent"}, **rec})
    cal_seqs = sorted(cal_index["seqs"].keys())
    for rec in rng.sample(all_pos, min(max_mismatch, len(all_pos))):
        while True:
            other = rng.choice(cal_seqs)
            if cal_index["seqs"][other]["group"] != rec["group"]:
                break
        items.append({"kind": "mismatch", "tpl_seq": other, "tags": {"mismatch"}, **rec})
    return items
