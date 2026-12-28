#!/usr/bin/env python3
"""CPU-only unit tests verifying GVATrack paper-to-code invariants, state machines, and metrics."""

import csv
import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gvatrack.data.splits import DEFAULT_SPLITS_DIR, group_partition, load_split_manifests
from gvatrack.models.agt import AGTTemplateController, CausalTrajectoryTracker
from gvatrack.models.ccv import (
    select_candidates_from_dets,
    select_verified_candidate,
    update_presence_hysteresis,
)
from gvatrack.utils.metrics import evaluate_sequence, paired_cluster_bootstrap


class TestGVATrackConsistency(unittest.TestCase):
    def test_default_config_matches_paper_section_4_1(self):
        cfg = json.loads((REPO_ROOT / "configs" / "gvatrack_default.json").read_text(encoding="utf-8"))
        bb = cfg["backbone"]
        self.assertEqual(bb["depth"], 8)
        self.assertEqual(bb["template_size"], 128)
        self.assertEqual(bb["search_size"], 288)
        self.assertAlmostEqual(bb["search_factor"], 4.5)
        self.assertEqual(bb["global_size"], [512, 640])
        self.assertEqual(bb["pos_embed_src_grid"], [18, 18])
        self.assertEqual(bb["pos_embed_dst_grid"], [32, 40])

        tc = cfg["tc_grn"]
        self.assertEqual(tc["tap_blocks"], [2, 5, 7])
        self.assertTrue(tc["enable_p2"])
        self.assertEqual(tc["strides"], [4, 8, 16, 32])

        inf = cfg["inference"]
        self.assertEqual(inf["trigger_op"], "corner_and")
        self.assertEqual(inf["enter_streak"], 3)
        self.assertEqual(inf["cooldown_frames"], 5)
        self.assertAlmostEqual(inf["tau_det"], 0.24)
        self.assertAlmostEqual(inf["tau_verify"], 0.50)
        self.assertEqual(inf["presence_k_enter"], 1)
        self.assertAlmostEqual(inf["presence_tau_recover"], 0.50)
        self.assertEqual(inf["agt_policy"], "agt_150")
        self.assertAlmostEqual(inf["tau_anchor"], 0.55)
        self.assertEqual(inf["tpl_min_streak"], 5)

    def test_splits_disjoint_and_pure(self):
        splits = load_split_manifests(DEFAULT_SPLITS_DIR)
        self.assertEqual(len(splits["train_fit"]), 154)
        self.assertEqual(len(splits["train_cal"]), 46)
        self.assertEqual(len(splits["test120"]), 120)

        fit_groups = set(splits["train_fit"].values())
        cal_groups = set(splits["train_cal"].values())
        test_groups = set(splits["test120"].values())
        self.assertEqual(len(fit_groups), 59)
        self.assertEqual(len(cal_groups), 11)
        self.assertEqual(len(test_groups), 38)
        self.assertEqual(fit_groups & cal_groups, set())
        self.assertTrue(all(group_partition(g) == "fit" for g in fit_groups))
        self.assertTrue(all(group_partition(g) == "calibration" for g in cal_groups))

        for name in ("train_fit_154.csv", "train_cal_46.csv", "test120_source_groups.csv"):
            with (DEFAULT_SPLITS_DIR / name).open(encoding="utf-8") as f:
                header = next(csv.reader(f))
            self.assertEqual(header, ["id", "source_group"])

    def test_ccv_candidate_selection_and_presence_hysteresis(self):
        dets = [
            [100.0, 100.0, 140.0, 140.0, 0.25],
            [200.0, 200.0, 240.0, 240.0, 0.20],
            [300.0, 300.0, 340.0, 340.0, 0.10],
        ]
        cands, scores = select_candidates_from_dets(
            dets, img_w=640, img_h=512, lb_scale=1.0, lb_ox=0.0, lb_oy=0.0, tau_det=0.24
        )
        # Only det 0 passes 0.24, adaptive relax (0.75 * 0.24 = 0.18) admits det 1
        self.assertEqual(len(cands), 2)
        self.assertEqual(scores, [0.25, 0.20])

        verified = [
            {"box": [0, 0, 10, 10], "det_score": 0.80, "p_rel": 0.49},
            {"box": [1, 1, 10, 10], "det_score": 0.20, "p_rel": 0.60},
            {"box": [2, 2, 10, 10], "det_score": 0.60, "p_rel": 0.55},
        ]
        best = select_verified_candidate(verified, tau_verify=0.50, det_score_weight=0.25)
        # 0.55 + 0.25*0.60 = 0.70 > 0.60 + 0.25*0.20 = 0.65
        self.assertEqual(best["box"], [2, 2, 10, 10])

        params = {
            "enable_presence_gating": True,
            "tau_abs": 0.019,
            "tau_verify": 0.50,
            "presence_k_enter": 1,
            "presence_tau_rel_abs": 0.35,
            "presence_tau_ema_abs": 0.60,
            "presence_tau_recover": 0.50,
            "presence_latched": True,
        }
        # Enters absent when all evidence is below threshold
        pres, in_abs = update_presence_hysteresis(
            active_lost=True, jumped=False, lost_streak=1,
            det_max=0.01, max_v_rel=0.20, p_rel_local=0.20, p_rel_ema=0.40,
            in_absent=False, params=params,
        )
        self.assertFalse(pres)
        self.assertTrue(in_abs)
        # Remains latched while still lost and p_rel_local < tau_recover
        pres2, in_abs2 = update_presence_hysteresis(
            active_lost=True, jumped=False, lost_streak=2,
            det_max=0.10, max_v_rel=0.30, p_rel_local=0.40, p_rel_ema=0.45,
            in_absent=in_abs, params=params,
        )
        self.assertFalse(pres2)
        self.assertTrue(in_abs2)
        # Recovers on resync jump or p_rel_local >= tau_recover
        pres3, in_abs3 = update_presence_hysteresis(
            active_lost=True, jumped=False, lost_streak=3,
            det_max=0.01, max_v_rel=0.10, p_rel_local=0.52, p_rel_ema=0.48,
            in_absent=in_abs2, params=params,
        )
        self.assertTrue(pres3)
        self.assertFalse(in_abs3)

    def test_agt_gating_and_priority_reset(self):
        agt = AGTTemplateController(policy="agt_150", tau_tpl=0.89, tau_anchor=0.55, min_stable_streak=5)
        self.assertFalse(agt.should_update(100, False, 0, 0.95, 10, 0.80))   # interval < 150
        self.assertFalse(agt.should_update(150, True, 0, 0.95, 10, 0.80))    # active_lost
        self.assertFalse(agt.should_update(150, False, 1, 0.95, 10, 0.80))   # cooldown > 0
        self.assertFalse(agt.should_update(150, False, 0, 0.85, 10, 0.80))   # low reliability
        self.assertFalse(agt.should_update(150, False, 0, 0.95, 4, 0.80))    # low streak
        self.assertFalse(agt.should_update(150, False, 0, 0.95, 5, 0.50))    # below anchor threshold
        self.assertTrue(agt.should_update(150, False, 0, 0.95, 5, 0.60))

        # Priority reset on jump restarts the 150-frame counter
        agt.reset_on_jump(140)
        self.assertFalse(agt.should_update(200, False, 0, 0.95, 10, 0.80))
        self.assertTrue(agt.should_update(290, False, 0, 0.95, 10, 0.80))

        # EMA resets directly to accepted candidate reliability on jump
        tracker = CausalTrajectoryTracker(window=10, ema_alpha=0.4)
        tracker.reset([10, 10, 20, 20])
        tracker.update(0.10, [10, 10, 20, 20], jumped=False)
        st = tracker.update(0.82, [50, 50, 20, 20], jumped=True)
        self.assertAlmostEqual(st["p_rel_ema"], 0.82)

    def test_metrics_decoupled_modes_and_bootstrap(self):
        gt = [[10, 10, 20, 20], [10, 10, 20, 20], [0, 0, 0, 0], [12, 12, 20, 20]]
        exist = [1, 1, 0, 1]
        boxes = [[10, 10, 20, 20], [10, 10, 20, 20], [100, 100, 20, 20], [12, 12, 20, 20]]
        present = [True, True, False, True]

        m_cont = evaluate_sequence(boxes, present, gt, exist, output_mode="continuous")
        m_empty = evaluate_sequence(boxes, present, gt, exist, output_mode="empty_on_absent")
        # Exact match on visible frames and correct absence report -> SA = 1.0 in both modes
        self.assertAlmostEqual(m_cont["SA"], 1.0)
        self.assertAlmostEqual(m_empty["SA"], 1.0)
        self.assertAlmostEqual(m_cont["AUC"], m_empty["AUC"])

        # Visible false absence lowers empty_on_absent AUC while SA stays consistent between modes
        present_fa = [True, False, False, True]
        m_c2 = evaluate_sequence(boxes, present_fa, gt, exist, output_mode="continuous")
        m_e2 = evaluate_sequence(boxes, present_fa, gt, exist, output_mode="empty_on_absent")
        self.assertAlmostEqual(m_c2["SA"], m_e2["SA"])
        self.assertGreater(m_c2["AUC"], m_e2["AUC"])

        ctrl = [
            {"id": "s1", "source_group": "g1", "AUC": 0.60, "SA": 0.60, "P": 0.80, "P_Norm": 0.75},
            {"id": "s2", "source_group": "g2", "AUC": 0.62, "SA": 0.62, "P": 0.82, "P_Norm": 0.77},
        ]
        cand = [
            {"id": "s1", "source_group": "g1", "AUC": 0.68, "SA": 0.70, "P": 0.90, "P_Norm": 0.85},
            {"id": "s2", "source_group": "g2", "AUC": 0.70, "SA": 0.72, "P": 0.92, "P_Norm": 0.87},
        ]
        boot = paired_cluster_bootstrap(ctrl, cand, draws=1000, seed=3407)
        self.assertAlmostEqual(boot["metrics_pp"]["SA"]["mean"], 10.0, places=6)


if __name__ == "__main__":
    unittest.main()
