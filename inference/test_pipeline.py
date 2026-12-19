"""
test_pipeline.py — Unit Tests for Two-Stage Detection Pipeline & Classical CV Filtering
"""

import unittest
import numpy as np
import cv2
from detection_utils import (
    apply_forced_darkening,
    boxes_interact,
    verify_color_roi,
    remove_nested_boxes,
    merge_overlapping_boxes,
    HSV_FIRE_LOWER,
    HSV_FIRE_UPPER,
    HSV_SMOKE_LOWER,
    HSV_SMOKE_UPPER,
    FIRE_MIN_RATIO,
    SMOKE_MIN_RATIO,
    NESTED_OVERLAP_THRESHOLD,
    MERGE_IOU_THRESHOLD,
    CONF_THRESHOLD
)


class TestPipeline(unittest.TestCase):

    def test_forced_darkening(self):
        # Create a solid bright BGR image
        frame = np.full((100, 100, 3), 200, dtype=np.uint8)
        darkened_bgr, hsv_frame = apply_forced_darkening(frame, factor=0.5)

        # Original V was ~200, after 0.5 factor it should be ~100
        original_v = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 2]
        darkened_v = hsv_frame[:, :, 2]
        self.assertTrue(np.allclose(darkened_v, original_v * 0.5, atol=2))
        self.assertEqual(darkened_bgr.shape, frame.shape)

    def test_boxes_interact(self):
        # Same class
        box1 = (10, 10, 50, 50, 0.9, 0)
        box2 = (20, 20, 40, 40, 0.8, 0)
        self.assertTrue(boxes_interact(box1, box2))

        # Different class
        box3 = (10, 10, 50, 50, 0.9, 1)
        self.assertFalse(boxes_interact(box1, box3))

    def test_fire_color_verification(self):
        # Create an image with a fire-colored patch (Hue ~ 20, Sat ~ 200, Val ~ 200)
        hsv_img = np.zeros((100, 100, 3), dtype=np.uint8)
        # Put 2 fire pixels out of 100x100 = 10000 pixels (ratio = 0.0002 > 0.0001)
        hsv_img[10:12, 10:11] = [20, 200, 200]

        box = (0, 0, 100, 100, 0.9, 0)
        is_valid, ratio = verify_color_roi(hsv_img, box, "Fire")
        self.assertTrue(is_valid)
        self.assertGreater(ratio, FIRE_MIN_RATIO)

        # Non-fire patch (Pure green: Hue 60, Sat 255, Val 255)
        hsv_green = np.full((100, 100, 3), [60, 255, 255], dtype=np.uint8)
        is_valid_green, ratio_green = verify_color_roi(hsv_green, box, "Fire")
        self.assertFalse(is_valid_green)
        self.assertEqual(ratio_green, 0.0)

    def test_smoke_color_verification(self):
        # Smoke is low-saturation, brightness-based (e.g. H=0, S=20, V=150)
        hsv_img = np.zeros((100, 100, 3), dtype=np.uint8)
        # Fill 40% with smoke color (ratio = 0.40 > 0.30)
        hsv_img[:40, :] = [0, 20, 150]
        # Fill remaining 60% with high saturation color (non-smoke)
        hsv_img[40:, :] = [100, 220, 200]

        box = (0, 0, 100, 100, 0.8, 1)
        is_valid, ratio = verify_color_roi(hsv_img, box, "Smoke")
        self.assertTrue(is_valid)
        self.assertGreaterEqual(ratio, SMOKE_MIN_RATIO)

        # Only 10% smoke color (ratio = 0.10 < 0.30 threshold)
        hsv_low_smoke = np.full((100, 100, 3), [100, 220, 200], dtype=np.uint8)
        hsv_low_smoke[:10, :] = [0, 20, 150]
        is_valid_low, ratio_low = verify_color_roi(hsv_low_smoke, box, "Smoke")
        self.assertFalse(is_valid_low)
        self.assertLess(ratio_low, SMOKE_MIN_RATIO)

    def test_nested_box_removal(self):
        # Large outer box and small inner box (same class 0)
        outer_box = (0, 0, 100, 100, 0.85, 0)
        inner_box = (10, 10, 40, 40, 0.60, 0) # 100% inside outer box -> overlap with smaller_area = 1.0 > 0.70

        boxes = [outer_box, inner_box]
        filtered = remove_nested_boxes(boxes, overlap_threshold=0.70)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0], outer_box)

        # Same nested scenario but different classes (Fire vs Smoke)
        inner_box_smoke = (10, 10, 40, 40, 0.60, 1) # Class 1 (Smoke)
        boxes_diff_class = [outer_box, inner_box_smoke]
        filtered_diff = remove_nested_boxes(boxes_diff_class, overlap_threshold=0.70)
        self.assertEqual(len(filtered_diff), 2)  # Different classes must NOT suppress each other

    def test_box_merging(self):
        # Two overlapping boxes of same class with IoU > 0.30
        box1 = (0, 0, 50, 50, 0.7, 0)
        box2 = (20, 0, 70, 50, 0.9, 0)
        # Intersection = 30*50 = 1500, Union = 50*50 + 50*50 - 1500 = 3500 -> IoU = 1500/3500 = ~0.428 > 0.30

        boxes = [box1, box2]
        merged = merge_overlapping_boxes(boxes, iou_threshold=0.30)
        self.assertEqual(len(merged), 1)
        m_x1, m_y1, m_x2, m_y2, m_conf, m_cls = merged[0]
        self.assertEqual(m_x1, 0)
        self.assertEqual(m_y1, 0)
        self.assertEqual(m_x2, 70)
        self.assertEqual(m_y2, 50)
        self.assertEqual(m_conf, 0.9)  # Higher confidence kept
        self.assertEqual(m_cls, 0)

        # Overlapping boxes of different classes should NOT merge
        box2_diff = (20, 0, 70, 50, 0.9, 1)
        merged_diff = merge_overlapping_boxes([box1, box2_diff], iou_threshold=0.30)
        self.assertEqual(len(merged_diff), 2)


if __name__ == "__main__":
    unittest.main()
