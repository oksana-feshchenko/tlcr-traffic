"""
Автотести методу. Запуск із кореня проєкту:
    python -m unittest -v
(або pytest, якщо встановлено). YOLO для тестів не потрібна — маски беруться за кольором.
"""
import os
import sys
import tempfile
import unittest

import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tlcr import strips as ts                      # noqa: E402
from tlcr.config import CAM18                      # noqa: E402
from tlcr.geometry import build_geometry          # noqa: E402
from tlcr.pipeline import run                      # noqa: E402
from tests.synthetic import color_segmenter, make_video   # noqa: E402


warnings.simplefilter("ignore", ResourceWarning)   # внутрішні потоки imageio-ffmpeg


class TestGeometry(unittest.TestCase):
    def test_calibration_error(self):
        g = build_geometry(CAM18, (800, 1280, 3))
        self.assertLess(g.calib_err_m.max(), 0.25, 'відхилення точок калібрування > 0,25 м')

    def test_strips(self):
        g = build_geometry(CAM18, (800, 1280, 3))
        self.assertEqual(g.cfg.K, 80)
        self.assertGreater(g.cnt.min(), 20, 'деякі смужки майже без пікселів')

    def test_scaled_frame(self):
        g = build_geometry(CAM18, (400, 640, 3))      # кадр удвічі менший — точки масштабуються
        self.assertLess(g.calib_err_m.max(), 0.4)


class TestStrips(unittest.TestCase):
    def setUp(self):
        self.g = build_geometry(CAM18, (800, 1280, 3))

    def test_occupancy_bounds(self):
        full = np.ones((800, 1280), bool)
        empty = np.zeros((800, 1280), bool)
        self.assertTrue(np.allclose(ts.strip_occupancy(full, self.g.flat, self.g.lab, self.g.cnt), 1))
        self.assertTrue(np.allclose(ts.strip_occupancy(empty, self.g.flat, self.g.lab, self.g.cnt), 0))

    def test_near_edge(self):
        B = np.zeros((1, 10), bool)
        B[0, 4:7] = True                                # авто займає смужки 4–6
        E = ts.near_edges(B)
        self.assertEqual(list(np.nonzero(E[0])[0]), [4], 'ближній край — перша зайнята смужка')

    def test_blink_filled(self):
        fps = 25
        O = np.zeros((50, 10))
        O[10:40, 3] = 1
        O[20:22, 3] = 0                                 # провал 0,08 с («мигання» маски)
        B = ts.binarize_clean(O, fps, ts.StripCfg(y1=5.0))
        self.assertTrue(B[10:40, 3].all(), 'короткий провал має бути заповнений')


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.video = os.path.join(cls.tmp, 'cam18stream_1580797611.mp4')
        cls.truth = make_video(cls.video, duration=30)

    def _check(self, fps):
        R = run(self.video, CAM18, proc_fps=fps, k_thr=(0.25, 0.25), out_root=os.path.join(self.tmp, 'res'),
                segmenter=color_segmenter)
        V = R.vehicles[~R.vehicles['аномалія']]
        tp, err = 0, []
        for ln in (1, 2):
            rt = self.truth[self.truth[:, 0] == ln - 1]
            vv = V[V['смуга'] == ln]
            pairs = ts.match_events(rt[:, 1], vv['час, с'].to_numpy(), 1.0)
            tp += len(pairs)
            err += [vv['швидкість, км/год'].iloc[j] - rt[i, 2] for i, j in pairs]
        recall = tp / len(self.truth)
        mae = float(np.mean(np.abs(err)))
        for f in ('result.mp4', 'vehicles.csv', 'summary.csv', 'fig_speed.png', 'fig_counts.png'):
            self.assertTrue(os.path.exists(os.path.join(R.out_dir, f)), f'немає {f}')
        return recall, mae

    def test_speed_and_count_10fps(self):
        recall, mae = self._check(10)
        self.assertGreaterEqual(recall, 0.9)
        self.assertLess(mae, 1.5)

    def test_speed_and_count_2fps(self):
        recall, mae = self._check(2)
        self.assertGreaterEqual(recall, 0.85)
        self.assertLess(mae, 2.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)


class TestForecastView(unittest.TestCase):
    def test_load_and_plot(self):
        from tlcr import forecast_view as fv
        if not os.path.exists(os.path.join(fv.DEFAULT_DIR, 'predictions_loo.csv')):
            self.skipTest('немає data/forecast/')
        fd = fv.load()
        self.assertEqual(len(fd.episodes), 13)
        self.assertEqual(set(fd.pred.H.unique()), {5, 10, 15})
        ev = fv.event_summary(fd, 10, 'p_B', 0.5)
        self.assertEqual(len(ev), 13)
        fv.fig_day(fd, fd.days[0], 10)
