"""
Автотести конфігурації камери: перевірка полів, вибір смуг, параметри методу з файлу, калібрування точками,
конфігурації NGSIM US-101. Запуск із кореня проєкту:  python -m unittest -v
"""
import os
import sys
import tempfile
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tlcr import strips as ts                                           # noqa: E402
from tlcr.config import CAM18, list_cameras, load_camera, validate_camera   # noqa: E402
from tlcr.geometry import build_geometry, strip_cfg                     # noqa: E402
from tlcr.pipeline import run                                           # noqa: E402
from tlcr.video import segmentation_key                                 # noqa: E402
from tests.synthetic import color_segmenter, make_video                 # noqa: E402

warnings.simplefilter("ignore", ResourceWarning)


def cam18_points():
    """Калібрування камери 18 у вигляді «points» (ті самі точки, що в cal_img + dash_img)."""
    L = CAM18['n_periods'] * CAM18['dash_period']
    W = CAM18['lane_w']
    world = [(0, 0), (W, 0), (W, L), (0, L)] + [(0, (k + 1) * CAM18['dash_period']) for k in range(len(CAM18['dash_img']))]
    img = CAM18['cal_img'] + CAM18['dash_img']
    g = {k: v for k, v in CAM18.items() if k not in ('cal_img', 'dash_img', 'dash_period', 'n_periods')}
    g['points'] = [[u, v, X, Y] for (u, v), (X, Y) in zip(img, world)]
    return g


class TestValidate(unittest.TestCase):
    def test_cam18_ok(self):
        self.assertIs(validate_camera(CAM18), CAM18)
        self.assertIn('cam18', list_cameras())

    def test_missing_fields(self):
        g = {k: v for k, v in CAM18.items() if k != 'cal_img'}
        with self.assertRaisesRegex(ValueError, 'cal_img'):
            validate_camera(g)

    def test_bad_lanes(self):
        for lanes in ([], [0, 1], [2, 2], 'abc'):
            with self.assertRaises(ValueError, msg=str(lanes)):
                validate_camera(dict(CAM18, lanes=lanes))

    def test_unknown_param(self):
        with self.assertRaisesRegex(ValueError, 'occ_thrr'):
            validate_camera(dict(CAM18, params={'occ_thrr': 0.4}))

    def test_bad_points(self):
        with self.assertRaises(ValueError):
            validate_camera(dict(cam18_points(), points=[[1, 2, 3, 4]] * 3))


class TestStripCfg(unittest.TestCase):
    def test_defaults_unchanged(self):
        """Без нових полів — ті самі параметри, що й раніше (смуги 1 і 2 по боках X = 0, зона 8–14 м)."""
        c = strip_cfg(CAM18)
        self.assertEqual(c.lanes, (1, 2))
        self.assertEqual(c.lane_x(0), (-3.75, 0.0))
        self.assertEqual(c.lane_x(1), (0.0, 3.75))
        self.assertEqual(c.zone, (8.0, 14.0))
        d = ts.StripCfg()
        for k in ('occ_thr', 'close_s', 'open_s', 'close_m', 'v_max', 'min_span_m', 'min_pts', 'y0', 'y1', 'dy'):
            self.assertEqual(getattr(c, k), getattr(d, k), k)

    def test_params_from_file(self):
        c = strip_cfg(dict(CAM18, params={'occ_thr': 0.4, 'min_span_m': 2.0, 'zone': [9, 13]}))
        self.assertEqual((c.occ_thr, c.min_span_m, c.zone), (0.4, 2.0, (9, 13)))

    def test_zone_follows_count_line(self):
        self.assertEqual(strip_cfg(dict(CAM18, y_mid=20.0)).zone, (17.0, 23.0))

    def test_lane_numbers(self):
        c = strip_cfg(dict(CAM18, lanes=3, lane_x0=0.0, lane_w=3.5))
        self.assertEqual(c.lanes, (1, 2, 3))
        self.assertEqual(c.lane_x(2), (7.0, 10.5))
        self.assertEqual(c.x_span, (0.0, 10.5))
        self.assertEqual(strip_cfg(dict(CAM18, lanes=[2])).lane_x(0), (0.0, 3.75))


class TestGeometryConfig(unittest.TestCase):
    def test_points_equal_rectangle(self):
        """Калібрування точками дає ті самі смужки, що й прямокутник на розмітці."""
        a = build_geometry(CAM18, (800, 1280, 3))
        b = build_geometry(cam18_points(), (800, 1280, 3))
        self.assertTrue(np.allclose(a.H, b.H))
        self.assertTrue(np.array_equal(a.lab, b.lab))

    def test_lane_subset(self):
        full = build_geometry(CAM18, (800, 1280, 3))
        one = build_geometry(dict(CAM18, lanes=[2]), (800, 1280, 3))
        self.assertEqual(len(one.cnt), full.cfg.K)
        self.assertTrue(np.array_equal(one.cnt, full.cnt[full.cfg.K:]), 'смужки смуги 2 мають бути ті самі')

    def test_lane_outside_roi(self):
        with self.assertRaisesRegex(ValueError, 'область'):
            build_geometry(dict(CAM18, lanes=[3]), (800, 1280, 3))

    def test_ngsim_configs(self):
        for name in ('ngsim_us101_cam7', 'ngsim_us101_cam8'):
            if name not in list_cameras():
                self.skipTest('немає ' + name)
            g = load_camera(name)
            geo = build_geometry(g, (480, 640, 3))
            self.assertEqual(list(geo.cfg.lanes), g['lanes'])
            self.assertLess(geo.calib_err_m.max(), 1.0, name)
            self.assertGreater(geo.cnt.min(), 20, name)

    def test_params_keep_segmentation(self):
        """Зміна порогів не змінює ключ сегментації, зміна меж смужок — змінює."""
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as f:
            f.write(b'0' * 1000)
        try:
            k0 = segmentation_key(f.name, CAM18, 5, 960, None)
            self.assertEqual(k0, segmentation_key(f.name, dict(CAM18, params={'occ_thr': 0.4}), 5, 960, None))
            self.assertNotEqual(k0, segmentation_key(f.name, dict(CAM18, params={'y1': 30.0}), 5, 960, None))
            self.assertNotEqual(k0, segmentation_key(f.name, dict(CAM18, lanes=[2]), 5, 960, None))
        finally:
            os.remove(f.name)


class TestPipelineLanes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.video = os.path.join(cls.tmp, 'synthetic.mp4')
        cls.truth = make_video(cls.video, duration=20)

    def _run(self, geom):
        return run(self.video, geom, proc_fps=10, k_thr=(0.25, 0.25), out_root=os.path.join(self.tmp, 'res'),
                   segmenter=color_segmenter)

    def test_one_lane_same_as_full(self):
        full, one = self._run(CAM18), self._run(dict(CAM18, lanes=[2]))
        self.assertEqual(list(one.summary['Смуга']), [2, 'разом'])
        self.assertEqual(set(one.vehicles['смуга']), {2})
        a = full.vehicles[full.vehicles['смуга'] == 2].reset_index(drop=True)
        b = one.vehicles.reset_index(drop=True)
        self.assertEqual(list(a['швидкість, км/год']), list(b['швидкість, км/год']))
        for f in ('result.mp4', 'fig_spacetime.png', 'fig_counts.png'):
            self.assertTrue(os.path.exists(os.path.join(one.out_dir, f)), f)


if __name__ == '__main__':
    unittest.main(verbosity=2)
