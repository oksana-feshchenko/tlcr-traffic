"""
Автотести REST API (fastapi.testclient). YOLO не потрібна: сегментатор замінено на color_segmenter.
Запуск із кореня проєкту:  python -m unittest -v tests.test_api
"""
import os
import shutil
import sys
import tempfile
import time
import unittest
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient          # noqa: E402

from api.main import create_app                    # noqa: E402
from api.settings import Settings                  # noqa: E402
from tests.synthetic import color_segmenter, make_video   # noqa: E402

warnings.simplefilter('ignore', ResourceWarning)   # внутрішні потоки imageio-ffmpeg


def fake_segmenter(model, imgsz):
    return color_segmenter


class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.video = os.path.join(cls.tmp, 'cam18stream_1580797611.mp4')
        make_video(cls.video, duration=30)            # як у test_method: на коротших фрагментах напрямок оцінюється ненадійно
        cls.settings = Settings(storage_dir=os.path.join(cls.tmp, 'storage'), max_upload_mb=50, cache_dir='')
        cls.client = TestClient(create_app(cls.settings, segmenter_factory=fake_segmenter))
        cls.client.__enter__()                         # запуск lifespan: база й воркер
        cls.job_id = cls._submit()
        cls.final = cls._wait(cls.job_id)

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def _submit(cls, **params):
        data = {'fps': 5, 'max_seconds': 0, 'k1': 0.47, 'k2': 0.25, **params}
        with open(cls.video, 'rb') as f:
            r = cls.client.post('/api/v1/videos', data=data,
                                files={'video': (os.path.basename(cls.video), f, 'video/mp4')})
        assert r.status_code == 202, r.text
        return r.json()['job_id']

    @classmethod
    def _wait(cls, job_id, timeout=180):
        t0 = time.time()
        while time.time() - t0 < timeout:
            st = cls.client.get(f'/api/v1/jobs/{job_id}').json()
            if st['status'] in ('done', 'failed'):
                return st
            time.sleep(0.5)
        raise AssertionError(f'Задача {job_id} не завершилася за {timeout} с')

    # -------------------------------------------------- службові
    def test_health(self):
        r = self.client.get('/health')
        self.assertEqual(r.status_code, 200)
        h = r.json()
        self.assertEqual(h['status'], 'ok')
        self.assertIsInstance(h['gpu'], bool)
        self.assertIn('model_loaded', h)

    def test_docs(self):
        self.assertEqual(self.client.get('/docs').status_code, 200)
        spec = self.client.get('/openapi.json').json()
        self.assertIn('/api/v1/videos', spec['paths'])

    # -------------------------------------------------- задача на синтетичному відео
    def test_job_done(self):
        self.assertEqual(self.final['status'], 'done', self.final.get('error'))
        self.assertEqual(self.final['progress'], 1.0)
        self.assertEqual(self.final['params']['k1'], 0.47)
        self.assertIsNone(self.final['params']['max_seconds'])
        self.assertEqual(self.final['filename'], 'cam18stream_1580797611.mp4')

    def test_result_json(self):
        r = self.client.get(f'/api/v1/jobs/{self.job_id}/result')
        self.assertEqual(r.status_code, 200, r.text)
        res = r.json()
        self.assertIn('Оброблено', res['info'])
        self.assertAlmostEqual(res['duration_s'], 30, delta=1)
        self.assertEqual([str(s['Смуга']) for s in res['summary']], ['1', '2', 'разом'])
        self.assertGreater(len(res['vehicles']), 5, 'на синтетичному відео мають бути авто')
        self.assertIn('швидкість, км/год', res['vehicles'][0])
        names = {f['name'] for f in res['files']}
        for n in ('result.mp4', 'vehicles.csv', 'summary.csv', 'fig_speed.png', 'fig_counts.png'):
            self.assertIn(n, names)
        self.assertNotIn('strips.npz', names, 'внутрішній кеш не віддається')

    def test_download_files(self):
        r = self.client.get(f'/api/v1/jobs/{self.job_id}/files/result.mp4')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers['content-type'], 'video/mp4')
        self.assertGreater(len(r.content), 1000)
        r = self.client.get(f'/api/v1/jobs/{self.job_id}/files/vehicles.csv')
        self.assertEqual(r.status_code, 200)
        self.assertIn('швидкість, км/год', r.content.decode('utf-8-sig'))

    def test_job_list(self):
        r = self.client.get('/api/v1/jobs')
        self.assertEqual(r.status_code, 200)
        self.assertIn(self.job_id, [j['job_id'] for j in r.json()['jobs']])

    # -------------------------------------------------- помилки
    def test_unknown_job_404(self):
        for url in ('/api/v1/jobs/nope', '/api/v1/jobs/nope/result', '/api/v1/jobs/nope/files/result.mp4'):
            self.assertEqual(self.client.get(url).status_code, 404, url)

    def test_unknown_file_404(self):
        r = self.client.get(f'/api/v1/jobs/{self.job_id}/files/fig_missing.png')
        self.assertEqual(r.status_code, 404)

    def test_path_traversal_rejected(self):
        # «/» закодовано як %2F, щоб HTTP-клієнт не нормалізував шлях і «../» дійшов до сервера
        for name in ('..%2F..%2Fjobs.db', '..%2Fgeom.json', '%2E%2E%2Fcam18stream_1580797611.mp4',
                     'strips.npz', '..%5Cjobs.db', 'sub%2F..%2F..%2Fjobs.db'):
            r = self.client.get(f'/api/v1/jobs/{self.job_id}/files/{name}')
            self.assertIn(r.status_code, (400, 404), name)
            self.assertNotIn(b'SQLite', r.content, name)
        r = self.client.get(f'/api/v1/jobs/{self.job_id}/files/..%2F..%2Fjobs.db')
        self.assertEqual(r.status_code, 400)

    def test_bad_upload(self):
        r = self.client.post('/api/v1/videos', files={'video': ('notes.txt', b'hello', 'text/plain')})
        self.assertEqual(r.status_code, 400)
        with open(self.video, 'rb') as f:
            r = self.client.post('/api/v1/videos', data={'fps': 0},
                                 files={'video': ('cam.mp4', f, 'video/mp4')})
        self.assertEqual(r.status_code, 422)

    # -------------------------------------------------- стан після перезапуску
    def test_state_persists(self):
        import sqlite3
        from contextlib import closing
        with closing(sqlite3.connect(self.settings.db_path)) as db:
            vp, od = db.execute('SELECT video_path, out_dir FROM jobs WHERE id = ?', (self.job_id,)).fetchone()
        for p in (vp, od):                            # шляхи відносні — сховище можна переносити
            self.assertFalse(os.path.isabs(p), p)
            self.assertTrue(p.startswith(f'jobs/{self.job_id}/'), p)
        with TestClient(create_app(self.settings, segmenter_factory=fake_segmenter)) as c2:
            r = c2.get(f'/api/v1/jobs/{self.job_id}')
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()['status'], 'done')

    # -------------------------------------------------- кеш сегментації (results/ з Colab)
    def test_results_cache(self):
        def no_segmentation(model, imgsz):
            raise AssertionError('сегментацію мало бути взято з кешу')

        # папка першої задачі містить <відео>_<ключ>/strips.npz — така сама, як results/ після Colab
        cache = os.path.join(self.settings.jobs_dir, self.job_id)
        st2 = Settings(storage_dir=os.path.join(self.tmp, 'storage_cache'), cache_dir=cache)
        with TestClient(create_app(st2, segmenter_factory=no_segmentation)) as c2:
            with open(self.video, 'rb') as f:              # інша назва файлу — кеш шукається за вмістом
                r = c2.post('/api/v1/videos', data={'fps': 5, 'max_seconds': 0},
                            files={'video': ('renamed.mp4', f, 'video/mp4')})
            job = r.json()['job_id']
            t0 = time.time()
            while (st := c2.get(f'/api/v1/jobs/{job}').json())['status'] not in ('done', 'failed'):
                self.assertLess(time.time() - t0, 120)
                time.sleep(0.3)
            self.assertEqual(st['status'], 'done', st['error'])
            res = c2.get(f'/api/v1/jobs/{job}/result').json()
            self.assertIn('Сегментацію взято зі збереженого результату', res['info'])
            self.assertGreater(len(res['vehicles']), 5)

            with open(self.video, 'rb') as f:              # інші налаштування — кешу немає, потрібна YOLO
                job = c2.post('/api/v1/videos', data={'fps': 2, 'max_seconds': 0},
                              files={'video': ('renamed.mp4', f, 'video/mp4')}).json()['job_id']
            while (st := c2.get(f'/api/v1/jobs/{job}').json())['status'] not in ('done', 'failed'):
                time.sleep(0.3)
            self.assertEqual(st['status'], 'failed')
            self.assertIn('мало бути взято з кешу', st['error'])

    # -------------------------------------------------- прогноз затору
    def test_forecast(self):
        from tlcr import forecast_view as fv
        if not os.path.exists(os.path.join(fv.DEFAULT_DIR, 'predictions_loo.csv')):
            self.skipTest('немає data/forecast/')
        days = self.client.get('/api/v1/forecast/days').json()
        self.assertGreater(len(days), 0)
        day = days[0]['day']
        r = self.client.get('/api/v1/forecast', params={'day': day, 'H': 10})
        self.assertEqual(r.status_code, 200, r.text)
        fc = r.json()
        self.assertGreater(len(fc['series']), 0)
        self.assertGreater(len(fc['predictions']), 0)
        self.assertIn('p_B', fc['predictions'][0])
        self.assertEqual(len(fc['events']), 13)
        self.assertEqual(self.client.get('/api/v1/forecast', params={'day': '1999-01-01'}).status_code, 404)
        self.assertEqual(self.client.get('/api/v1/forecast', params={'day': day, 'H': 7}).status_code, 422)


if __name__ == '__main__':
    unittest.main(verbosity=2)
