"""
cli.py — обробка відео з командного рядка (без вебінтерфейсу).

Приклад:
    python cli.py data/cam18stream_1580797611.mp4 --fps 5 --max-seconds 60
Результати: results/<назва_відео>_<ключ>/ (result.mp4, fig_*.png, vehicles.csv, summary.csv)
"""
import argparse
import os

import pandas as pd

from tlcr import load_camera, run


def main():
    ap = argparse.ArgumentParser(description='Швидкість, кількість та інтенсивність руху за відео (TLCR смужок)')
    ap.add_argument('video', help='шлях до відео')
    ap.add_argument('--camera', default='cam18', help='конфігурація камери: назва з configs/ або шлях до JSON')
    ap.add_argument('--fps', type=float, default=5, help='кадрів/с для обробки (2, 5, 10, 25)')
    ap.add_argument('--model', default='yolo11s-seg', help='yolo11s-seg або yolo11n-seg (швидша на процесорі)')
    ap.add_argument('--imgsz', type=int, default=960, help='розмір входу YOLO (640 — швидше)')
    ap.add_argument('--k', type=float, nargs=2, default=[0.47, 0.25],
                    help='пороги базового порогового методу для смуг 1 і 2 (для порівняння)')
    ap.add_argument('--max-seconds', type=float, default=None, help='обробити лише перші N секунд')
    ap.add_argument('--out', default='results', help='папка результатів')
    a = ap.parse_args()

    from tlcr.segmentation import YoloSegmenter
    seg = YoloSegmenter(weights=a.model + '.pt', imgsz=a.imgsz)
    R = run(a.video, load_camera(a.camera), a.fps, f'{a.model}:{a.imgsz}', tuple(a.k), a.max_seconds,
            out_root=a.out, segmenter=seg, progress=lambda f, s: print(f'[{100 * f:5.1f}%] {s}', flush=True))
    pd.set_option('display.width', 200)
    print('\n' + R.info)
    print(R.summary.to_string(index=False))
    print('Результати:', os.path.abspath(R.out_dir))


if __name__ == '__main__':
    main()
