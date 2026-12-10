#!/usr/bin/env python3
"""Run a trained 22-class YOLO checkpoint on T3 clips with 7 or 11 camera folders."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from ultralytics import YOLO
from ultralytics.engine import results as results_module


def configure_font_scale(font_scale):
    """Set OpenCV label size in this inference process independently of box width."""
    original_annotator = results_module.Annotator

    class SmallLabelAnnotator(original_annotator):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if not self.pil:
                self.sf = font_scale
                self.tf = 1

    results_module.Annotator = SmallLabelAnnotator


def prepare_cpu_results(predictor):
    """Copy each result once before logging, plotting and per-box TXT formatting."""
    started = time.perf_counter()
    predictor.results = [result.cpu() for result in predictor.results]
    predictor.output_transfer_seconds = getattr(predictor, 'output_transfer_seconds', 0.0) + (
        time.perf_counter() - started
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--clip', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='0')
    parser.add_argument('--imgsz', type=int, default=1280)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--io-workers', type=int, default=0,
                        help='Threads per read/write pool; 0 keeps sequential I/O, try 4')
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--line-width', type=int, default=1, help='Box outline width in original image pixels')
    parser.add_argument('--font-scale', type=float, default=0.6, help='OpenCV label font scale; 0.6 gives small labels')
    parser.add_argument('--camera', help='One camera for a quick check; default is all available 7 or 11')
    parser.add_argument('--max-images', type=int, help='Limit images per camera for a quick check')
    parser.add_argument('--dry-run', action='store_true', help='Check inputs/checkpoint and print the plan without inference')
    args = parser.parse_args()

    weights = args.weights.resolve(strict=True)
    if not weights.is_file():
        raise ValueError('Weights must be a .pt file')
    clip = args.clip.resolve(strict=True)
    camera_root = clip / 'camera'
    if not camera_root.is_dir():
        camera_root = clip
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    images_by_camera = {}
    directories = [camera_root / args.camera] if args.camera else sorted(camera_root.iterdir())
    for path in directories:
        if path.is_dir():
            print(f'Listing images: {path.name}', flush=True)
            images = sorted(image for image in path.iterdir()
                            if image.suffix.lower() in extensions and image.is_file())
            if images:
                images_by_camera[path] = images
    cameras = list(images_by_camera)
    if args.camera:
        cameras = [path for path in cameras if path.name == args.camera]
    elif len(cameras) not in (7, 11):
        raise ValueError(f'Expected 7 or 11 image-bearing camera directories, found {len(cameras)}')
    if not cameras:
        raise ValueError('No matching camera directory')
    if args.max_images is not None and args.max_images <= 0:
        raise ValueError('--max-images must be positive')
    if args.batch < 1 or args.imgsz < 1 or not 0 <= args.conf <= 1:
        raise ValueError('batch/imgsz must be positive and conf must be in [0,1]')
    if not 0 <= args.io_workers <= 32:
        raise ValueError('io-workers must be between 0 and 32')
    if args.line_width < 1 or not 0 < args.font_scale <= 10:
        raise ValueError('line-width must be positive and font-scale must be in (0,10]')
    output = args.output.resolve()
    model = YOLO(str(weights))
    names = model.names
    if len(names) != 22:
        raise ValueError(f'Expected 22 classes in checkpoint, found {len(names)}')
    plan = {camera.name: len(images_by_camera[camera][:args.max_images]) for camera in cameras}
    print(json.dumps({'weights': str(weights), 'classes': len(names), 'camera_root': str(camera_root),
                      'images_per_camera': plan, 'total_images': sum(plan.values()),
                      'output': str(output)}, indent=2), flush=True)
    if args.dry_run:
        print('Dry run passed; no inference or prediction outputs written.', flush=True)
        return
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f'Output must be a new or empty directory: {output}')
    output.mkdir(parents=True, exist_ok=True)
    configure_font_scale(args.font_scale)
    model.add_callback('on_predict_postprocess_end', prepare_cpu_results)

    counts = {}
    for camera in cameras:
        camera_started = time.perf_counter()
        if model.predictor is not None:
            model.predictor.output_transfer_seconds = 0.0
        timings = {'preprocess': 0.0, 'inference': 0.0, 'postprocess': 0.0}
        images = images_by_camera[camera][:args.max_images]
        # A list of paths is loaded as one in-memory image batch by Ultralytics.
        # A text manifest keeps loading streamed and honours --batch on 4K cameras.
        source_list = output / '_sources' / (camera.name + '.txt')
        source_list.parent.mkdir(parents=True, exist_ok=True)
        source_list.write_text(''.join(str(path) + '\n' for path in images), encoding='utf-8')
        source = str(source_list)
        frame_count = 0
        box_count = 0
        io_stats = {}
        predict_args = dict(device=args.device, imgsz=args.imgsz, batch=args.batch,
                            conf=args.conf, line_width=args.line_width,
                            project=str(output), name=camera.name, exist_ok=True)
        if args.io_workers:
            from parallel_yolo_io import predict_parallel
            predictions = predict_parallel(model, source, output / camera.name,
                                           args.io_workers, io_stats, **predict_args)
        else:
            predictions = model.predict(source=source, stream=True, save=True,
                                        save_txt=True, save_conf=True, verbose=False, **predict_args)
        for result in predictions:
            frame_count += 1
            box_count += len(result.boxes)
            for key in timings:
                timings[key] += result.speed.get(key, 0.0) or 0.0
            if frame_count % 100 == 0:
                print(f'{camera.name}: {frame_count} images, {box_count} boxes', flush=True)
        seconds = time.perf_counter() - camera_started
        counts[camera.name] = {'images': frame_count, 'boxes': box_count,
                               'elapsed_seconds': seconds,
                               'output_transfer_seconds': model.predictor.output_transfer_seconds,
                               'io_worker_timings': io_stats,
                               'images_per_second': frame_count / seconds,
                               'average_model_ms_per_image': {key: value / max(frame_count, 1)
                                                              for key, value in timings.items()}}
        print(f'{camera.name}: finished {frame_count} images, {box_count} boxes', flush=True)
        print(f'{camera.name}: {seconds:.1f}s, {frame_count / seconds:.2f} images/s, batch={args.batch}', flush=True)

    summary = {'weights': str(weights), 'clip': str(clip), 'output': str(output),
               'line_width': args.line_width, 'font_scale': args.font_scale,
               'batch': args.batch, 'device': args.device, 'imgsz': args.imgsz, 'conf': args.conf,
               'output_processing': 'cpu_results_before_save',
               'io_workers_per_pool': args.io_workers,
               'finished_utc': datetime.now(timezone.utc).isoformat(),
               'counts': counts}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
