#!/usr/bin/env python3
"""YOLO inference with the RTMDet 11-camera input/output contract."""
import argparse
import hashlib
import json
import os
import pickle
import subprocess
import tempfile
import time
from pathlib import Path
from functools import partial

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils import nms

from parallel_yolo_io import ParallelImages, StageTimes
from pkl_contract import CAMERAS11, CATEGORIES22, build_camera_result
from predict_yolo11_clip import prepare_cpu_results

DEFAULT_OPERATOR = '/mnt/wzb-workspace/pipline-pvb/code/src/VD-RTMDET-11V-CATEGORY'


def local_spec(origin, operator_root, limit=None):
    """Use alignment-selected images and the original data-link, never guessed S3 paths."""
    origin = Path(origin).resolve(strict=True)
    tag = json.loads((origin / 'data-tag.json').read_text())
    remote = tag['data_link'].rstrip('/')
    if not remote.startswith('s3://'):
        raise ValueError('data-tag.json data_link must be an original s3:// path')
    if (origin / 's3_prefix.txt').exists():
        remote = (origin / 's3_prefix.txt').read_text().strip().rstrip('/')
        if not remote.startswith('s3://'):
            raise ValueError('s3_prefix.txt must contain an original s3:// path')
    alignment = json.loads((origin / 'sensor_temporal_alignment.json').read_text())
    paths = {camera: {} for camera in CAMERAS11}
    for bundle in alignment:
        if len(bundle) != 1:
            raise ValueError('Alignment bundle must contain exactly one timestamp')
        sensors = next(iter(bundle.values()))
        for camera in CAMERAS11:
            if camera not in sensors:
                continue
            relative = Path(sensors[camera])
            if relative.is_absolute() or '..' in relative.parts or relative.parent.name != camera:
                raise ValueError(f'Unexpected alignment path: {relative}')
            local = origin / relative
            paths[camera][str(local)] = remote + '/' + relative.as_posix()
    mask_dir = Path(operator_root) / 'code/autolabel/occ_mask' / tag['test_car_id']
    cameras = {}
    for camera in CAMERAS11:
        pairs = sorted(paths[camera].items())
        if limit is not None:
            pairs = pairs[:limit]
        if not pairs:
            raise ValueError(f'No alignment-selected images for {camera}')
        masks = sorted(mask_dir.glob(camera + '_mask.*')) if mask_dir.is_dir() else []
        if len(masks) > 1:
            raise ValueError(f'Ambiguous ego mask for {camera}')
        cameras[camera] = {'images': [{'local': p, 'filename': s} for p, s in pairs],
                           'mask': str(masks[0]) if masks else None}
    return {'cameras': cameras, 'origin_path': str(origin),
            'ego_mask_vehicle_id': tag['test_car_id'],
            'ego_mask_policy': 'Exact vehicle-id match, as in the original operator; no default fallback.'}


def load_mask(path):
    if not path:
        return None
    if Path(path).suffix == '.npy':
        return np.load(path, allow_pickle=False)
    mask = cv2.imread(str(path))
    if mask is None:
        raise OSError(f'Cannot read ego mask: {path}')
    return mask[:, :, 0] != 0


def run_spec(spec, weights, output, device='0', batch=4, imgsz=1280, workers=4,
             preprocess_workers=4, prefetch_batches=2):
    started = time.perf_counter()
    weights = Path(weights).resolve(strict=True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob('*#object.pkl')) or (output / 'yolo_operator_report.json').exists():
        raise FileExistsError(f'Output already contains detection results: {output}')
    cameras = spec['cameras']
    local_filename_root = spec.get('origin_path') if spec.get('allow_local_filenames') is True else None
    if spec.get('allow_local_filenames') is True and (not local_filename_root or not Path(local_filename_root).is_absolute()):
        raise ValueError('Explicit local filenames require an absolute origin_path')
    if list(cameras) != list(CAMERAS11):
        raise ValueError('Input must contain the 11 cameras in canonical order')
    # Ultralytics interprets a numeric device as a physical id and rewrites
    # CUDA_VISIBLE_DEVICES. Preserve the single device leased by the scheduler.
    slot = os.environ.get('PVB_SLOT_GPU')
    if slot and str(device) in ('0', 'cuda:0'):
        if os.environ.get('CUDA_VISIBLE_DEVICES') != slot:
            raise ValueError('YOLO GPU slot does not match CUDA_VISIBLE_DEVICES')
        device = slot
    model = YOLO(str(weights))
    if tuple(model.names[i] for i in range(len(model.names))) != CATEGORIES22:
        raise ValueError('Checkpoint class order does not match the original 22 categories')
    model.add_callback('on_predict_postprocess_end', prepare_cpu_results)
    predictor_args = {}
    if preprocess_workers:
        from prefetch_yolo_preprocess import make_prefetch_predictor
        predictor_args['predictor'] = make_prefetch_predictor(preprocess_workers, prefetch_batches)
    digest = hashlib.sha256()
    with weights.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    version = 'sha256:' + digest.hexdigest()
    commit = subprocess.run(['git', '-C', str(Path(__file__).resolve().parents[2]),
                             'rev-parse', 'HEAD'], capture_output=True, text=True)
    commit_id = commit.stdout.strip() if commit.returncode == 0 else 'unknown'
    report = {'weights': str(weights), 'model_version': version, 'model_type': 'yolo26',
              'label_schema': 'pvb_category_22', 'batch': batch, 'device': device,
              'imgsz': imgsz, 'io_workers': workers, 'confidence': 0.2,
              'preprocess_workers': preprocess_workers, 'prefetch_batches': prefetch_batches,
              'frames_policy': 'Match legacy: omit images with no detections >= 0.2.',
              'counts': {}}
    with tempfile.TemporaryDirectory(prefix='.yolo-staging-', dir=output) as temporary:
        staging = Path(temporary)
        for camera in CAMERAS11:
            begin = time.perf_counter()
            items = cameras[camera]['images']
            mapping = {str(Path(item['local']).absolute()): item['filename'] for item in items}
            if len(mapping) != len(items):
                raise ValueError(f'Duplicate image input for {camera}')
            mask = load_mask(cameras[camera].get('mask'))
            frames = []
            inferred = set()
            timer = StageTimes()
            model_times = {'preprocess': 0.0, 'inference': 0.0, 'postprocess': 0.0}
            format_seconds = 0.0
            loader = ParallelImages(list(mapping), batch, workers, timer) if mapping else None
            stream = None
            try:
                if loader is not None:
                    stream = model.predict(source=loader, stream=True, device=device,
                                           batch=batch, imgsz=imgsz, conf=0.2,
                                           save=False, save_txt=False, verbose=False, **predictor_args)
                    for result in stream:
                        for key in model_times:
                            model_times[key] += (result.speed.get(key, 0.0) or 0.0) / 1000
                        format_started = time.perf_counter()
                        local = str(Path(result.path).absolute())
                        if local not in mapping or local in inferred:
                            raise ValueError(f'Unexpected or duplicate inferred image: {local}')
                        inferred.add(local)
                        detections = [{'label': CATEGORIES22[int(row[5])], 'score2d': row[4],
                                       'bbox2d': row[:4]} for row in result.boxes.data.tolist()]
                        if detections:
                            frames.append({'filename': mapping[local], 'detections': detections,
                                           'image_height': result.orig_shape[0],
                                           'image_width': result.orig_shape[1]})
                        format_seconds += time.perf_counter() - format_started
                        if len(inferred) % 100 == 0:
                            print(f'{camera}: inferred {len(inferred)}/{len(mapping)}', flush=True)
            finally:
                if stream is not None:
                    stream.close()
                if loader is not None:
                    loader.close()
            if len(inferred) != len(mapping):
                raise ValueError(f'Missing inference results for {camera}')
            data = build_camera_result(camera, frames, model_version=version, ego_mask=mask,
                                       score_threshold=0.2, local_filename_root=local_filename_root)
            data['info']['commit_id'] = commit_id
            data['info']['implementation_version'] = 'yolo-replacement-v2-prefetch'
            with (staging / (camera + '#object.pkl')).open('wb') as handle:
                pickle.dump(data, handle, protocol=4)
            report['counts'][camera] = {
                'images': len(inferred), 'frames': len(data['frames']),
                'objects': sum(len(f['objects']) for f in data['frames']),
                'ego_objects': sum(len(f['ego_objects']) for f in data['frames']),
                'ego_mask': cameras[camera].get('mask'),
                'elapsed_seconds': time.perf_counter() - begin,
                'model_stage_seconds': model_times,
                'format_detections_seconds': format_seconds,
                'input_worker_times': dict(timer.values),
                'cpu_preprocess': getattr(model.predictor, 'cpu_preprocess_stats', {}) if loader else {},
            }
            print(camera, json.dumps(report['counts'][camera]), flush=True)
        report['elapsed_seconds'] = time.perf_counter() - started
        (staging / 'yolo_operator_report.json').write_text(json.dumps(report, indent=2))
        # Publish only after all cameras complete; hard links prevent overwriting existing files.
        published = []
        try:
            for path in sorted(staging.iterdir()):
                destination = output / path.name
                os.link(path, destination)
                published.append(destination)
        except BaseException:
            for path in published:
                path.unlink()
            raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', default='rtmdet_11v_category', choices=['rtmdet_11v_category'])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--origin_path', type=Path, help='Mounted parsed-data directory')
    source.add_argument('--input-spec', type=Path, help='Spec from the production operator bridge')
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument('--case_path', type=Path, help='Local case; output is case_path/gt_labels')
    destination.add_argument('--output-dir', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--device', default='0')
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--imgsz', type=int, default=1280)
    parser.add_argument('--io-workers', type=int, default=4)
    parser.add_argument('--preprocess-workers', type=int, default=4,
                        help='Background LetterBox workers; 0 restores sequential preprocessing')
    parser.add_argument('--prefetch-batches', type=int, default=2,
                        help='Bounded CPU prepared-batch queue, 1..4')
    parser.add_argument('--operator-root', type=Path, default=Path(DEFAULT_OPERATOR))
    parser.add_argument('--max-images-per-camera', type=int, help='Local smoke test only')
    args = parser.parse_args()
    if not 1 <= args.io_workers <= 32 or args.batch < 1 or args.imgsz < 1:
        parser.error('workers must be 1..32 and batch/imgsz must be positive')
    if not 0 <= args.preprocess_workers <= 16 or not 1 <= args.prefetch_batches <= 4:
        parser.error('preprocess-workers must be 0..16 and prefetch-batches must be 1..4')
    if args.max_images_per_camera is not None and (args.max_images_per_camera < 1 or args.input_spec):
        parser.error('max-images-per-camera requires local input and a positive value')
    spec = json.loads(args.input_spec.read_text()) if args.input_spec else local_spec(
        args.origin_path, args.operator_root, args.max_images_per_camera)
    output = args.output_dir if args.output_dir else args.case_path / 'gt_labels'
    # The offline CLI must finish NMS for every image, even on a busy GPU.
    # Ultralytics otherwise returns empty detections for the rest of a slow batch.
    nms.non_max_suppression = partial(nms.non_max_suppression, max_time_img=float('inf'))
    print(json.dumps(run_spec(spec, args.weights, output, args.device, args.batch,
                             args.imgsz, args.io_workers, args.preprocess_workers,
                             args.prefetch_batches), indent=2), flush=True)


if __name__ == '__main__':
    main()
