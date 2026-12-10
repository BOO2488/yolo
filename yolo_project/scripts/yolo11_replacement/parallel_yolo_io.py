"""Bounded, ordered image prefetch and asynchronous CPU prediction outputs."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from time import perf_counter

import cv2
from ultralytics.data.loaders import LoadImagesAndVideos, SourceTypes, imread


class StageTimes:
    def __init__(self):
        self.values = {}
        self.lock = Lock()

    def record(self, name, started):
        elapsed = perf_counter() - started
        with self.lock:
            self.values[name] = self.values.get(name, 0.0) + elapsed


class ParallelImages(LoadImagesAndVideos):
    def __init__(self, source, batch, workers, timings):
        super().__init__(source, batch=batch)
        if any(self.video_flag):
            raise ValueError('Parallel I/O supports still images only')
        self.source_type = SourceTypes()
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='yolo-read')
        self.pending = deque()
        self.capacity = max(2 * batch, 2 * workers)
        self.submitted = 0
        self.timings = timings

    def _read(self, path):
        started = perf_counter()
        try:
            image = imread(path, flags=self.cv2_flag)
            if image is None:
                raise OSError(f'Cannot decode image: {path}')
            return image
        finally:
            self.timings.record('read_decode_worker_seconds', started)

    def _fill(self):
        while len(self.pending) < self.capacity and self.submitted < self.nf:
            path = self.files[self.submitted]
            self.pending.append((path, self.pool.submit(self._read, path)))
            self.submitted += 1

    def __iter__(self):
        self.count = 0
        self._fill()
        return self

    def __next__(self):
        if not self.pending:
            raise StopIteration
        paths, images, info = [], [], []
        while self.pending and len(images) < self.bs:
            path, future = self.pending.popleft()
            images.append(future.result())
            paths.append(path)
            self.count += 1
            info.append(f'image {self.count}/{self.nf} {path}: ')
            self._fill()
        return paths, images, info

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.pending.clear()


def _save(result, directory, line_width, timings):
    if result.boxes is not None and result.boxes.data.device.type != 'cpu':
        raise ValueError('Output workers require CPU detection results')
    name = Path(result.path)
    started = perf_counter()
    plotted = result.plot(line_width=line_width, boxes=True, conf=True, labels=True)
    timings.record('plot_worker_seconds', started)
    started = perf_counter()
    result.save_txt(directory / 'labels' / (name.stem + '.txt'), save_conf=True)
    timings.record('label_worker_seconds', started)
    started = perf_counter()
    if not cv2.imwrite(str(directory / (name.stem + '.jpg')), plotted):
        raise OSError(f'Cannot write prediction image: {name}')
    timings.record('encode_write_worker_seconds', started)


def predict_parallel(model, source, directory, workers, stats, **kwargs):
    """Yield in source order; propagate worker failures and flush before completion."""
    directory = Path(directory)
    (directory / 'labels').mkdir(parents=True, exist_ok=True)
    timings = StageTimes()
    loader = ParallelImages(source, kwargs['batch'], workers, timings)
    stream = None
    try:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='yolo-write') as pool:
            pending = deque()
            stream = model.predict(source=loader, stream=True, save=False, save_txt=False,
                                   verbose=False, **kwargs)
            for result in stream:
                result.save_dir = str(directory)
                if len(pending) >= 2 * workers:
                    pending.popleft().result()
                pending.append(pool.submit(_save, result, directory, kwargs['line_width'], timings))
                yield result
            for future in pending:
                future.result()
    finally:
        if stream is not None:
            stream.close()
        loader.close()
        stats.update(timings.values)
        stats['timing_note'] = 'Summed worker times overlap with inference and each other; not wall-time components.'
