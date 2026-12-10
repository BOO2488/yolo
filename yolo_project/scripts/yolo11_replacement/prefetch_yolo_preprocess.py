"""Prepare bounded CPU image batches ahead of the current GPU inference."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.models.yolo.detect.predict import DetectionPredictor


def pack_images(images, imgsz, auto, stride, pool):
    """Exactly mirror BasePredictor.pre_transform/preprocess's CPU operations."""
    same_shapes = len({image.shape for image in images}) == 1
    letterbox = LetterBox(imgsz, auto=same_shapes and auto, stride=stride)
    resized = list(pool.map(lambda image: letterbox(image=image), images))
    array = np.stack(resized)
    if array.shape[-1] == 3:
        array = array[..., ::-1]
    return np.ascontiguousarray(array.transpose((0, 3, 1, 2)))


class PreparedImages(list):
    def __init__(self, images, packed):
        super().__init__(images)
        self.packed = packed


class PrefetchBatches:
    """One ordered producer, parallel resize, and a bounded queue of prepared batches."""
    def __init__(self, source, imgsz, auto, stride, workers=4, prefetch=2):
        self.source = source
        self.imgsz, self.auto, self.stride = imgsz, auto, stride
        self.prefetch = prefetch
        self.producer = ThreadPoolExecutor(max_workers=1, thread_name_prefix='yolo-prepare')
        self.resize_pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='yolo-resize')
        self.pending = deque()
        self.started = False
        self.ended = False
        self.closed = False
        self.stats = {'cpu_prepare_background_seconds': 0.0, 'prefetch_wait_seconds': 0.0,
                      'prepared_batches': 0, 'prefetch_batches': prefetch,
                      'preprocess_workers': workers}

    def __getattr__(self, name):
        return getattr(self.source, name)

    def __len__(self):
        return len(self.source)

    def _prepare_next(self):
        if self.ended:
            return None
        try:
            paths, images, info = next(self.iterator)
        except StopIteration:
            self.ended = True
            return None
        started = perf_counter()
        packed = pack_images(images, self.imgsz, self.auto, self.stride, self.resize_pool)
        self.stats['cpu_prepare_background_seconds'] += perf_counter() - started
        self.stats['prepared_batches'] += 1
        return paths, PreparedImages(images, packed), info

    def __iter__(self):
        if not self.started:
            self.started = True
            self.iterator = iter(self.source)
            for _ in range(self.prefetch):
                self.pending.append(self.producer.submit(self._prepare_next))
        return self

    def __next__(self):
        if not self.pending or self.closed:
            raise StopIteration
        started = perf_counter()
        try:
            batch = self.pending.popleft().result()
        finally:
            self.stats['prefetch_wait_seconds'] += perf_counter() - started
        if batch is None:
            raise StopIteration
        self.pending.append(self.producer.submit(self._prepare_next))
        return batch

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.producer.shutdown(wait=True, cancel_futures=True)
        self.resize_pool.shutdown(wait=True, cancel_futures=True)
        self.pending.clear()


class PrefetchDetectionPredictor(DetectionPredictor):
    preprocess_workers = 4
    prefetch_batches = 2

    def setup_source(self, source, *args, **kwargs):
        super().setup_source(source, *args, **kwargs)
        if self.dataset.mode != 'image' or self.source_type.tensor:
            raise ValueError('CPU preprocessing prefetch supports still-image detection only')
        auto = self.args.rect and (
            getattr(self.model, 'pt', getattr(self.model, 'format', None) == 'pt')
            or (getattr(self.model, 'dynamic', False) and not getattr(self.model, 'imx', getattr(self.model, 'format', None) == 'imx')))
        self.dataset = PrefetchBatches(self.dataset, self.imgsz, auto, self.model.stride,
                                       self.preprocess_workers, self.prefetch_batches)

    def preprocess(self, images):
        if not isinstance(images, PreparedImages):
            return super().preprocess(images)
        tensor = torch.from_numpy(images.packed).to(self.device)
        tensor = tensor.half() if self.model.fp16 else tensor.float()
        tensor /= 255
        return tensor

    def stream_inference(self, *args, **kwargs):
        try:
            yield from super().stream_inference(*args, **kwargs)
        finally:
            dataset = getattr(self, 'dataset', None)
            if isinstance(dataset, PrefetchBatches):
                dataset.close()
                self.cpu_preprocess_stats = dict(dataset.stats)


def make_prefetch_predictor(workers=4, prefetch=2):
    return type('ConfiguredPrefetchPredictor', (PrefetchDetectionPredictor,),
                {'preprocess_workers': workers, 'prefetch_batches': prefetch})
