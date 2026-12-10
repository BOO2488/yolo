"""CPU-only writer for the 11-camera PVB detection pickle contract.

This module formats *actual model detections*. It does not run a model, infer
business subclasses from COCO classes, or assign camera tracking IDs. Detection
boxes must already be restored to the original camera-image pixel coordinates.
Only the Python standard library is required; a NumPy mask is optional.
"""

from __future__ import annotations

import math
import numbers
import os
import pickle
import re
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


MODEL_TYPE = "yolo26"
LABEL_SCHEMA = "pvb_category_22"
LABEL_SCHEMA_VERSION = 1

CATEGORIES22 = (
    "PEDESTRIAN_NORMAL", "VEHICLE_MULTI_STAGE", "VEHICLE_BUS", "VEHICLE_POLICE",
    "VEHICLE_SPECIAL", "VEHICLE_SUV", "VEHICLE_TRIKE", "VEHICLE_FIRE_TRUCK",
    "CYCLIST_BICYCLE", "BICYCLE", "ANIMAL", "VEHICLE_RUBBISH", "CYCLIST_MOTOR",
    "MOTOR", "VEHICLE_TRUCK", "PEDESTRIAN_TRAFFIC_POLICE", "VEHICLE_PICKUP",
    "CYCLIST_OTHERS", "VEHICLE_TRAILER", "VEHICLE_CAR", "VEHICLE_AMBULANCE",
    "VEHICLE_TRUCK_SMALL",
)

CAMERAS11 = (
    "center_camera_fov120", "center_camera_fov30", "left_front_camera",
    "left_rear_camera", "right_front_camera", "right_rear_camera", "rear_camera",
    "front_camera_fov195", "left_camera_fov195", "right_camera_fov195",
    "rear_camera_fov195",
)


class ContractError(ValueError):
    """An input cannot represent a valid PVB camera detection result."""


def _exact_decimal(value: Any, name: str) -> Decimal:
    """Accept exact textual/integer timestamps; floating timestamps lose precision."""
    if isinstance(value, bool) or isinstance(value, numbers.Real) and not isinstance(value, numbers.Integral):
        raise ContractError(f"{name} must be an integer, Decimal, or exact string; floats are not allowed")
    if not isinstance(value, (str, Decimal, numbers.Integral)):
        raise ContractError(f"{name} must be an integer, Decimal, or exact string")
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except (ValueError, ArithmeticError) as exc:
        raise ContractError(f"invalid {name}: {value!r}") from exc
    if not result.is_finite() or result < 0:
        raise ContractError(f"{name} must be finite and nonnegative")
    return result


def timestamp_ns_to_us(timestamp_ns: Any) -> Decimal:
    """Convert integer nanoseconds to Decimal microseconds without Decimal rounding.

    Decimal arithmetic honors the process-wide precision context. Constructing
    the Decimal tuple directly also preserves timestamps under a low context.
    """
    value = _exact_decimal(timestamp_ns, "timestamp_ns")
    if value != value.to_integral_value():
        raise ContractError("timestamp_ns must be an integer number of nanoseconds")
    sign, digits, exponent = value.as_tuple()
    return Decimal((sign, digits, exponent - 3))


def timestamp_us_from_filename(filename: str) -> Decimal:
    """Read the legacy 19-digit nanosecond image basename, then return microseconds."""
    basename = filename.rsplit("/", 1)[-1]
    match = re.fullmatch(r"(\d{19})\.(jpg|jpeg|png)", basename, flags=re.IGNORECASE)
    if match is None:
        raise ContractError("filename must contain a 19-digit nanosecond image basename or supply timestamp_ns/timestamp_us")
    return timestamp_ns_to_us(match.group(1))


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (numbers.Real, Decimal)):
        raise ContractError(f"{name} must be a finite numeric value")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise ContractError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ContractError(f"{name} must be finite")
    return result


def _dimension(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value <= 0:
        raise ContractError(f"{name} must be a positive integer")
    return int(value)


def _mask_number(value: Any) -> float:
    # Masks commonly use Python bool or NumPy bool scalars. They are pixels,
    # while bool detection coordinates/scores remain invalid numeric inputs.
    if isinstance(value, bool) or getattr(getattr(value, "dtype", None), "kind", None) == "b":
        return float(value)
    return _finite_number(value, "ego_mask value")


def validate_bbox_xyxy(bbox: Sequence[Any]) -> list[float]:
    """Validate finite pixel xyxy coordinates with positive area.

    Partial boxes outside the image remain permitted, as in the legacy writer;
    this function never silently clips a predicted complete-object box.
    """
    try:
        values = list(bbox)
    except TypeError as exc:
        raise ContractError("bbox2d must contain four pixel xyxy coordinates") from exc
    if len(values) != 4:
        raise ContractError("bbox2d must contain four pixel xyxy coordinates")
    result = [_finite_number(value, f"bbox2d[{index}]") for index, value in enumerate(values)]
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ContractError("bbox2d must have x2 > x1 and y2 > y1")
    return result


def is_invalid_upper_edge_bbox(bbox: Sequence[Any], image_height: int, image_width: int) -> bool:
    """Legacy util.py:113-119: suppress thin/small boxes on the upper image edge."""
    box = validate_bbox_xyxy(bbox)
    height = max(box[3] - box[1], 0.1)
    width = max(box[2] - box[0], 0.1)
    return box[1] < 3 and width / height > 3 and width * height < 0.1 * image_height * image_width


def _mask_shape(mask: Any) -> tuple[int, int]:
    # NumPy is not imported: the optional array path only uses its public shape/sum APIs.
    if hasattr(mask, "shape"):
        if len(mask.shape) != 2:
            raise ContractError("ego_mask must be a two-dimensional mask")
        height, width = mask.shape
    else:
        try:
            height = len(mask)
            width = len(mask[0]) if height else 0
            if any(len(row) != width for row in mask):
                raise ContractError("ego_mask rows must have equal width")
        except (TypeError, IndexError) as exc:
            raise ContractError("ego_mask must be a two-dimensional mask") from exc
    return _dimension(height, "ego_mask height"), _dimension(width, "ego_mask width")


def is_in_ego_mask(mask: Any, bbox: Sequence[Any], *, threshold: float = 0.25, width_threshold: float = 0.8) -> bool:
    """Equivalent to legacy is_in_ego_mask for valid rectangular masks/boxes.

    The mask uses its original numeric pixel values (normally 0/1). Thresholds
    are strict > comparisons; a hit also requires a box within 10 pixels of an
    image boundary. Lists use a standard-library loop. NumPy arrays, if supplied,
    use vectorized sums without importing NumPy or requiring it for the writer.
    """
    box = validate_bbox_xyxy(bbox)
    height, width = _mask_shape(mask)
    area = (box[2] - box[0]) * (box[3] - box[1])
    if area < 1e-6:
        return True
    x0, x1 = max(0, int(box[0])), min(width, int(box[2]))
    y0, y1 = max(0, int(box[1])), min(height, int(box[3]))
    if x1 <= x0 or y1 <= y0:
        return False
    boundary = (
        abs(box[0]) < 10 or abs(box[2] - width) < 10
        or abs(box[1]) < 10 or abs(box[3] - height) < 10
    )
    if not boundary:
        return False

    if hasattr(mask, "shape") and hasattr(mask, "sum"):
        region = mask[y0:y1, x0:x1]
        minimum = _mask_number(region.min())
        maximum = _mask_number(region.max())
        if minimum < 0 or maximum < 0:
            raise ContractError("ego_mask values must be nonnegative")
        mask_area = _finite_number(region.sum(), "ego_mask sum")
        column_sums = region.sum(axis=0)
        mask_width = sum(bool(value > 0) for value in column_sums)
    else:
        column_sums = [0.0] * (x1 - x0)
        mask_area = 0.0
        for row in mask[y0:y1]:
            for column, value in enumerate(row[x0:x1]):
                pixel = _mask_number(value)
                if pixel < 0:
                    raise ContractError("ego_mask values must be nonnegative")
                column_sums[column] += pixel
                mask_area += pixel
        mask_width = sum(value > 0 for value in column_sums)
    return mask_area / area > threshold and mask_width / (box[2] - box[0]) > width_threshold


def build_frame(
    filename: str,
    detections: Iterable[Mapping[str, Any]],
    *,
    image_width: int,
    image_height: int,
    camera_name: str,
    timestamp_ns: Any = None,
    timestamp_us: Any = None,
    ego_mask: Any = None,
    score_threshold: float = 0.2,
    local_filename_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Format one successfully inferred image; an empty iterable remains an empty frame.

    Detection mappings require exactly the semantic fields label, score2d and
    bbox2d. Labels are exact business strings; COCO aliases are never guessed.
    A failed image read must be reported by the caller, not passed as empty data.
    """
    if camera_name not in CAMERAS11:
        raise ContractError(f"unknown camera: {camera_name!r}")
    if not isinstance(filename, str) or "\n" in filename or "\r" in filename:
        raise ContractError("filename must be a valid image path")
    if not filename.startswith("s3://"):
        if local_filename_root is None:
            raise ContractError("filename must be the original s3:// image path")
        root = Path(os.path.abspath(local_filename_root))
        path = Path(filename)
        if not path.is_absolute() or not Path(os.path.abspath(path)).is_relative_to(root) or not path.is_file():
            raise ContractError("local filename must exist inside the explicit input root")
    if camera_name not in filename.split("/"):
        raise ContractError(f"filename must belong to camera {camera_name!r}")
    width = _dimension(image_width, "image_width")
    height = _dimension(image_height, "image_height")
    score_threshold = _finite_number(score_threshold, "score_threshold")
    if not 0 <= score_threshold <= 1:
        raise ContractError("score_threshold must be in [0, 1]")
    if timestamp_ns is not None and timestamp_us is not None:
        raise ContractError("supply only one of timestamp_ns and timestamp_us")
    timestamp = (
        timestamp_ns_to_us(timestamp_ns) if timestamp_ns is not None
        else _exact_decimal(timestamp_us, "timestamp_us") if timestamp_us is not None
        else timestamp_us_from_filename(filename)
    )
    if ego_mask is not None and _mask_shape(ego_mask) != (height, width):
        raise ContractError("ego_mask dimensions must match the original image")
    frame: dict[str, Any] = {
        "filename": filename, "timestamp": timestamp, "objects": [], "ego_objects": [],
    }
    for detection in detections:
        if not isinstance(detection, Mapping):
            raise ContractError("each detection must be a mapping")
        missing = {"label", "score2d", "bbox2d"} - detection.keys()
        if missing:
            raise ContractError(f"detection is missing fields: {sorted(missing)}")
        label = detection["label"]
        if not isinstance(label, str) or label not in CATEGORIES22:
            raise ContractError(f"unknown business label: {label!r}")
        score = _finite_number(detection["score2d"], "score2d")
        if not 0 <= score <= 1:
            raise ContractError("score2d must be in [0, 1]")
        box = validate_bbox_xyxy(detection["bbox2d"])
        # Validate low-confidence predictions too: invalid model output is never concealed.
        if score < score_threshold or is_invalid_upper_edge_bbox(box, height, width):
            continue
        obj = {
            "id": None, "label": label, "conf": None, "vel": None,
            "bbox2d": box, "score2d": score, "bbox3d": None, "score3d": None,
        }
        ego_threshold = 0.75 if camera_name == "center_camera_fov120" else 0.25
        target = "ego_objects" if ego_mask is not None and is_in_ego_mask(ego_mask, box, threshold=ego_threshold) else "objects"
        frame[target].append(obj)
    return frame


def build_camera_result(
    camera_name: str,
    frame_inputs: Iterable[Mapping[str, Any]],
    *,
    model_version: str,
    release_time: str | None = None,
    ego_mask: Any = None,
    score_threshold: float = 0.2,
    local_filename_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Build one camera result from per-image inputs, sorted by exact timestamp.

    Each input supplies filename, detections, image_width and image_height;
    optional timestamp_ns/timestamp_us and ego_mask override that frame's values.
    A duplicate image or timestamp is an error rather than a silent overwrite.
    """
    if camera_name not in CAMERAS11:
        raise ContractError(f"unknown camera: {camera_name!r}")
    if not isinstance(model_version, str) or not model_version.strip():
        raise ContractError("model_version must identify the actual checkpoint/release")
    frames = []
    filenames: set[str] = set()
    timestamps: set[Decimal] = set()
    for item in frame_inputs:
        if not isinstance(item, Mapping):
            raise ContractError("each frame input must be a mapping")
        missing = {"filename", "detections", "image_width", "image_height"} - item.keys()
        if missing:
            raise ContractError(f"frame input is missing fields: {sorted(missing)}")
        frame = build_frame(
            item["filename"], item["detections"], image_width=item["image_width"],
            image_height=item["image_height"], camera_name=camera_name,
            timestamp_ns=item.get("timestamp_ns"), timestamp_us=item.get("timestamp_us"),
            ego_mask=item.get("ego_mask", ego_mask), score_threshold=score_threshold,
            local_filename_root=local_filename_root,
        )
        if frame["filename"] in filenames or frame["timestamp"] in timestamps:
            raise ContractError("duplicate filename or timestamp in camera result")
        filenames.add(frame["filename"])
        timestamps.add(frame["timestamp"])
        frames.append(frame)
    frames.sort(key=lambda frame: frame["timestamp"])
    return {
        "info": {
            "model_type": MODEL_TYPE, "model_version": model_version,
            "label_schema": LABEL_SCHEMA, "label_schema_version": LABEL_SCHEMA_VERSION,
            "release_time": release_time or datetime.now(timezone.utc).isoformat(),
            "sensor_type": "camera", "camera_name": camera_name,
            "bbox2d_format": "xyxy", "timestamp_unit": "us",
            **({"filename_scheme": "absolute_local"} if local_filename_root is not None else {}),
        },
        "frames": frames,
    }


def write_camera_pkl(
    output_dir: str | os.PathLike[str], camera_name: str,
    frame_inputs: Iterable[Mapping[str, Any]], *, model_version: str,
    release_time: str | None = None, ego_mask: Any = None,
    score_threshold: float = 0.2, overwrite: bool = False,
) -> Path:
    """Write a standard <camera>#object.pkl; explicit overwrite guards existing results.

    Validation completes before touching the output. The file is serialized with
    protocol 4 for compatibility with the existing Python-based pipeline.
    """
    result = build_camera_result(
        camera_name, frame_inputs, model_version=model_version,
        release_time=release_time, ego_mask=ego_mask, score_threshold=score_threshold,
    )
    destination = Path(output_dir) / f"{camera_name}#object.pkl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if overwrite else "xb"
    with destination.open(mode) as handle:
        pickle.dump(result, handle, protocol=4)
    return destination

