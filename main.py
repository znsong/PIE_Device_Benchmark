"""Prepare PIE RGB windows and train/evaluate classification backends.

The Device backend requires externally supplied state maps. Device state
generation and frontend-inclusive timing are outside this code release.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import subprocess
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

from models import DISPLAY_NAMES, MODEL_NAMES, R3D18, build_model, parameter_count, total_parameter_count

ROOT = Path(__file__).resolve().parent
ANNOTATION_URLS = {
    "annotations.zip": "https://raw.githubusercontent.com/aras62/PIE/master/annotations/annotations.zip",
    "annotations_attributes.zip": "https://raw.githubusercontent.com/aras62/PIE/master/annotations/annotations_attributes.zip",
    "annotations_vehicle.zip": "https://raw.githubusercontent.com/aras62/PIE/master/annotations/annotations_vehicle.zip",
}
VIDEO_URL = "https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips/"


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg["_root"] = str(config_path.parent)
    cfg["_config_path"] = str(config_path)
    return cfg


def cfg_path(cfg: dict[str, Any], section: str, key: str) -> Path:
    value = Path(str(cfg[section][key])).expanduser()
    if value.is_absolute():
        return value.resolve()
    return (Path(cfg["_root"]) / value).resolve()


def clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean_json(value), indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: Sequence[str] | None = None) -> None:
    rows = list(rows)
    if fields is None:
        fields = sorted({key for row in rows for key in row})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows([{k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()} for row in rows])


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def download_file(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size > 0:
        print(f"exists: {target}")
        return
    temporary = target.with_suffix(target.suffix + ".part")
    print(f"download: {url}")
    urllib.request.urlretrieve(url, temporary)
    temporary.replace(target)


def extract_annotations(raw_root: Path, download_root: Path) -> None:
    for archive_name in ANNOTATION_URLS:
        archive = download_root / archive_name
        if not archive.is_file():
            raise FileNotFoundError(archive)
        with zipfile.ZipFile(archive) as handle:
            for member in handle.infolist():
                destination = (raw_root / member.filename).resolve()
                if not destination.is_relative_to(raw_root.resolve()):
                    raise ValueError(f"Unsafe archive entry: {member.filename}")
            handle.extractall(raw_root)
    print(f"annotations extracted to {raw_root}")


def cmd_download(args: argparse.Namespace, cfg: dict[str, Any]) -> None:
    raw_root = cfg_path(cfg, "paths", "raw_root")
    raw_root.mkdir(parents=True, exist_ok=True)
    if args.part in ("annotations", "all"):
        download_root = ROOT / "downloads" / "pie_annotations"
        for name, url in ANNOTATION_URLS.items():
            download_file(url, download_root / name)
        extract_annotations(raw_root, download_root)
    if args.part in ("videos", "all"):
        command = [
            "wget", "-N", "--recursive", "--no-parent", "-nH", "--cut-dirs=1",
            "-R", "index.html*", VIDEO_URL,
        ]
        print("video command:")
        print(" ".join(command))
        print(f"working directory: {raw_root}")
        if args.execute:
            if shutil.which("wget") is None:
                raise RuntimeError("wget is not installed; run the printed command after installing wget")
            subprocess.run(command, cwd=raw_root, check=True)


def annotation_paths(raw_root: Path) -> tuple[Path, Path]:
    spatial = raw_root / "annotations"
    attributes = raw_root / "annotations_attributes"
    if not spatial.is_dir() or not attributes.is_dir():
        raise FileNotFoundError(
            f"PIE annotations not found below {raw_root}. Run: python main.py download --part annotations"
        )
    return spatial, attributes


def parse_attributes(path: Path) -> dict[str, dict[str, str]]:
    root = ET.parse(path).getroot()
    return {str(node.attrib["id"]): dict(node.attrib) for node in root.findall("./pedestrian")}


def box_attribute(box: ET.Element, name: str) -> str | None:
    node = box.find(f'./attribute[@name="{name}"]')
    return node.text if node is not None else None


def parse_pedestrian_tracks(path: Path) -> list[dict[str, Any]]:
    root = ET.parse(path).getroot()
    tracks: list[dict[str, Any]] = []
    for track in root.findall("./track"):
        if track.attrib.get("label") != "pedestrian":
            continue
        frames, boxes = [], []
        ped_id = None
        for box in track.findall("./box"):
            if int(box.attrib.get("outside", "0")) == 1:
                continue
            ped_id = ped_id or box_attribute(box, "id")
            frames.append(int(box.attrib["frame"]))
            boxes.append([
                float(box.attrib["xtl"]), float(box.attrib["ytl"]),
                float(box.attrib["xbr"]), float(box.attrib["ybr"]),
            ])
        if ped_id and frames:
            tracks.append({"ped_id": ped_id, "frames": frames, "boxes": boxes})
    return tracks


def square_context_box(boxes: Sequence[Sequence[float]], ratio: float) -> list[int]:
    values = np.asarray(boxes, dtype=np.float32)
    x1, y1 = values[:, 0].min(), values[:, 1].min()
    x2, y2 = values[:, 2].max(), values[:, 3].max()
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(x2 - x1, y2 - y1) * float(ratio)
    side = max(side, 16.0)
    return [
        int(math.floor(cx - side / 2.0)), int(math.floor(cy - side / 2.0)),
        int(math.ceil(cx + side / 2.0)), int(math.ceil(cy + side / 2.0)),
    ]


def split_for_set(set_id: str, cfg: dict[str, Any]) -> str:
    data = cfg["data"]
    if set_id in data["train_sets"]:
        return "train"
    if set_id in data["validation_sets"]:
        return "validation"
    if set_id in data["test_sets"]:
        return "test"
    raise ValueError(f"set is not assigned to a split: {set_id}")


def build_manifest(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_root = cfg_path(cfg, "paths", "raw_root")
    spatial_root, attribute_root = annotation_paths(raw_root)
    obs = int(cfg["data"]["observation_frames"])
    tte_min, tte_max = map(int, cfg["data"]["time_to_event_frames"])
    stride = max(1, int((1.0 - float(cfg["data"]["overlap"])) * obs))
    ratio = float(cfg["data"]["crop_enlarge_ratio"])
    rows: list[dict[str, Any]] = []
    skipped = Counter()
    raw_track_counts = Counter()
    eligible_track_counts = Counter()
    assigned_sets = list(cfg["data"]["train_sets"]) + list(cfg["data"]["validation_sets"]) + list(cfg["data"]["test_sets"])
    for set_id in assigned_sets:
        split = split_for_set(set_id, cfg)
        for annotation_file in sorted((spatial_root / set_id).glob("*_annt.xml")):
            video_id = annotation_file.stem.replace("_annt", "")
            attr_file = attribute_root / set_id / f"{video_id}_attributes.xml"
            if not attr_file.is_file():
                skipped["missing_attributes"] += 1
                continue
            attrs = parse_attributes(attr_file)
            for track in parse_pedestrian_tracks(annotation_file):
                ped_id = str(track["ped_id"])
                if ped_id not in attrs:
                    skipped["missing_ped_attributes"] += 1
                    continue
                raw_track_counts[split] += 1
                attr = attrs[ped_id]
                try:
                    event_frame = int(attr["crossing_point"])
                    crossing = int(attr["crossing"])
                except (KeyError, ValueError):
                    skipped["invalid_event_attributes"] += 1
                    continue
                if event_frame not in track["frames"]:
                    skipped["event_not_in_track"] += 1
                    continue
                event_index = track["frames"].index(event_frame)
                frames = track["frames"][: event_index + 1]
                boxes = track["boxes"][: event_index + 1]
                start_min = len(frames) - obs - tte_max
                start_max = len(frames) - obs - tte_min
                if start_min < 0 or start_max < start_min:
                    skipped["track_too_short"] += 1
                    continue
                eligible_track_counts[split] += 1
                label = int(crossing > 0)
                for start in range(start_min, start_max + 1, stride):
                    frame_window = frames[start : start + obs]
                    box_window = boxes[start : start + obs]
                    if len(frame_window) != obs or len(set(frame_window)) != obs:
                        skipped["invalid_window"] += 1
                        continue
                    tte = len(frames) - (start + obs)
                    sample_id = f"{split}_{set_id}_{video_id}_{ped_id}_f{frame_window[0]:05d}_tte{tte:02d}"
                    rows.append({
                        "sample_id": sample_id,
                        "split": split,
                        "set_id": set_id,
                        "video_id": video_id,
                        "ped_id": ped_id,
                        "label": label,
                        "class_name": "crossing" if label else "not_crossing",
                        "tte_frames": tte,
                        "frame_ids": json.dumps(frame_window),
                        "boxes": json.dumps(box_window),
                        "crop_box": json.dumps(square_context_box(box_window, ratio)),
                        "relative_video_path": f"PIE_clips/{set_id}/{video_id}.mp4",
                        "cache_path": f"{split}/{sample_id}.npz",
                    })
    rows.sort(key=lambda row: (row["split"], row["set_id"], row["video_id"], row["ped_id"], row["sample_id"]))
    report: dict[str, Any] = {
        "observation_frames": obs,
        "time_to_event_frames": [tte_min, tte_max],
        "overlap": cfg["data"]["overlap"],
        "stride": stride,
        "set_split": {
            "train": cfg["data"]["train_sets"],
            "validation": cfg["data"]["validation_sets"],
            "test": cfg["data"]["test_sets"],
        },
        "samples": dict(Counter(row["split"] for row in rows)),
        "raw_tracks": dict(raw_track_counts),
        "eligible_tracks": dict(eligible_track_counts),
        "class_counts": {
            split: dict(Counter(row["class_name"] for row in rows if row["split"] == split))
            for split in ("train", "validation", "test")
        },
        "skipped": dict(skipped),
    }
    return rows, report


def cmd_manifest(_: argparse.Namespace, cfg: dict[str, Any]) -> None:
    rows, report = build_manifest(cfg)
    manifest = cfg_path(cfg, "paths", "manifest")
    write_csv(manifest, rows)
    write_json(manifest.parent / "manifest_report.json", report)
    print(json.dumps(report, indent=2))
    print(f"manifest: {manifest}")


def crop_with_padding(frame: np.ndarray, box: Sequence[int], output_size: int) -> np.ndarray:
    x1, y1, x2, y2 = map(int, box)
    height, width = frame.shape[:2]
    left, top = max(0, -x1), max(0, -y1)
    right, bottom = max(0, x2 - width), max(0, y2 - height)
    if left or top or right or bottom:
        frame = cv2.copyMakeBorder(frame, top, bottom, left, right, cv2.BORDER_REPLICATE)
        x1, x2 = x1 + left, x2 + left
        y1, y2 = y1 + top, y2 + top
    crop = frame[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
    if crop.size == 0:
        raise RuntimeError(f"empty crop: {box} for frame shape {frame.shape}")
    return cv2.resize(crop, (output_size, output_size), interpolation=cv2.INTER_AREA)


def save_npz_atomic(path: Path, frames: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, frames=frames)
    temporary.replace(path)


def cache_video_rows(video_rows: Sequence[dict[str, str]], cfg: dict[str, Any]) -> dict[str, Any]:
    raw_root = cfg_path(cfg, "paths", "raw_root")
    cache_root = cfg_path(cfg, "paths", "cache_root")
    size = int(cfg["data"]["image_size"])
    source = raw_root / video_rows[0]["relative_video_path"]
    missing_rows = [row for row in video_rows if not (cache_root / row["cache_path"]).is_file()]
    if not missing_rows:
        return {"video": str(source), "created": 0, "existing": len(video_rows)}
    if not source.is_file():
        raise FileNotFoundError(source)
    needs: dict[int, list[tuple[str, int]]] = defaultdict(list)
    plans: dict[str, dict[str, Any]] = {}
    for row in missing_rows:
        frame_ids = list(map(int, json.loads(row["frame_ids"])))
        plans[row["sample_id"]] = {
            "target": cache_root / row["cache_path"],
            "crop": list(map(int, json.loads(row["crop_box"]))),
            "frame_count": len(frame_ids),
            "buffer": None,
            "filled": np.zeros(len(frame_ids), dtype=bool),
        }
        for position, frame_id in enumerate(frame_ids):
            needs[frame_id].append((row["sample_id"], position))
    minimum, maximum = min(needs), max(needs)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {source}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.set(cv2.CAP_PROP_POS_FRAMES, minimum)
    created = 0
    try:
        for frame_id in range(minimum, maximum + 1):
            ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"failed reading {source} at frame {frame_id}")
            requests = needs.get(frame_id)
            if not requests:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            crop_cache: dict[tuple[int, ...], np.ndarray] = {}
            for sample_id, position in requests:
                plan = plans[sample_id]
                if plan["buffer"] is None:
                    plan["buffer"] = np.empty((plan["frame_count"], size, size, 3), dtype=np.uint8)
                crop_key = tuple(plan["crop"])
                if crop_key not in crop_cache:
                    crop_cache[crop_key] = crop_with_padding(rgb, crop_key, size)
                plan["buffer"][position] = crop_cache[crop_key]
                plan["filled"][position] = True
                if bool(plan["filled"].all()):
                    save_npz_atomic(plan["target"], plan["buffer"])
                    plan["buffer"] = None
                    created += 1
    finally:
        cap.release()
    incomplete = [sample_id for sample_id, plan in plans.items() if not plan["target"].is_file()]
    if incomplete:
        raise RuntimeError(f"{source.name}: {len(incomplete)} cache samples incomplete")
    return {"video": str(source), "fps": fps, "created": created, "existing": len(video_rows) - len(missing_rows)}


def cmd_prepare(args: argparse.Namespace, cfg: dict[str, Any]) -> None:
    manifest = cfg_path(cfg, "paths", "manifest")
    if not manifest.is_file():
        cmd_manifest(args, cfg)
    rows = read_csv(manifest)
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["relative_video_path"]].append(row)
    workers = max(1, int(args.workers))
    results, errors = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(cache_video_rows, members, cfg): key for key, members in grouped.items()}
        for future in as_completed(futures):
            key = futures[future]
            try:
                result = future.result()
                results.append(result)
                print(f"cached {key}: +{result['created']}", flush=True)
            except Exception as exc:
                errors.append({"video": key, "error": repr(exc)})
                print(f"ERROR {key}: {exc}", flush=True)
    report = {"videos": len(grouped), "results": results, "errors": errors}
    write_json(cfg_path(cfg, "paths", "cache_root") / "prepare_report.json", report)
    if errors:
        raise RuntimeError(f"prepare failed for {len(errors)} videos; see prepare_report.json")


def audit_data(cfg: dict[str, Any], require_cache: bool, require_states: bool = False) -> dict[str, Any]:
    manifest = cfg_path(cfg, "paths", "manifest")
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    rows = read_csv(manifest)
    cache_root = cfg_path(cfg, "paths", "cache_root")
    state_root = cfg_path(cfg, "paths", "state_cache_root") if require_states else None
    report: dict[str, Any] = {"manifest": str(manifest), "splits": {}, "errors": []}
    expected_sets = {
        "train": set(cfg["data"]["train_sets"]),
        "validation": set(cfg["data"]["validation_sets"]),
        "test": set(cfg["data"]["test_sets"]),
    }
    tracks: dict[str, set[tuple[str, str, str]]] = {}
    for split in ("train", "validation", "test"):
        members = [row for row in rows if row["split"] == split]
        split_tracks = {(row["set_id"], row["video_id"], row["ped_id"]) for row in members}
        tracks[split] = split_tracks
        actual_sets = {row["set_id"] for row in members}
        missing = sum(not (cache_root / row["cache_path"]).is_file() for row in members)
        counts = Counter(row["class_name"] for row in members)
        report["splits"][split] = {
            "samples": len(members), "tracks": len(split_tracks), "sets": sorted(actual_sets),
            "class_counts": dict(counts), "missing_cache": missing,
        }
        if actual_sets != expected_sets[split]:
            report["errors"].append(f"{split} set mismatch: {sorted(actual_sets)}")
        if len(counts) != 2:
            report["errors"].append(f"{split} does not contain both labels")
        if require_cache and missing:
            report["errors"].append(f"{split} has {missing} missing cache samples")
        if state_root is not None:
            missing_states = sum(not (state_root / row["cache_path"]).is_file() for row in members)
            report["splits"][split]["missing_states"] = missing_states
            if missing_states:
                report["errors"].append(
                    f"{split} has {missing_states} missing external Device states under {state_root}; "
                    "provide state NPZ files separately (this release contains no state generator)"
                )
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = tracks[left] & tracks[right]
        if overlap:
            report["errors"].append(f"track leakage {left}/{right}: {len(overlap)}")
    return report


def cmd_audit(args: argparse.Namespace, cfg: dict[str, Any]) -> None:
    report = audit_data(cfg, args.require_cache, args.require_states)
    output = cfg_path(cfg, "paths", "runs") / "data_audit.json"
    write_json(output, report)
    print(json.dumps(report, indent=2))
    if report["errors"]:
        raise SystemExit("data audit failed")


class PIEWindowDataset(Dataset):
    def __init__(self, rows: Sequence[dict[str, str]], cfg: dict[str, Any], train: bool,
                 model_name: str = "static_r18"):
        if model_name not in MODEL_NAMES:
            raise ValueError(f"Unknown model: {model_name}")
        self.rows = list(rows)
        self.use_states = model_name == "device_r18"
        key = "state_cache_root" if self.use_states else "cache_root"
        self.cache_root = cfg_path(cfg, "paths", key)
        self.train = bool(train)
        self.flip_probability = float(cfg["data"]["train_horizontal_flip_probability"])
        self.brightness = float(cfg["data"]["train_brightness_jitter"])
        self.contrast = float(cfg["data"]["train_contrast_jitter"])
        self.output_steps = int(cfg["data"]["observation_frames"])
        self.image_size = int(cfg["data"]["image_size"])
        self.labels = [int(row["label"]) for row in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str, torch.Tensor]:
        row = self.rows[index]
        path = self.cache_root / row["cache_path"]
        if not path.is_file():
            message = "External Device state is missing" if self.use_states else "RGB cache is missing"
            raise FileNotFoundError(f"{message}: {path}")
        array_key = "state" if self.use_states else "frames"
        with np.load(path, allow_pickle=False) as data:
            if array_key not in data:
                raise ValueError(f"Expected '{array_key}' array in {path}")
            array = data[array_key].copy()
        if self.use_states:
            expected = (self.image_size, self.image_size, 3)
            if array.shape != expected or array.dtype != np.float32:
                raise ValueError(f"Invalid state {path}: expected float32 {expected}, got {array.dtype} {array.shape}")
            if not np.isfinite(array).all() or np.any(array < 0) or np.any(array > 1):
                raise ValueError(f"Device state must contain finite RGB values in [0, 1]: {path}")
            clip = torch.from_numpy(array).permute(2, 0, 1)
        else:
            expected = (self.output_steps, self.image_size, self.image_size, 3)
            if array.shape != expected or array.dtype != np.uint8:
                raise ValueError(f"Invalid RGB cache {path}: expected uint8 {expected}, got {array.dtype} {array.shape}")
            clip = torch.from_numpy(array).permute(0, 3, 1, 2).float().div_(255.0)
        if self.train:
            if random.random() < self.flip_probability:
                clip = torch.flip(clip, dims=(-1,))
            if self.brightness > 0:
                clip = clip * random.uniform(1.0 - self.brightness, 1.0 + self.brightness)
            if self.contrast > 0:
                factor = random.uniform(1.0 - self.contrast, 1.0 + self.contrast)
                mean = clip.mean(dim=(-2, -1), keepdim=True)
                clip = (clip - mean) * factor + mean
            clip = clip.clamp_(0.0, 1.0)
        return clip, torch.tensor(int(row["label"]), dtype=torch.long), row["sample_id"], torch.tensor(float(row["tte_frames"]))


def safe_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    return float(roc_auc_score(labels, scores)) if len(set(labels)) > 1 else float("nan")


def classification_metrics(labels: Sequence[int], scores: Sequence[float], predictions: Sequence[int]) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "roc_auc": safe_auc(labels, scores),
        "average_precision": float(average_precision_score(labels, scores)) if any(labels) else float("nan"),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def make_loader(dataset: Dataset, batch_size: int, workers: int, shuffle: bool, seed: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    labels, scores, predictions, sample_ids, ttes = [], [], [], [], []
    total_loss, count = 0.0, 0
    for clip, target, ids, tte in loader:
        clip = clip.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        logits = model(clip)
        loss = F.cross_entropy(logits, target)
        probability = logits.softmax(dim=1)[:, 1]
        total_loss += float(loss) * len(target)
        count += len(target)
        labels.extend(target.cpu().tolist())
        scores.extend(probability.cpu().tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        sample_ids.extend(ids)
        ttes.extend(tte.cpu().tolist())
    metrics = classification_metrics(labels, scores, predictions)
    metrics.update({"loss": total_loss / max(1, count), "samples": count})
    rows = [
        {"sample_id": sample_id, "label": label, "score_crossing": score, "prediction": prediction, "tte_frames": tte}
        for sample_id, label, score, prediction, tte in zip(sample_ids, labels, scores, predictions, ttes)
    ]
    return metrics, rows


def timed_latency(function, device: torch.device, warmup: int, iterations: int) -> float:
    with torch.inference_mode():
        for _ in range(warmup):
            function()
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iterations):
            function()
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0 / iterations


def conv3d_linear_macs(model: nn.Module, input_tensor: torch.Tensor) -> float:
    """Count batch-1 Conv3d/Linear MACs from actual output shapes.

    THOP substantially under-counts torchvision video ResNet Conv3d operators.
    A multiply-accumulate is counted once; normalization, activation and pooling
    are intentionally excluded, matching the usual convolutional MAC convention.
    """
    total = 0
    handles = []

    def hook(module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal total
        if isinstance(module, nn.Conv3d):
            kernel_volume = math.prod(module.kernel_size)
            operations_per_output = (module.in_channels // module.groups) * kernel_volume
            total += int(output.numel()) * int(operations_per_output)
        elif isinstance(module, nn.Linear):
            batch_outputs = int(output.numel() // module.out_features)
            total += batch_outputs * int(module.in_features) * int(module.out_features)

    for module in model.modules():
        if isinstance(module, (nn.Conv3d, nn.Linear)):
            handles.append(module.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            model(input_tensor)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    return float(total)


def efficiency(name: str, model: nn.Module, cfg: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Measure only the supplied backend; no frontend timing is inferred."""
    steps = int(cfg["data"]["observation_frames"])
    size = int(cfg["data"]["image_size"])
    shape = (1, 3, size, size) if name == "device_r18" else (1, steps, 3, size, size)
    inputs = torch.rand(*shape, device=device)
    warmup = int(cfg["benchmark"]["latency_warmup"])
    iterations = int(cfg["benchmark"]["latency_iterations"])
    model.eval()
    backend_elements = 3 * size * size if name in ("static_r18", "device_r18") else steps * 3 * size * size
    result: dict[str, Any] = {
        "trainable_params": parameter_count(model),
        "total_params": total_parameter_count(model),
        "backend_input_elements": backend_elements,
        "logical_2d_cnn_evaluations": 1 if name in ("static_r18", "device_r18") else (steps if name == "r18_lstm" else None),
        "latency_scope": "backend_only",
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    result["backend_latency_ms_batch1"] = timed_latency(lambda: model(inputs), device, warmup, iterations)
    try:
        if name == "r3d_18":
            result["backend_macs"] = conv3d_linear_macs(model, inputs)
            result["macs_method"] = "output_shape_hooks_conv3d_linear"
        else:
            from thop import profile
            macs, _ = profile(model, inputs=(inputs,), verbose=False)
            result["backend_macs"] = float(macs)
            result["macs_method"] = "thop"
    except Exception as exc:
        result["backend_macs"] = None
        result["macs_error"] = repr(exc)
    with torch.inference_mode():
        model(inputs)
    if device.type == "cuda":
        torch.cuda.synchronize()
        result["peak_gpu_memory_mb"] = float(torch.cuda.max_memory_allocated(device) / 2**20)
    else:
        result["peak_gpu_memory_mb"] = 0.0
    return result


def model_family(name: str) -> str:
    if name == "static_r18":
        return "static"
    if name == "device_r18":
        return "device"
    if name == "r18_lstm":
        return "lstm"
    return "3d"


def training_hparams(name: str, cfg: dict[str, Any], epochs: int | None) -> dict[str, Any]:
    family = model_family(name)
    training = cfg["training"]
    return {
        "epochs": int(epochs or training["epochs"]),
        "batch_size": int(training[f"batch_size_{family}"]),
        "lr": float(training[f"learning_rate_{family}"]),
        "workers": int(training["num_workers"]),
        "weight_decay": float(training["weight_decay"]),
        "clip_norm": float(training["gradient_clip_norm"]),
        "amp": bool(training["amp"]),
        "selection_metric": str(training["selection_metric"]),
        "patience": int(training["early_stop_patience"]),
        "freeze_epochs": int(training.get("freeze_backbone_epochs", training.get("freeze_2d_backbone_epochs", 0))),
        "backbone_lr_factor": float(training["backbone_lr_factor"]),
        "finetune_scope": str(training["finetune_scope_3d"] if name == "r3d_18" else training["finetune_scope_2d"]),
        "freeze_batchnorm": bool(training.get("freeze_batchnorm", True)),
        "label_smoothing": float(training.get("label_smoothing", 0.0)),
    }


def class_weight_tensor(labels: Sequence[int], device: torch.device) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=2)
    if np.any(counts == 0):
        raise RuntimeError(f"training split is missing a class: {counts.tolist()}")
    weights = counts.sum() / (2.0 * counts.astype(np.float64))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def optimizer_for(model: nn.Module, hp: dict[str, Any]) -> torch.optim.Optimizer:
    if hasattr(model, "backbone"):
        visual_parameters = list(model.backbone.parameters())
    elif isinstance(model, R3D18):
        visual_parameters = [
            parameter
            for module in (model.network.stem, model.network.layer1, model.network.layer2, model.network.layer3, model.network.layer4)
            for parameter in module.parameters()
        ]
    else:
        visual_parameters = []
    visual_ids = {id(parameter) for parameter in visual_parameters}
    task_parameters = [parameter for parameter in model.parameters() if id(parameter) not in visual_ids]
    groups = []
    if visual_parameters:
        groups.append({"params": visual_parameters, "lr": hp["lr"] * hp["backbone_lr_factor"]})
    if task_parameters:
        groups.append({"params": task_parameters, "lr": hp["lr"]})
    return torch.optim.AdamW(groups, weight_decay=hp["weight_decay"])


def visual_modules(model: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Return the complete visual encoder and its final trainable stage."""
    if hasattr(model, "backbone"):
        return model.backbone, model.backbone.layer4
    if isinstance(model, R3D18):
        encoder = nn.Sequential(
            model.network.stem,
            model.network.layer1,
            model.network.layer2,
            model.network.layer3,
            model.network.layer4,
        )
        return encoder, model.network.layer4
    raise TypeError(f"model has no supported visual backbone: {type(model).__name__}")


def set_trainable_scope(model: nn.Module, scope: str, warmup: bool, freeze_batchnorm: bool) -> str:
    if scope not in {"frozen", "layer4", "full"}:
        raise ValueError(f"finetune scope must be frozen, layer4 or full; got {scope!r}")
    encoder, final_stage = visual_modules(model)
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    effective_scope = "warmup_frozen" if warmup else scope
    if not warmup and scope == "full":
        for parameter in encoder.parameters():
            parameter.requires_grad = True
    elif not warmup and scope == "layer4":
        for parameter in final_stage.parameters():
            parameter.requires_grad = True
    if effective_scope in {"warmup_frozen", "frozen"}:
        encoder.eval()
    if freeze_batchnorm:
        for module in encoder.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
                for parameter in module.parameters():
                    parameter.requires_grad = False
    return effective_scope


def run_directory(name: str, cfg: dict[str, Any], seed: int) -> Path:
    root = cfg_path(cfg, "paths", "runs")
    return root / name / f"seed_{seed}"


def train_one(
    name: str,
    cfg: dict[str, Any],
    seed: int,
    epochs: int | None,
    evaluate_test: bool,
    purpose: str,
) -> dict[str, Any]:
    run_dir = run_directory(name, cfg, seed)
    final_path = run_dir / "final_metrics.json"
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {run_dir}. Choose another paths.runs directory.")
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    rows = read_csv(cfg_path(cfg, "paths", "manifest"))
    splits = {split: [row for row in rows if row["split"] == split] for split in ("train", "validation", "test")}
    hp = training_hparams(name, cfg, epochs)
    datasets = {
        split: PIEWindowDataset(split_rows, cfg, train=split == "train", model_name=name)
        for split, split_rows in splits.items()
    }
    loaders = {
        "train": make_loader(datasets["train"], hp["batch_size"], hp["workers"], True, seed),
        "validation": make_loader(datasets["validation"], hp["batch_size"], hp["workers"], False, seed + 1),
        "test": make_loader(datasets["test"], hp["batch_size"], hp["workers"], False, seed + 2),
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(name, cfg).to(device)
    class_weights = class_weight_tensor(datasets["train"].labels, device)
    optimizer = optimizer_for(model, hp)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=hp["epochs"])
    use_amp = hp["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    history: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_epoch = 0
    no_improvement = 0
    pure_train_seconds = 0.0
    wall_start = time.perf_counter()
    for epoch in range(1, hp["epochs"] + 1):
        warmup = epoch <= hp["freeze_epochs"]
        model.train()
        effective_scope = set_trainable_scope(
            model, hp["finetune_scope"], warmup=warmup, freeze_batchnorm=hp["freeze_batchnorm"]
        )
        train_labels, train_scores, train_predictions = [], [], []
        total_loss, count = 0.0, 0
        cuda_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        cpu_seconds = 0.0
        for clip, target, _, _ in loaders["train"]:
            clip = clip.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            if device.type == "cuda":
                start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start_event.record()
            else:
                batch_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(clip)
                loss = F.cross_entropy(
                    logits,
                    target,
                    weight=class_weights,
                    label_smoothing=hp["label_smoothing"],
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), hp["clip_norm"])
            scaler.step(optimizer)
            scaler.update()
            if device.type == "cuda":
                end_event.record()
                cuda_events.append((start_event, end_event))
            else:
                cpu_seconds += time.perf_counter() - batch_start
            probabilities = logits.detach().softmax(dim=1)[:, 1]
            total_loss += float(loss.detach()) * len(target)
            count += len(target)
            train_labels.extend(target.detach().cpu().tolist())
            train_scores.extend(probabilities.cpu().tolist())
            train_predictions.extend(logits.detach().argmax(dim=1).cpu().tolist())
        if device.type == "cuda":
            torch.cuda.synchronize()
            epoch_seconds = sum(start.elapsed_time(end) for start, end in cuda_events) / 1000.0
        else:
            epoch_seconds = cpu_seconds
        pure_train_seconds += epoch_seconds
        validation, _ = evaluate(model, loaders["validation"], device)
        scheduler.step()
        train_metrics = classification_metrics(train_labels, train_scores, train_predictions)
        record = {
            "epoch": epoch,
            "train_loss": total_loss / max(1, count),
            "train_accuracy": train_metrics["accuracy"],
            "train_balanced_accuracy": train_metrics["balanced_accuracy"],
            "train_roc_auc": train_metrics["roc_auc"],
            "val_loss": validation["loss"],
            "val_accuracy": validation["accuracy"],
            "val_balanced_accuracy": validation["balanced_accuracy"],
            "val_roc_auc": validation["roc_auc"],
            "val_average_precision": validation["average_precision"],
            "lr": scheduler.get_last_lr()[-1],
            "finetune_scope": effective_scope,
            "trainable_params": parameter_count(model),
            "pure_train_seconds": epoch_seconds,
        }
        history.append(record)
        score = float(validation[hp["selection_metric"]])
        if score > best_score:
            best_score, best_epoch, no_improvement = score, epoch, 0
            torch.save(
                {
                    "model": model.state_dict(), "model_name": name, "seed": seed,
                    "epoch": epoch, "validation": validation,
                    "config": clean_json(cfg),
                },
                run_dir / "best.pt",
            )
        else:
            no_improvement += 1
        print(
            f"{name} seed={seed} epoch={epoch}/{hp['epochs']} "
            f"train={record['train_accuracy']:.3f} val={validation['accuracy']:.3f} "
            f"val_AUC={validation['roc_auc']:.3f}",
            flush=True,
        )
        if hp["patience"] > 0 and no_improvement >= hp["patience"]:
            break
    wall_seconds = time.perf_counter() - wall_start
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    selected_history = next(row for row in history if int(row["epoch"]) == int(best_epoch))
    metrics: dict[str, Any] = {
        "model": name,
        "display_name": DISPLAY_NAMES[name],
        "seed": seed,
        "purpose": purpose,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "selection_metric": hp["selection_metric"],
        "finetune_scope": hp["finetune_scope"],
        "freeze_backbone_epochs": hp["freeze_epochs"],
        "freeze_batchnorm": hp["freeze_batchnorm"],
        "label_smoothing": hp["label_smoothing"],
        "best_validation_score": best_score,
        "best_epoch_train_accuracy": selected_history["train_accuracy"],
        "best_epoch_train_loss": selected_history["train_loss"],
        "best_epoch_train_roc_auc": selected_history["train_roc_auc"],
        **{f"best_val_{key}": value for key, value in checkpoint["validation"].items() if key != "confusion_matrix"},
        "best_val_confusion_matrix": checkpoint["validation"]["confusion_matrix"],
        "pure_network_training_seconds": pure_train_seconds,
        "training_plus_validation_wall_seconds": wall_seconds,
        "train_samples": len(datasets["train"]),
        "validation_samples": len(datasets["validation"]),
        "test_samples": len(datasets["test"]),
        "trainable_params": parameter_count(model),
        "total_params": total_parameter_count(model),
    }
    if evaluate_test:
        test, predictions = evaluate(model, loaders["test"], device)
        metrics.update({f"test_{key}": value for key, value in test.items() if key != "confusion_matrix"})
        metrics["test_confusion_matrix"] = test["confusion_matrix"]
        write_csv(run_dir / "test_predictions.csv", predictions)
        metrics.update(efficiency(name, model, cfg, device))
    write_json(final_path, metrics)
    return metrics


def validate_config(cfg: dict[str, Any]) -> None:
    """Validate dimensions, split assignments and numerical settings before a run."""
    data = cfg["data"]
    for key in ("observation_frames", "image_size", "nominal_fps"):
        value = float(data[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"data.{key} must be finite and positive")
    if int(data["observation_frames"]) < 2 or int(data["image_size"]) < 32:
        raise ValueError("Use at least two observation frames and image_size >= 32")
    if not cfg["paths"].get("state_cache_root"):
        raise ValueError("paths.state_cache_root must identify the external state directory")
    if int(cfg["model"]["num_classes"]) != 2:
        raise ValueError("PIE crossing prediction requires two classes")
    if not 0 <= float(data["overlap"]) < 1:
        raise ValueError("data.overlap must be in [0, 1)")
    low, high = map(int, data["time_to_event_frames"])
    if low < 0 or low > high:
        raise ValueError("Invalid time_to_event_frames")
    splits = [list(data[key]) for key in ("train_sets", "validation_sets", "test_sets")]
    combined = [value for split in splits for value in split]
    if not all(splits) or len(combined) != len(set(combined)):
        raise ValueError("Video sets must be nonempty and disjoint across splits")
    for key in ("epochs", "batch_size_static", "batch_size_device", "batch_size_lstm", "batch_size_3d"):
        if int(cfg["training"][key]) <= 0:
            raise ValueError(f"training.{key} must be positive")
    if int(cfg["training"]["num_workers"]) < 0:
        raise ValueError("training.num_workers must be nonnegative")
    if cfg["training"]["selection_metric"] not in {"roc_auc", "average_precision", "accuracy", "balanced_accuracy"}:
        raise ValueError("Unsupported validation selection metric")
    if int(cfg["benchmark"]["latency_iterations"]) <= 0 or int(cfg["benchmark"]["latency_warmup"]) < 0:
        raise ValueError("Invalid latency iteration counts")


def export_results(results: Sequence[dict[str, Any]], root: Path) -> None:
    """Save final test and inference measurements, without epoch-level history."""
    fields = [
        "model", "seed", "test_accuracy", "test_balanced_accuracy", "test_roc_auc",
        "test_average_precision", "test_f1", "test_precision", "test_recall", "test_loss",
        "test_samples", "total_params", "trainable_params", "backend_macs",
        "backend_latency_ms_batch1", "backend_input_elements", "latency_scope",
    ]
    path = root / "results.csv"
    write_csv(path, results, fields)


def cmd_benchmark(args: argparse.Namespace, cfg: dict[str, Any]) -> None:
    models = [item.strip() for item in (args.models or ",".join(MODEL_NAMES)).split(",") if item.strip()]
    seeds = [int(item) for item in (args.seeds or ",".join(map(str, cfg["benchmark"]["seeds"]))).split(",")]
    if not models or set(models) - set(MODEL_NAMES) or len(models) != len(set(models)):
        raise ValueError(f"Invalid or duplicate model names: {models}")
    if not seeds or any(seed < 0 or seed >= 2**32 for seed in seeds) or len(seeds) != len(set(seeds)):
        raise ValueError("Seeds must be unique integers in [0, 2**32)")
    if args.epochs is not None and args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    report = audit_data(cfg, require_cache=any(name != "device_r18" for name in models),
                        require_states="device_r18" in models)
    if report["errors"]:
        raise RuntimeError(f"Dataset audit failed: {report['errors']}")
    root = cfg_path(cfg, "paths", "runs")
    destinations = [run_directory(name, cfg, seed) for seed in seeds for name in models]
    if any(path.exists() and any(path.iterdir()) for path in destinations):
        raise FileExistsError("Selected run directories already contain results; change paths.runs or select new seeds")
    results = []
    for seed in seeds:
        for name in models:
            result = train_one(name, cfg, seed, args.epochs, evaluate_test=True, purpose="formal_benchmark")
            results.append(result)
            write_csv(root / "results.csv", results)
    write_json(root / "config.json", cfg)
    export_results(results, root)
    print(f"Benchmark complete: {root}")


def cmd_summarize(_: argparse.Namespace, cfg: dict[str, Any]) -> None:
    results = []
    for seed in cfg["benchmark"]["seeds"]:
        for name in MODEL_NAMES:
            path = run_directory(name, cfg, int(seed)) / "final_metrics.json"
            if not path.is_file():
                raise FileNotFoundError(f"Missing completed run: {path}")
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("model") != name or int(record.get("seed", -1)) != int(seed):
                raise ValueError(f"Model/seed identity mismatch: {path}")
            results.append(record)
    export_results(results, cfg_path(cfg, "paths", "runs"))


def cmd_smoke(args: argparse.Namespace, cfg: dict[str, Any]) -> None:
    """Check all four forward paths without weights, videos or network access."""
    torch.set_num_threads(2)
    seed_everything(42)
    clip = torch.rand(1, 4, 3, args.size, args.size)
    state = torch.rand(1, 3, args.size, args.size)
    for name in MODEL_NAMES:
        model = build_model(name, cfg, pretrained=False).eval()
        with torch.inference_mode():
            logits = model(state if name == "device_r18" else clip)
        if logits.shape != (1, 2) or not torch.isfinite(logits).all():
            raise RuntimeError(f"Invalid output from {name}: {logits}")
        print(f"{name}: shape={list(logits.shape)}, parameters={total_parameter_count(model)}")
        del model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="Download official annotations or print the video download command")
    download.add_argument("--part", choices=("annotations", "videos", "all"), default="annotations")
    download.add_argument("--execute", action="store_true", help="Run wget for videos (Linux)")
    commands.add_parser("manifest", help="Generate observation windows from PIE annotations")
    prepare = commands.add_parser("prepare", help="Cache fixed-crop RGB windows")
    prepare.add_argument("--workers", type=int, default=4)
    audit = commands.add_parser("audit", help="Check split isolation and cache availability")
    audit.add_argument("--require-cache", action="store_true")
    audit.add_argument("--require-states", action="store_true", help="Require externally supplied Device state files")
    smoke = commands.add_parser("smoke", help="Run lightweight CPU forward checks without downloading weights")
    smoke.add_argument("--size", type=int, default=32)
    benchmark = commands.add_parser("benchmark", help="Train and evaluate the four models")
    benchmark.add_argument("--models", help="Comma-separated model IDs from models.py")
    benchmark.add_argument("--seeds", help="Comma-separated seeds; runs all models for one seed at a time")
    benchmark.add_argument("--epochs", type=int, help="Override the maximum epoch count")
    commands.add_parser("summarize", help="Collect final metrics from completed backend runs")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_config(args.config)
    validate_config(cfg)
    if args.command == "smoke" and args.size < 32:
        raise ValueError("--size must be at least 32")
    handlers = {
        "download": cmd_download, "manifest": cmd_manifest, "prepare": cmd_prepare,
        "audit": cmd_audit, "smoke": cmd_smoke, "benchmark": cmd_benchmark, "summarize": cmd_summarize,
    }
    handlers[args.command](args, cfg)


if __name__ == "__main__":
    main()
