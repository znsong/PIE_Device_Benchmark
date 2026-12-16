"""Offline checks for classification backends and external state inputs."""

from __future__ import annotations

import copy
import csv
import gc
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from main import (
    PIEWindowDataset, classification_metrics, conv3d_linear_macs, efficiency, load_config,
    set_trainable_scope, train_one, validate_config,
)
from models import MODEL_NAMES, DeviceStateR18, ImageR18, build_model, total_parameter_count


ROOT = Path(__file__).resolve().parents[1]


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cfg = load_config(ROOT / "config.yaml")
        cls.cfg["model"]["pretrained_2d"] = False
        cls.cfg["model"]["pretrained_3d"] = False

    def test_final_configuration(self):
        validate_config(self.cfg)
        self.assertNotIn("device", self.cfg)
        self.assertIn("state_cache_root", self.cfg["paths"])
        self.assertEqual(self.cfg["training"]["finetune_scope_2d"], "full")
        self.assertEqual(self.cfg["training"]["finetune_scope_3d"], "full")
        self.assertEqual(self.cfg["data"]["observation_frames"], 16)

    def test_invalid_configuration(self):
        for section, key, value in [
            ("data", "nominal_fps", 0), ("data", "overlap", 1),
            ("training", "epochs", 0), ("benchmark", "latency_iterations", 0),
        ]:
            cfg = copy.deepcopy(self.cfg)
            cfg[section][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_config(cfg)

    def test_unknown_model(self):
        with self.assertRaises(ValueError):
            build_model("unknown", self.cfg, pretrained=False)

    def test_four_model_shapes_and_parameter_counts(self):
        expected = dict(zip(MODEL_NAMES, [11177538, 11177538, 11965506, 33167298]))
        clip = torch.rand(1, 4, 3, 32, 32)
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                model = build_model(name, self.cfg, pretrained=False).eval()
                with torch.inference_mode():
                    inputs = clip[:, -1] if name == "device_r18" else clip
                    output = model(inputs)
                self.assertEqual(tuple(output.shape), (1, 2))
                self.assertTrue(torch.isfinite(output).all())
                self.assertEqual(total_parameter_count(model), expected[name])
                del model
                gc.collect()

    def test_single_frame_uses_only_endpoint(self):
        model = build_model("static_r18", self.cfg, pretrained=False).eval()
        first = torch.rand(1, 4, 3, 32, 32)
        second = torch.rand_like(first)
        second[:, -1] = first[:, -1]
        with torch.inference_mode():
            torch.testing.assert_close(model(first), model(second), rtol=0, atol=0)

    def test_image_backends_are_identical(self):
        single = build_model("static_r18", self.cfg, pretrained=False).eval()
        state = build_model("device_r18", self.cfg, pretrained=False).eval()
        self.assertIsInstance(single, ImageR18)
        self.assertIsInstance(state, ImageR18)
        self.assertEqual(list(single.state_dict()), list(state.state_dict()))
        state.load_state_dict(single.state_dict(), strict=True)
        clip = torch.rand(1, 4, 3, 32, 32)
        with torch.inference_mode():
            torch.testing.assert_close(single(clip), state(clip[:, -1]), rtol=0, atol=0)

    def test_device_has_no_state_generation(self):
        model = DeviceStateR18(self.cfg, pretrained=False).eval()
        for attribute in ("encode", "tau_ms", "dt_s", "normalization_mode"):
            self.assertFalse(hasattr(model, attribute))
        with self.assertRaises(ValueError):
            model(torch.rand(1, 16, 3, 32, 32))

    def test_efficiency_keeps_device_backbone_in_eval_mode(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["data"].update({"observation_frames": 2, "image_size": 32})
        cfg["benchmark"].update({"latency_warmup": 1, "latency_iterations": 2})
        model = DeviceStateR18(cfg, pretrained=False).eval()
        result = efficiency("device_r18", model, cfg, torch.device("cpu"))
        self.assertGreater(result["backend_macs"], 0)
        self.assertEqual(result["latency_scope"], "backend_only")
        self.assertNotIn("software_e2e_latency_ms_batch1", result)
        self.assertFalse(model.training)
        self.assertTrue(all(not module.training for module in model.backbone.modules()))

    def test_lstm_feature_dimensions(self):
        model = build_model("r18_lstm", self.cfg, pretrained=False)
        self.assertEqual(model.lstm.input_size, 512)
        self.assertEqual(model.lstm.hidden_size, 256)
        self.assertEqual(model.lstm.num_layers, 1)

    def test_full_finetuning_freezes_batchnorm(self):
        model = build_model("static_r18", self.cfg, pretrained=False)
        model.train()
        set_trainable_scope(model, "full", warmup=True, freeze_batchnorm=True)
        self.assertFalse(any(parameter.requires_grad for parameter in model.backbone.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in model.classifier.parameters()))
        model.train()
        set_trainable_scope(model, "full", warmup=False, freeze_batchnorm=True)
        self.assertTrue(model.backbone.conv1.weight.requires_grad)
        self.assertFalse(model.backbone.bn1.training)
        self.assertFalse(model.backbone.bn1.weight.requires_grad)

    def test_r3d_macs_at_published_input_size(self):
        with torch.device("meta"):
            model = build_model("r3d_18", self.cfg, pretrained=False)
            clip = torch.empty(1, 16, 3, 224, 224)
        self.assertEqual(conv3d_linear_macs(model, clip), 162785395712.0)

    def test_metric_values(self):
        metrics = classification_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
        for key in ("accuracy", "balanced_accuracy", "roc_auc", "average_precision"):
            self.assertEqual(metrics[key], 1)
        self.assertEqual(metrics["confusion_matrix"], [[2, 0], [0, 2]])

    def test_cache_shape_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = copy.deepcopy(self.cfg)
            cfg["paths"]["cache_root"] = directory
            cfg["data"]["image_size"] = 32
            cfg["data"]["observation_frames"] = 4
            np.savez(Path(directory) / "sample.npz", frames=np.zeros((4, 32, 32, 3), dtype=np.uint8))
            row = {"cache_path": "sample.npz", "label": "1", "sample_id": "sample", "tte_frames": "30"}
            dataset = PIEWindowDataset([row], cfg, train=False)
            clip, label, sample, _ = dataset[0]
            self.assertEqual(tuple(clip.shape), (4, 3, 32, 32))
            self.assertEqual(label.item(), 1)
            self.assertEqual(sample, "sample")
            np.savez(Path(directory) / "sample.npz", frames=np.zeros((8, 32, 32, 3), dtype=np.uint8))
            with self.assertRaises(ValueError):
                dataset[0]

    def test_external_states_and_missing_state_error(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = copy.deepcopy(self.cfg)
            cfg["paths"].update({"state_cache_root": directory, "cache_root": directory})
            cfg["data"]["image_size"] = 32
            row = {"cache_path": "sample.npz", "label": "1", "sample_id": "sample", "tte_frames": "30"}
            dataset = PIEWindowDataset([row], cfg, train=False, model_name="device_r18")
            with self.assertRaises(FileNotFoundError):
                dataset[0]
            np.savez(Path(directory) / "sample.npz", frames=np.zeros((16, 32, 32, 3), dtype=np.uint8))
            with self.assertRaises(ValueError):
                dataset[0]
            array = np.random.default_rng(42).random((32, 32, 3), dtype=np.float32)
            np.savez(Path(directory) / "sample.npz", state=array)
            state, label, sample, _ = dataset[0]
            torch.testing.assert_close(state, torch.from_numpy(array).permute(2, 0, 1), rtol=0, atol=0)
            self.assertEqual((label.item(), sample), (1, "sample"))
            array[0, 0, 0] = np.nan
            np.savez(Path(directory) / "sample.npz", state=array)
            with self.assertRaises(ValueError):
                dataset[0]

    def test_checkpoint_and_evaluation_roundtrip(self):
        """One tiny offline fixture checks execution, not benchmark performance."""
        with tempfile.TemporaryDirectory() as directory:
            cfg = copy.deepcopy(self.cfg)
            cfg["paths"].update({"cache_root": directory, "manifest": str(Path(directory) / "manifest.csv"),
                                 "state_cache_root": directory, "runs": str(Path(directory) / "outputs")})
            cfg["data"].update({"observation_frames": 2, "image_size": 32})
            cfg["training"].update({"num_workers": 0, "batch_size_device": 2, "amp": False})
            cfg["benchmark"].update({"latency_warmup": 1, "latency_iterations": 2})
            rows = []
            for split in ("train", "validation", "test"):
                for label in (0, 1):
                    sample = f"{split}_{label}"
                    np.savez(Path(directory) / f"{sample}.npz", state=np.full((32, 32, 3), label, dtype=np.float32))
                    rows.append({"sample_id": sample, "cache_path": f"{sample}.npz", "split": split,
                                 "label": label, "tte_frames": 30})
            with Path(cfg["paths"]["manifest"]).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with patch("torch.cuda.is_available", return_value=False):
                result = train_one("device_r18", cfg, 42, 1, True, "test_fixture")
            self.assertEqual(result["test_samples"], 2)
            path = Path(cfg["paths"]["runs"]) / "device_r18/seed_42"
            self.assertTrue((path / "best.pt").is_file())
            self.assertEqual(json.loads((path / "final_metrics.json").read_text())["model"], "device_r18")
            self.assertFalse((path / "history.csv").exists())
            with self.assertRaises(FileExistsError):
                train_one("device_r18", cfg, 42, 1, True, "test_fixture")


if __name__ == "__main__":
    unittest.main()
