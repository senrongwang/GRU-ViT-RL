"""核心模块单元测试（配置、填充、周期性 DOY 编码、滑窗/全幅加载、预处理、ViT-GRU、CNN-5x5、独立 GRU 与独立 ViT）。"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gru_vit_sm.config import ProjectConfig, compute_padded_size, load_config
from gru_vit_sm.utils.checkpoint import find_best_checkpoint

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_VIT = importlib.util.find_spec("vit_pytorch") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
HAS_YAML = importlib.util.find_spec("yaml") is not None


class TestConfigAndUtils(unittest.TestCase):
    def test_default_config_two_level_params(self) -> None:
        cfg = ProjectConfig()
        cfg.validate()
        self.assertEqual(cfg.model.crop_size, 32)
        self.assertEqual(cfg.model.stride, 16)
        self.assertEqual(cfg.model.patch_size, 4)
        self.assertEqual(cfg.model.dropout_rate, 0.2)
        self.assertAlmostEqual(cfg.train.weight_decay, 0.05)
        self.assertEqual(cfg.data.time_encoding_mode, "doy_sincos")
        self.assertEqual(cfg.padded_h, 144)
        self.assertEqual(cfg.padded_w, 176)
        self.assertEqual(cfg.num_channels, 11)
        self.assertIn("DOY_Sin", cfg.feature_names)
        self.assertIn("DOY_Cos", cfg.feature_names)
        self.assertNotIn("SM", cfg.feature_names)
        self.assertNotIn("SM_Input", cfg.feature_names)

        # 兼容线性时间编码（10 通道）
        cfg.data.time_encoding_mode = "linear"
        cfg.validate()
        self.assertEqual(cfg.num_channels, 10)
        self.assertIn("TimeEncoding", cfg.feature_names)

    def test_compute_padded_size_various_strides(self) -> None:
        self.assertEqual(compute_padded_size(130, 32, 16), 144)
        self.assertEqual(compute_padded_size(170, 32, 16), 176)
        self.assertEqual(compute_padded_size(130, 32, 32), 160)
        self.assertEqual(compute_padded_size(170, 32, 32), 192)
        self.assertEqual(compute_padded_size(20, 32, 16), 32)

    def test_invalid_crop_stride_patch_raise(self) -> None:
        cfg = ProjectConfig()
        cfg.model.stride = 40
        with self.assertRaises(ValueError):
            cfg.validate()

        cfg2 = ProjectConfig()
        cfg2.model.patch_size = 5
        with self.assertRaises(ValueError):
            cfg2.validate()

    def test_json_config_roundtrip(self) -> None:
        cfg = ProjectConfig()
        cfg.train.epochs = 25
        cfg.model.sequence_length = 7
        cfg.model.stride = 32
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "cfg.json"
            cfg.save_json(json_path)
            loaded = load_config(json_path)
            self.assertEqual(loaded.train.epochs, 25)
            self.assertEqual(loaded.model.sequence_length, 7)
            self.assertEqual(loaded.padded_h, 160)
            self.assertEqual(loaded.padded_w, 192)

    @unittest.skipUnless(HAS_YAML, "PyYAML 未安装")
    def test_load_default_and_exp2_yaml(self) -> None:
        for fname in ("default.yaml", "exp2_doy_reg.yaml"):
            cfg = load_config(PROJECT_ROOT / "configs" / fname)
            self.assertEqual(cfg.model.arch, "vit_gru")
            self.assertTrue(cfg.use_sliding_window)
            self.assertEqual(cfg.data.sm_file, "SMAP_SM_1723_9km.tif")
            self.assertEqual(cfg.data.time_encoding_mode, "doy_sincos")
            self.assertEqual(cfg.model.crop_size, 32)
            self.assertEqual(cfg.model.patch_size, 4)
            self.assertEqual(cfg.model.dropout_rate, 0.2)
            self.assertAlmostEqual(cfg.train.weight_decay, 0.05)
            self.assertEqual(cfg.num_channels, 11)

    @unittest.skipUnless(HAS_YAML, "PyYAML 未安装")
    def test_load_cnn_5x5_yaml(self) -> None:
        cfg = load_config(PROJECT_ROOT / "configs" / "cnn_5x5.yaml")
        self.assertEqual(cfg.model.arch, "cnn")
        self.assertEqual(cfg.model.spatial_mode, "full_frame")
        self.assertFalse(cfg.use_sliding_window)
        self.assertEqual(cfg.model.sequence_length, 1)
        self.assertEqual(cfg.model.cnn_receptive_field, 5)
        self.assertEqual(cfg.model.cnn_channels, [64, 128, 256, 512])
        self.assertEqual(cfg.padded_h, 130)
        self.assertEqual(cfg.padded_w, 170)
        self.assertFalse(cfg.train.preload_to_gpu)
        self.assertEqual(cfg.num_channels, 11)
        for forbidden in ("SM", "SM_Input", "Prev_SM", "Soil_Moisture"):
            self.assertNotIn(forbidden, cfg.feature_names)

    def test_cnn_config_validation_errors(self) -> None:
        cfg = ProjectConfig()
        cfg.model.arch = "cnn"
        cfg.model.cnn_receptive_field = 4  # 偶数非法
        with self.assertRaises(ValueError):
            cfg.validate()

        cfg2 = ProjectConfig()
        cfg2.model.arch = "cnn"
        cfg2.model.cnn_receptive_field = 5
        cfg2.model.cnn_channels = [64]  # 层数不足以达到 5×5
        with self.assertRaises(ValueError):
            cfg2.validate()

        cfg3 = ProjectConfig()
        cfg3.model.arch = "unknown_arch"
        with self.assertRaises(ValueError):
            cfg3.validate()

    @unittest.skipUnless(HAS_YAML, "PyYAML 未安装")
    def test_load_demo_synthetic_yaml(self) -> None:
        cfg = load_config(PROJECT_ROOT / "configs" / "demo_synthetic.yaml")
        self.assertEqual(cfg.model.arch, "vit_gru")
        self.assertTrue(cfg.use_sliding_window)
        self.assertEqual(cfg.data.orig_img_h, 40)
        self.assertEqual(cfg.data.orig_img_w, 48)
        self.assertEqual(cfg.data.num_timesteps, 36)
        self.assertAlmostEqual(cfg.data.train_ratio, 0.7)
        self.assertAlmostEqual(cfg.data.val_ratio, 0.15)
        self.assertEqual(cfg.padded_h, 48)
        self.assertEqual(cfg.padded_w, 48)

    @unittest.skipUnless(HAS_YAML, "PyYAML 未安装")
    def test_load_gru_and_vit_yaml(self) -> None:
        gru_cfg = load_config(PROJECT_ROOT / "configs" / "gru.yaml")
        self.assertEqual(gru_cfg.model.arch, "gru")
        self.assertEqual(gru_cfg.model.spatial_mode, "full_frame")
        self.assertFalse(gru_cfg.use_sliding_window)
        self.assertEqual(gru_cfg.model.sequence_length, 10)
        self.assertEqual(gru_cfg.model.gru_hidden_dim, 64)
        self.assertEqual(gru_cfg.model.gru_num_layers, 2)
        self.assertAlmostEqual(gru_cfg.model.dropout_rate, 0.2)
        self.assertEqual(gru_cfg.padded_h, 130)
        self.assertEqual(gru_cfg.padded_w, 170)
        self.assertEqual(gru_cfg.num_channels, 11)
        self.assertEqual(gru_cfg.model_display_name, "GRU")
        self.assertFalse(gru_cfg.train.use_amp)

        vit_cfg = load_config(PROJECT_ROOT / "configs" / "vit.yaml")
        self.assertEqual(vit_cfg.model.arch, "vit")
        self.assertEqual(vit_cfg.model.spatial_mode, "sliding_window")
        self.assertTrue(vit_cfg.use_sliding_window)
        self.assertEqual(vit_cfg.model.crop_size, 32)
        self.assertEqual(vit_cfg.model.stride, 16)
        self.assertEqual(vit_cfg.model.sequence_length, 1)
        self.assertEqual(vit_cfg.model.patch_size, 8)
        self.assertEqual(vit_cfg.model.vit_dim, 32)
        self.assertEqual(vit_cfg.model.vit_depth, 2)
        self.assertEqual(vit_cfg.model.vit_heads, 4)
        self.assertEqual(vit_cfg.model.vit_mlp_dim, 256)
        self.assertAlmostEqual(vit_cfg.model.dropout_rate, 0.1)
        self.assertEqual(vit_cfg.padded_h, 144)
        self.assertEqual(vit_cfg.padded_w, 176)
        self.assertEqual(vit_cfg.num_channels, 11)
        self.assertEqual(vit_cfg.model_display_name, "ViT")

        for cfg in (gru_cfg, vit_cfg):
            for forbidden in ("SM", "SM_Input", "Prev_SM", "Soil_Moisture"):
                self.assertNotIn(forbidden, cfg.feature_names)

    def test_gru_and_vit_config_validation_errors(self) -> None:
        cfg_gru = ProjectConfig()
        cfg_gru.model.arch = "gru"
        cfg_gru.model.gru_hidden_dim = 0
        with self.assertRaises(ValueError):
            cfg_gru.validate()

        cfg_vit_patch = ProjectConfig()
        cfg_vit_patch.model.arch = "vit"
        cfg_vit_patch.model.spatial_mode = "full_frame"
        cfg_vit_patch.model.patch_size = 12  # 非 2 的幂
        with self.assertRaises(ValueError):
            cfg_vit_patch.validate()

        cfg_vit_heads = ProjectConfig()
        cfg_vit_heads.model.arch = "vit"
        cfg_vit_heads.model.spatial_mode = "full_frame"
        cfg_vit_heads.model.patch_size = 16
        cfg_vit_heads.model.vit_dim = 32
        cfg_vit_heads.model.vit_heads = 5  # 不能整除
        with self.assertRaises(ValueError):
            cfg_vit_heads.validate()

    def test_find_best_checkpoint_priority(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "best_vit_gru_epoch_10.pth").write_bytes(b"a")
            (root / "best_vit_gru_epoch_75.pth").write_bytes(b"b")
            self.assertEqual(find_best_checkpoint(root).name, "best_vit_gru_epoch_75.pth")

            (root / "best_model.pth").write_bytes(b"c")
            self.assertEqual(find_best_checkpoint(root).name, "best_model.pth")


@unittest.skipUnless(HAS_NUMPY, "NumPy 未安装")
class TestDataModules(unittest.TestCase):
    def test_pad_unpad_and_sliding_stitch(self) -> None:
        import numpy as np
        from gru_vit_sm.data.raster_io import (
            compute_window_coords,
            pad_data,
            stitch_windows,
            unpad_data,
        )

        arr = np.arange(130 * 170, dtype=np.float32).reshape(130, 170)
        padded = pad_data(arr, 144, 176, pad_value=np.nan)[0]
        coords = compute_window_coords(144, 176, crop_size=32, stride=16)
        self.assertEqual(len(coords), 8 * 10)

        patches = np.stack([padded[r : r + 32, c : c + 32] for r, c in coords], axis=0)
        stitched = stitch_windows(patches, coords, 144, 176)
        restored = unpad_data(stitched, 130, 170)
        np.testing.assert_allclose(restored, arr, atol=1e-5)

    def test_doy_sincos_encoding_and_stack_covariates(self) -> None:
        import numpy as np
        from gru_vit_sm.data.preprocessing import (
            build_time_encoding_channels,
            split_time_indices,
            stack_covariate_features,
        )

        # 验证跨年周期连续性：2017-01-01 与 2018-01-01 的 DOY 编码完全一致，且 sin^2 + cos^2 == 1
        tc = build_time_encoding_channels(400, start_date="2017-01-01", mode="doy_sincos")
        self.assertEqual(tc.shape, (400, 2, 1, 1))
        norms = tc[:, 0, 0, 0] ** 2 + tc[:, 1, 0, 0] ** 2
        np.testing.assert_allclose(norms, np.ones_like(norms), atol=1e-5)
        np.testing.assert_allclose(tc[0], tc[365], atol=1e-6)  # 同为 1 月 1 日 (DOY=1)

        t_steps, h, w = 20, 8, 10
        pet = np.ones((t_steps, h, w), dtype=np.float32)
        ndvi = np.ones((t_steps, h, w), dtype=np.float32) * 2
        precip = np.ones((t_steps, h, w), dtype=np.float32) * 3
        lc = np.ones((1, h, w), dtype=np.float32) * 4
        dsa = np.ones((3, h, w), dtype=np.float32) * 5
        lon = np.ones((1, h, w), dtype=np.float32) * 100
        lat = np.ones((1, h, w), dtype=np.float32) * 35

        stacked_doy = stack_covariate_features(
            pet, ndvi, lc, dsa, precip, lon, lat, t_steps, time_encoding_mode="doy_sincos"
        )
        self.assertEqual(stacked_doy.shape, (t_steps, 11, h, w))

        stacked_lin = stack_covariate_features(
            pet, ndvi, lc, dsa, precip, lon, lat, t_steps, time_encoding_mode="linear"
        )
        self.assertEqual(stacked_lin.shape, (t_steps, 10, h, w))

        tr, va, te = split_time_indices(100, 0.8, 0.1)
        self.assertEqual((len(tr), len(va), len(te)), (80, 10, 10))

    @unittest.skipUnless(HAS_SKLEARN, "scikit-learn 未安装")
    def test_preprocessor_preserves_target_nans(self) -> None:
        import numpy as np
        from gru_vit_sm.data.preprocessing import DataPreprocessor

        rng = np.random.default_rng(0)
        X = rng.normal(size=(10, 11, 30, 30)).astype(np.float32)
        X[0, 0, 0, 0] = np.nan
        y = rng.uniform(0.05, 0.45, size=(10, 1, 30, 30)).astype(np.float32)
        y[0, 0, 1, 1] = np.nan

        prep = DataPreprocessor(
            feature_names=[f"f{i}" for i in range(11)],
            orig_img_h=30,
            orig_img_w=30,
            padded_h=32,
            padded_w=32,
        )
        prep.fit(X, y)
        X_s = prep.transform_inputs(X)
        y_s = prep.transform_target(y)

        self.assertEqual(X_s.shape, (10, 11, 32, 32))
        self.assertTrue(np.isfinite(X_s).all())
        self.assertTrue(np.isnan(y_s[0, 0, 1, 1]))
        self.assertTrue(np.isnan(y_s[:, :, 30:, :]).all())

        y_inv = prep.inverse_transform_target(y_s[:, :, :30, :30])
        valid = np.isfinite(y)
        np.testing.assert_allclose(y_inv[valid], y[valid], atol=1e-5)

    @unittest.skipUnless(HAS_SKLEARN, "scikit-learn 未安装")
    def test_preprocessor_scaler_ignores_padding_zeros(self) -> None:
        """验证 StandardScaler 仅在未填充原始像元上拟合，且填充区在变换后严格为 0.0。"""
        import numpy as np
        from gru_vit_sm.data.preprocessing import DataPreprocessor

        rng = np.random.default_rng(123)
        X = (1000.0 + rng.normal(loc=0.0, scale=15.0, size=(6, 11, 20, 24))).astype(np.float32)
        y = rng.uniform(0.05, 0.45, size=(6, 1, 20, 24)).astype(np.float32)

        prep = DataPreprocessor(
            feature_names=[f"f{i}" for i in range(11)],
            orig_img_h=20,
            orig_img_w=24,
            padded_h=32,
            padded_w=32,
        )
        prep.fit(X, y)
        for c in range(11):
            expected_mean = float(np.mean(X[:, c, :, :]))
            expected_std = float(np.std(X[:, c, :, :]))
            self.assertAlmostEqual(float(prep.input_scalers[c].mean_[0]), expected_mean, places=3)
            self.assertAlmostEqual(float(prep.input_scalers[c].scale_[0]), expected_std, places=3)

        X_s = prep.transform_inputs(X)
        self.assertEqual(X_s.shape, (6, 11, 32, 32))
        np.testing.assert_array_equal(X_s[:, :, 20:, :], 0.0)
        np.testing.assert_array_equal(X_s[:, :, :, 24:], 0.0)

    def test_data_submodules_import_without_torch(self) -> None:
        """验证在无 torch 环境下仍可正常导入 raster_io 与 preprocessing 模块。"""
        import subprocess

        code = (
            "import sys; sys.modules['torch'] = None; "
            f"sys.path.insert(0, {str(SRC_DIR)!r}); "
            "import gru_vit_sm.data.raster_io; "
            "import gru_vit_sm.data.preprocessing; "
            "print('OK')"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("OK", res.stdout)


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "PyTorch 或 NumPy 未安装")
class TestDatasetAndModel(unittest.TestCase):
    def test_sliding_window_dataset_shapes(self) -> None:
        import numpy as np
        from gru_vit_sm.data.dataset import SpatioTemporalDataset

        x = np.arange(10 * 11 * 64 * 80, dtype=np.float32).reshape(10, 11, 64, 80)
        y = np.arange(10 * 1 * 64 * 80, dtype=np.float32).reshape(10, 1, 64, 80)

        ds = SpatioTemporalDataset(x, y, sequence_length=5, crop_size=32, stride=16, prediction_horizon=0)
        self.assertEqual(ds.num_time_samples, 6)
        self.assertEqual(ds.num_windows, 12)
        self.assertEqual(len(ds), 72)

        x_block, y_block = ds[0]
        self.assertEqual(tuple(x_block.shape), (5, 11, 32, 32))
        self.assertEqual(tuple(y_block.shape), (1, 32, 32))
        np.testing.assert_array_equal(y_block.numpy(), y[4, :, 0:32, 0:32])

    @unittest.skipUnless(HAS_VIT, "vit-pytorch 未安装")
    def test_vit_gru_32x32_patch4_forward(self) -> None:
        import torch
        from gru_vit_sm.models.vit_gru import ViT_GRU_Regressor

        model = ViT_GRU_Regressor(
            crop_height=32,
            crop_width=32,
            patch_size=4,
            num_channels=11,
            vit_dim=64,
            vit_depth=2,
            vit_heads=4,
            vit_mlp_dim=128,
            gru_hidden_dim=32,
            gru_num_layers=2,
            output_channels=1,
            dropout_rate=0.2,
        )
        dummy = torch.randn(4, 5, 11, 32, 32)
        out = model(dummy)
        self.assertEqual(tuple(out.shape), (4, 1, 32, 32))

    def test_cnn_5x5_forward_and_factory(self) -> None:
        import torch
        from gru_vit_sm.models import CNN_SM_Regressor, build_model

        cfg = ProjectConfig()
        cfg.model.arch = "cnn"
        cfg.model.spatial_mode = "full_frame"
        cfg.model.sequence_length = 1
        cfg.model.cnn_receptive_field = 5
        cfg.model.cnn_channels = [64, 128, 256, 512]
        cfg.validate()

        model = build_model(cfg, torch.device("cpu"))
        self.assertIsInstance(model, CNN_SM_Regressor)
        self.assertEqual(model.compute_receptive_field(), (5, 5))

        # 5D (B, S=1, C=11, H, W) 与 4D (B, C=11, H, W) 均保持原空间分辨率输出
        x_5d = torch.randn(2, 1, 11, 30, 40)
        x_4d = x_5d[:, 0]
        model.eval()
        with torch.no_grad():
            out_5d = model(x_5d)
            out_4d = model(x_4d)
        self.assertEqual(tuple(out_5d.shape), (2, 1, 30, 40))
        torch.testing.assert_close(out_5d, out_4d)

        # 同时兼容 S > 1 的多日通道堆叠模式
        model_s5 = CNN_SM_Regressor(num_channels=11, sequence_length=5, channels=(16, 32, 64), receptive_field=5)
        out_s5 = model_s5(torch.randn(2, 5, 11, 16, 20))
        self.assertEqual(tuple(out_s5.shape), (2, 1, 16, 20))

    def test_cnn_exact_5x5_receptive_field_autograd(self) -> None:
        """通过反向传播梯度严格证明：输出中心像元对 5×5 邻域内全部 25 像元敏感，对 5×5 之外所有像元梯度恒为 0。"""
        import torch
        import torch.nn as nn
        from gru_vit_sm.models import CNN_SM_Regressor

        # 1) 全正权重验证：5×5 内全部 25 个像元梯度严格 > 0，5×5 外严格 == 0
        model_pos = CNN_SM_Regressor(
            num_channels=11,
            sequence_length=1,
            channels=(16, 32, 64, 64),
            receptive_field=5,
            dropout_rate=0.0,
            padding_mode="zeros",
        )
        model_pos.eval()
        for m in model_pos.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.constant_(m.weight, 0.05)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
                m.running_mean.zero_()
                m.running_var.fill_(1.0)

        x = torch.ones(1, 1, 11, 15, 15, requires_grad=True)
        out = model_pos(x)
        cy, cx = 7, 7
        out[0, 0, cy, cx].backward()

        grad_map = x.grad[0, 0].abs().sum(dim=0)  # (15, 15)
        expected_support = torch.zeros((15, 15), dtype=torch.bool)
        expected_support[cy - 2 : cy + 3, cx - 2 : cx + 3] = True

        self.assertEqual(int(expected_support.sum().item()), 25)
        self.assertEqual(float(grad_map[~expected_support].max().item()), 0.0)
        self.assertGreater(float(grad_map[expected_support].min().item()), 0.0)

        # 2) 随机权重 + replicate 边界填充验证：5×5 之外梯度依然严格恒为 0，且兼容 BF16
        torch.manual_seed(42)
        model_rand = CNN_SM_Regressor(
            num_channels=11,
            sequence_length=1,
            channels=(16, 32, 64, 128),
            receptive_field=5,
            dropout_rate=0.0,
            padding_mode="replicate",
        )
        model_rand.eval()
        x2 = torch.randn(1, 1, 11, 15, 15, requires_grad=True)
        model_rand(x2)[0, 0, cy, cx].backward()
        grad_map2 = x2.grad[0, 0].abs().sum(dim=0)
        self.assertEqual(float(grad_map2[~expected_support].max().item()), 0.0)

        # 验证 replicate 自定义填充与 torch.nn.functional.pad 完全等价且支持 bfloat16
        import torch.nn.functional as F
        from gru_vit_sm.models.cnn import _SafeSpatialPad2d

        sample = torch.randn(2, 4, 7, 9)
        pad_layer = _SafeSpatialPad2d(pad=1, mode="replicate")
        torch.testing.assert_close(pad_layer(sample), F.pad(sample, (1, 1, 1, 1), mode="replicate"))
        out_bf16 = pad_layer(sample.to(torch.bfloat16))
        self.assertEqual(out_bf16.dtype, torch.bfloat16)
        self.assertEqual(tuple(out_bf16.shape), (2, 4, 9, 11))

    @unittest.skipUnless(HAS_SKLEARN, "scikit-learn 未安装")
    def test_cnn_end_to_end_cpu_train_eval_predict(self) -> None:
        """在轻量合成数据与 CPU 上验证 CNN 全幅训练、掩码验证、评估与直接整幅推理全流程。"""
        import numpy as np
        import torch
        from gru_vit_sm.data.dataset import FullFrameTemporalDataset, build_dataloaders
        from gru_vit_sm.data.preprocessing import DataPreprocessor, PreparedData
        from gru_vit_sm.evaluation.evaluator import evaluate_daily_r2, evaluate_loader
        from gru_vit_sm.inference.predictor import predict_full_frame
        from gru_vit_sm.models import build_model, load_model_weights
        from gru_vit_sm.training.trainer import Trainer

        rng = np.random.default_rng(7)
        t_total, c, h, w = 12, 11, 16, 20
        X_raw = rng.normal(size=(t_total, c, h, w)).astype(np.float32)
        y_raw = rng.uniform(0.05, 0.45, size=(t_total, 1, h, w)).astype(np.float32)
        y_raw[:, :, 0, 0] = np.nan  # 验证掩码 MSE 正确忽略 NaN

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = ProjectConfig()
            cfg.data.orig_img_h = h
            cfg.data.orig_img_w = w
            cfg.data.num_timesteps = t_total
            cfg.model.arch = "cnn"
            cfg.model.spatial_mode = "full_frame"
            cfg.model.sequence_length = 1
            cfg.model.cnn_receptive_field = 5
            cfg.model.cnn_channels = [16, 32, 32, 64]
            cfg.model.dropout_rate = 0.1
            cfg.train.batch_size = 4
            cfg.train.epochs = 2
            cfg.train.warmup_epochs = 1
            cfg.train.use_amp = False
            cfg.train.preload_to_gpu = False
            cfg.train.device = "cpu"
            cfg.output.output_dir = tmpdir
            cfg.output.checkpoint_dir = str(Path(tmpdir) / "checkpoints")
            cfg.output.evaluation_dir = str(Path(tmpdir) / "evaluation")
            cfg.output.prediction_dir = str(Path(tmpdir) / "predictions")
            cfg.output.figure_dir = str(Path(tmpdir) / "figures")
            cfg.validate()

            prep = DataPreprocessor(
                feature_names=cfg.feature_names,
                orig_img_h=h,
                orig_img_w=w,
                padded_h=cfg.padded_h,
                padded_w=cfg.padded_w,
            )
            prep.fit(X_raw[:8], y_raw[:8])
            X_tr = prep.transform_inputs(X_raw[:8])
            X_va = prep.transform_inputs(X_raw[8:10])
            X_te = prep.transform_inputs(X_raw[10:])
            y_tr = prep.transform_target(y_raw[:8])
            y_va = prep.transform_target(y_raw[8:10])
            y_te = prep.transform_target(y_raw[10:])

            # 校验 FullFrameTemporalDataset 形状
            ds_full = FullFrameTemporalDataset(X_tr, y_tr, sequence_length=1, prediction_horizon=0)
            self.assertEqual(len(ds_full), 8)
            xb, yb = ds_full[0]
            self.assertEqual(tuple(xb.shape), (1, c, h, w))
            self.assertEqual(tuple(yb.shape), (1, h, w))

            prepared = PreparedData(
                X_train=X_tr,
                y_train=y_tr,
                X_val=X_va,
                y_val=y_va,
                X_test=X_te,
                y_test=y_te,
                all_inputs_scaled=np.concatenate([X_tr, X_va, X_te], axis=0),
                sm_target_raw=y_raw,
                train_indices=np.arange(0, 8),
                val_indices=np.arange(8, 10),
                test_indices=np.arange(10, 12),
                preprocessor=prep,
                transform=None,
                crs=None,
                ref_tif_path=Path(tmpdir),
                feature_names=cfg.feature_names,
            )

            device = torch.device("cpu")
            # 验证选择性仅构建 train/val 划分（节省内存/显存）
            train_loaders = build_dataloaders(prepared, cfg, device=device, splits=("train", "val"))
            self.assertIsNotNone(train_loaders["train"])
            self.assertIsNotNone(train_loaders["val"])
            self.assertIsNone(train_loaders["test"])

            model = build_model(cfg, device)
            trainer = Trainer(model=model, cfg=cfg, device=device)
            res = trainer.fit(train_loaders["train"], train_loaders["val"])
            self.assertTrue(res.best_model_path.exists())
            self.assertTrue(np.isfinite(res.best_val_loss))

            # 权重重载 + test 评估 + 逐日 R² + 全幅直接推理
            model2 = build_model(cfg, device)
            load_model_weights(model2, res.best_model_path, device)
            eval_loaders = build_dataloaders(prepared, cfg, device=device, splits=("test",))
            metrics = evaluate_loader(model2, eval_loaders["test"], device, preprocessor=prep, split_name="test")
            self.assertTrue(np.isfinite(metrics["orig_rmse"]))

            df_r2 = evaluate_daily_r2(
                model=model2,
                all_inputs_scaled=prepared.all_inputs_scaled,
                sm_target_raw=prepared.sm_target_raw,
                split_indices=prepared.test_indices,
                sequence_length=cfg.model.sequence_length,
                prediction_horizon=cfg.model.prediction_horizon,
                crop_size=cfg.model.crop_size,
                stride=cfg.model.stride,
                batch_size=cfg.train.batch_size,
                preprocessor=prep,
                device=device,
                split_name="test",
                use_sliding_window=cfg.use_sliding_window,
            )
            self.assertEqual(len(df_r2), 2)

            pred_map = predict_full_frame(
                model=model2,
                input_seq=prepared.all_inputs_scaled[10:11],
                crop_size=cfg.model.crop_size,
                stride=cfg.model.stride,
                batch_size=cfg.train.batch_size,
                device=device,
                use_sliding_window=cfg.use_sliding_window,
            )
            self.assertEqual(pred_map.shape, (h, w))
            self.assertTrue(np.isfinite(pred_map).all())

    def test_gru_standalone_forward_equivalence_and_factory(self) -> None:
        import torch
        from gru_vit_sm.models import GRU_SM_Regressor, build_model, count_trainable_parameters

        cfg = ProjectConfig()
        cfg.model.arch = "gru"
        cfg.model.spatial_mode = "full_frame"
        cfg.model.sequence_length = 10
        cfg.model.gru_hidden_dim = 64
        cfg.model.gru_num_layers = 2
        cfg.model.dropout_rate = 0.2
        cfg.validate()

        model = build_model(cfg, torch.device("cpu"))
        self.assertIsInstance(model, GRU_SM_Regressor)
        # 2 层 GRU (input=11, hidden=64) + Linear(64, 1)
        expected_params = (
            3 * (11 * 64 + 64 * 64 + 64 + 64)
            + 3 * (64 * 64 + 64 * 64 + 64 + 64)
            + (64 * 1 + 1)
        )
        self.assertEqual(count_trainable_parameters(model), expected_params)

        model.eval()
        x_5d = torch.randn(2, 10, 11, 5, 6)
        with torch.no_grad():
            out_5d = model(x_5d)
            # 校验 5D 输出与逐像元 3D 调用严格等价
            pixel_seq = x_5d[1, :, :, 3, 4].unsqueeze(0)  # (1, 10, 11)
            out_3d = model(pixel_seq)
        self.assertEqual(tuple(out_5d.shape), (2, 1, 5, 6))
        self.assertEqual(tuple(out_3d.shape), (1, 1))
        torch.testing.assert_close(out_5d[1, :, 3, 4], out_3d[0])

    def test_vit_standalone_forward_param_count_and_factory(self) -> None:
        import torch
        from gru_vit_sm.models import ViT_SM_Regressor, build_model, count_trainable_parameters

        cfg = ProjectConfig()
        cfg.model.arch = "vit"
        cfg.model.spatial_mode = "full_frame"
        cfg.model.sequence_length = 1
        cfg.model.patch_size = 16
        cfg.model.vit_dim = 32
        cfg.model.vit_depth = 2
        cfg.model.vit_heads = 4
        cfg.model.vit_mlp_dim = 2048
        cfg.model.dropout_rate = 0.1
        cfg.validate()

        model = build_model(cfg, torch.device("cpu"))
        self.assertIsInstance(model, ViT_SM_Regressor)
        # 校验 full_frame + patch_size=16 (9×11=99 patches, 4 级 PixelShuffle) 解析参数量 385,505
        self.assertEqual(count_trainable_parameters(model), 385505)
        self.assertEqual(model.num_patches, 99)

        model.eval()
        x_5d = torch.randn(2, 1, 11, 144, 176)
        x_4d = x_5d[:, 0]
        with torch.no_grad():
            out_5d = model(x_5d)
            out_4d = model(x_4d)
        self.assertEqual(tuple(out_5d.shape), (2, 1, 144, 176))
        torch.testing.assert_close(out_5d, out_4d)

        # 校验 configs/vit.yaml 滑窗配置 (32×32, stride=16, patch_size=8, mlp_dim=256)
        cfg_sw = ProjectConfig()
        cfg_sw.model.arch = "vit"
        cfg_sw.model.spatial_mode = "sliding_window"
        cfg_sw.model.crop_size = 32
        cfg_sw.model.stride = 16
        cfg_sw.model.sequence_length = 1
        cfg_sw.model.patch_size = 8
        cfg_sw.model.vit_dim = 32
        cfg_sw.model.vit_depth = 2
        cfg_sw.model.vit_heads = 4
        cfg_sw.model.vit_mlp_dim = 256
        cfg_sw.model.dropout_rate = 0.1
        cfg_sw.validate()
        model_sw = build_model(cfg_sw, torch.device("cpu"))
        self.assertEqual(model_sw.num_patches, 16)
        self.assertEqual(count_trainable_parameters(model_sw), 78081)
        out_sw = model_sw(torch.randn(2, 1, 11, 32, 32))
        self.assertEqual(tuple(out_sw.shape), (2, 1, 32, 32))

    @unittest.skipUnless(HAS_SKLEARN, "scikit-learn 未安装")
    def test_gru_and_vit_end_to_end_cpu_train_eval_predict(self) -> None:
        """在轻量合成数据与 CPU 上验证独立 GRU（全幅）与独立 ViT（全幅及滑窗）端到端流程。"""
        import numpy as np
        import torch
        from gru_vit_sm.data.dataset import build_dataloaders
        from gru_vit_sm.data.preprocessing import DataPreprocessor, PreparedData
        from gru_vit_sm.evaluation.evaluator import evaluate_daily_r2, evaluate_loader
        from gru_vit_sm.inference.predictor import predict_full_frame
        from gru_vit_sm.models import build_model, load_model_weights
        from gru_vit_sm.training.trainer import Trainer

        rng = np.random.default_rng(13)
        t_total, c, h, w = 14, 11, 20, 26
        X_raw = rng.normal(size=(t_total, c, h, w)).astype(np.float32)
        y_raw = rng.uniform(0.05, 0.45, size=(t_total, 1, h, w)).astype(np.float32)
        y_raw[:, :, 0, 0] = np.nan

        cases = [
            ("gru", 3, 1, 20, 26, "full_frame"),
            ("vit", 1, 16, 32, 32, "full_frame"),
            ("vit", 1, 8, 32, 32, "sliding_window"),
        ]
        for arch, seq_len, patch_size, exp_pad_h, exp_pad_w, spatial_mode in cases:
            with self.subTest(arch=arch, spatial_mode=spatial_mode), tempfile.TemporaryDirectory() as tmpdir:
                cfg = ProjectConfig()
                cfg.data.orig_img_h = h
                cfg.data.orig_img_w = w
                cfg.data.num_timesteps = t_total
                cfg.model.arch = arch
                cfg.model.spatial_mode = spatial_mode
                cfg.model.crop_size = 32
                cfg.model.stride = 16
                cfg.model.sequence_length = seq_len
                cfg.model.patch_size = patch_size
                cfg.model.gru_hidden_dim = 16
                cfg.model.gru_num_layers = 2
                cfg.model.vit_dim = 16
                cfg.model.vit_heads = 4
                cfg.model.vit_depth = 1
                cfg.model.vit_mlp_dim = 32
                cfg.model.dropout_rate = 0.1
                cfg.train.batch_size = 2
                cfg.train.epochs = 1
                cfg.train.warmup_epochs = 1
                cfg.train.use_amp = False
                cfg.train.preload_to_gpu = False
                cfg.train.device = "cpu"
                cfg.output.output_dir = tmpdir
                cfg.output.checkpoint_dir = str(Path(tmpdir) / "checkpoints")
                cfg.output.evaluation_dir = str(Path(tmpdir) / "evaluation")
                cfg.output.prediction_dir = str(Path(tmpdir) / "predictions")
                cfg.output.figure_dir = str(Path(tmpdir) / "figures")
                cfg.validate()
                self.assertEqual((cfg.padded_h, cfg.padded_w), (exp_pad_h, exp_pad_w))

                prep = DataPreprocessor(
                    feature_names=cfg.feature_names,
                    orig_img_h=h,
                    orig_img_w=w,
                    padded_h=cfg.padded_h,
                    padded_w=cfg.padded_w,
                )
                prep.fit(X_raw[:8], y_raw[:8])
                X_tr = prep.transform_inputs(X_raw[:8])
                X_va = prep.transform_inputs(X_raw[8:11])
                X_te = prep.transform_inputs(X_raw[11:])
                y_tr = prep.transform_target(y_raw[:8])
                y_va = prep.transform_target(y_raw[8:11])
                y_te = prep.transform_target(y_raw[11:])

                prepared = PreparedData(
                    X_train=X_tr,
                    y_train=y_tr,
                    X_val=X_va,
                    y_val=y_va,
                    X_test=X_te,
                    y_test=y_te,
                    all_inputs_scaled=np.concatenate([X_tr, X_va, X_te], axis=0),
                    sm_target_raw=y_raw,
                    train_indices=np.arange(0, 8),
                    val_indices=np.arange(8, 11),
                    test_indices=np.arange(11, 14),
                    preprocessor=prep,
                    transform=None,
                    crs=None,
                    ref_tif_path=Path(tmpdir),
                    feature_names=cfg.feature_names,
                )

                device = torch.device("cpu")
                loaders = build_dataloaders(prepared, cfg, device=device, splits=("train", "val"))
                model = build_model(cfg, device)
                res = Trainer(model=model, cfg=cfg, device=device).fit(loaders["train"], loaders["val"])
                self.assertTrue(res.best_model_path.exists())
                self.assertTrue(np.isfinite(res.best_val_loss))

                model2 = build_model(cfg, device)
                load_model_weights(model2, res.best_model_path, device)
                eval_loaders = build_dataloaders(prepared, cfg, device=device, splits=("test",))
                metrics = evaluate_loader(model2, eval_loaders["test"], device, preprocessor=prep, split_name="test")
                self.assertTrue(np.isfinite(metrics["orig_rmse"]))

                df_r2 = evaluate_daily_r2(
                    model=model2,
                    all_inputs_scaled=prepared.all_inputs_scaled,
                    sm_target_raw=prepared.sm_target_raw,
                    split_indices=prepared.test_indices,
                    sequence_length=cfg.model.sequence_length,
                    prediction_horizon=cfg.model.prediction_horizon,
                    crop_size=cfg.model.crop_size,
                    stride=cfg.model.stride,
                    batch_size=cfg.train.batch_size,
                    preprocessor=prep,
                    device=device,
                    split_name="test",
                    use_sliding_window=cfg.use_sliding_window,
                )
                self.assertEqual(len(df_r2), 3)

                pred_map = predict_full_frame(
                    model=model2,
                    input_seq=prepared.all_inputs_scaled[11 - seq_len + 1 : 12],
                    crop_size=cfg.model.crop_size,
                    stride=cfg.model.stride,
                    batch_size=cfg.train.batch_size,
                    device=device,
                    use_sliding_window=cfg.use_sliding_window,
                )
                self.assertEqual(pred_map.shape, (exp_pad_h, exp_pad_w))
                self.assertTrue(np.isfinite(pred_map).all())


if __name__ == "__main__":
    unittest.main()
