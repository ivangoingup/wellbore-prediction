from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from alignment_data import (
    ALIGNMENT_CHANNELS,
    AlignmentConfig,
    build_alignment_example_from_paths,
    load_alignment_example,
    save_alignment_example,
)
from alignment_augmentation import (
    AlignmentAugmentationConfig,
    augment_alignment_example,
)
from alignment_particle_filter import (
    ParticleFilterConfig,
    ParticleFilterResult,
    TransitionPrior,
    _z_offset as particle_z_offset,
    particle_filter_ffbsi,
)
from alignment_winner_features import (
    FEATURE_FAMILY_CHANNELS,
    WinnerFeatureConfig,
    XYNeighborResult,
    _solve_wls,
    augment_with_particle_posterior,
    augment_with_xy_neighbor,
)
from alignment_conditional_ensemble import (
    _fit_simplex_weights,
    blend_family_probabilities,
    fit_routing_policy,
)
from gr_canonicalization import canonicalize_gr_pair
from alignment_structural import (
    ALL_ALIGNMENT_CHANNELS,
    STRUCTURAL_ALIGNMENT_CHANNELS,
    augment_with_structural_prior,
)
from alignment_local_structural import (
    ALL_LOCAL_ALIGNMENT_CHANNELS,
    LOCAL_STRUCTURAL_ALIGNMENT_CHANNELS,
    LocalPriorPrediction,
    augment_with_local_structural_prediction,
)
from structural_convnet import (
    BlockMaskDataset,
    ConvSurfaceConfig,
    RasterConfig,
    SurfaceRaster,
    StructuralInpaintingUNet,
    bilinear_sample,
)
from local_structural_convnet import (
    LOCAL_INPUT_CHANNELS,
    LocalModelConfig,
    LocalStructuralUNet,
    local_structural_loss,
)
from catboost_alignment import (
    DecoderConfig,
    SamplingConfig,
    decode_viterbi_path,
    sampled_training_rows,
    scores_to_probability,
)
from catboost_alignment_v2 import (
    V2Config,
    build_well_context,
    candidate_feature_matrix,
    v2_feature_names,
)

try:
    import torch

    from alignment_convnext_unet import AlignmentConvNeXtUNet
    from alignment_unet import (
        AlignmentUNet,
        ModelEMA,
        UNetConfig,
        _seed_everything,
        alignment_loss,
        build_alignment_model,
        build_cache,
    )
except ImportError:
    torch = None


class CanonicalGRTests(unittest.TestCase):
    def test_calibration_uses_no_horizontal_target(self):
        tvt = np.arange(0.0, 200.5, 0.5)
        type_gr = 60.0 + 20.0 * np.sin(tvt / 11.0)
        horizontal_tvt = np.linspace(20.0, 180.0, 600)
        sampled = np.interp(horizontal_tvt, tvt, type_gr)
        horizontal = pd.DataFrame(
            {
                "GR": 1.8 * sampled + 12.0,
                "TVT_input": np.where(np.arange(600) < 300, horizontal_tvt, np.nan),
                "TVT": horizontal_tvt,
            }
        )
        typewell = pd.DataFrame({"TVT": tvt, "GR": type_gr})
        first = canonicalize_gr_pair(horizontal, typewell)
        horizontal.loc[300:, "TVT"] = 1_000_000.0
        second = canonicalize_gr_pair(horizontal, typewell)
        np.testing.assert_allclose(first.typewell_calibrated, second.typewell_calibrated)
        self.assertGreater(first.metadata["n_calibration_bins"], 20)
        self.assertFalse(first.metadata["used_fallback"])


class AlignmentDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parent
        cls.horizontal = cls.root / "train/000d7d20__horizontal_well.csv"
        cls.typewell = cls.root / "train/000d7d20__typewell.csv"

    def test_real_example_geometry_and_soft_targets(self):
        if not self.horizontal.exists():
            self.skipTest("sample train data is unavailable")
        config = AlignmentConfig()
        example = build_alignment_example_from_paths(self.horizontal, self.typewell, config)
        self.assertEqual(
            example.image.shape,
            (len(ALIGNMENT_CHANNELS), config.horizontal_bins, config.tvt_bins),
        )
        active = example.loss_weight > 0
        self.assertTrue(active.any())
        np.testing.assert_allclose(
            example.target_distribution[active].sum(axis=1), 1.0, atol=2e-6
        )
        self.assertEqual(example.ps_bin, config.visible_bins - 1)

    def test_cache_round_trip(self):
        if not self.horizontal.exists():
            self.skipTest("sample train data is unavailable")
        example = build_alignment_example_from_paths(self.horizontal, self.typewell)
        with tempfile.TemporaryDirectory() as directory:
            path = save_alignment_example(example, Path(directory) / "example.npz")
            restored = load_alignment_example(path)
        self.assertEqual(restored.well_id, example.well_id)
        self.assertEqual(restored.image.shape, example.image.shape)
        np.testing.assert_allclose(restored.loss_weight, example.loss_weight)
        np.testing.assert_allclose(restored.image, example.image, atol=1e-3)

    def test_winner_pf_and_xy_channels_are_early_inputs(self):
        if not self.horizontal.exists():
            self.skipTest("sample train data is unavailable")
        horizontal = pd.read_csv(self.horizontal).sort_values("MD").reset_index(drop=True)
        example = build_alignment_example_from_paths(self.horizontal, self.typewell)
        surface = horizontal["TVT"].to_numpy(dtype=float) + horizontal["Z"].to_numpy(dtype=float)
        surface -= surface[example.ps_index]
        count = len(horizontal)
        xy = XYNeighborResult(
            surface_relative=surface.astype(np.float32),
            neighbor_spread_ft=np.full(count, 100.0, dtype=np.float32),
            neighbor_ds_spread_ft=np.full(count, 0.01, dtype=np.float32),
            radial_extrapolation=np.full(count, 0.5, dtype=np.float32),
            neighbor_distance_ft=np.full(count, 250.0, dtype=np.float32),
            path_alignment=np.full(count, 0.9, dtype=np.float32),
            prefix_weight_ratio=np.full(count, 0.2, dtype=np.float32),
        )
        augmented = augment_with_xy_neighbor(example, horizontal, xy)
        heatmap = example.target_distribution.copy()
        empty = heatmap.sum(axis=1) == 0
        heatmap[empty] = 1.0 / heatmap.shape[1]
        path = np.nan_to_num(example.true_tvt_relative, nan=0.0)
        particle = ParticleFilterResult(
            relative_path=path,
            uncertainty=np.ones_like(path),
            heatmap=heatmap,
            update_bins=np.array([example.ps_bin], dtype=np.int64),
            effective_sample_size=np.array([32.0], dtype=np.float32),
            profile="synthetic",
        )
        augmented = augment_with_particle_posterior(augmented, particle)
        self.assertEqual(augmented.image.shape[0], len(FEATURE_FAMILY_CHANNELS["xy_pf"]))
        self.assertEqual(
            augmented.calibration_metadata["alignment_channels"],
            list(FEATURE_FAMILY_CHANNELS["xy_pf"]),
        )
        self.assertTrue(np.isfinite(augmented.image).all())

    def test_regularized_xy_wls_recovers_plane(self):
        rng = np.random.default_rng(7)
        dxy = rng.normal(size=(2, 200, 2))
        beta = np.array([0.025, -0.04])
        ds = dxy @ beta
        fallback = np.broadcast_to(beta, (2, 200, 2))
        equations = np.concatenate([dxy, ds[..., None], fallback], axis=2)
        weights = np.ones((2, 200), dtype=float)
        predicted = _solve_wls(
            weights,
            equations,
            WinnerFeatureConfig(
                wls_ridge_fraction=0.0,
                wls_robust_mode="tukey",
                wls_robust_iterations=1,
            ),
        )
        np.testing.assert_allclose(predicted, np.broadcast_to(beta, (2, 2)), atol=1e-5)

    def test_quality_router_switches_to_no_xy_tail(self):
        rows = []
        for index in range(20):
            value = float(index + 1)
            rows.append(
                {
                    "well_id": f"w{index:02d}",
                    "role": "validation",
                    "xy_mean_neighbor_distance_ft": value,
                    "xy_p10_neighbor_distance_ft": value,
                    "xy_mean_prefix_weight_ratio": value / 20.0,
                    "xy_mean_radial_extrapolation": value / 2.0,
                    "xy_mean_path_misalignment": value / 20.0,
                }
            )
        policy = fit_routing_policy(pd.DataFrame(rows), unreliable_fraction=0.10)
        low = rows[0]
        high = rows[-1]
        self.assertTrue(policy.is_xy_reliable(low))
        self.assertFalse(policy.is_xy_reliable(high))
        route, weights = policy.selected_weights(high)
        self.assertEqual(route, "no_xy")
        self.assertEqual(weights["xy_pf_0803"], 0.0)
        first = np.full((3, 4), 0.25, dtype=np.float32)
        second = np.zeros((3, 4), dtype=np.float32)
        second[:, 0] = 1.0
        blended, effective = blend_family_probabilities(
            {"a": first, "b": second}, {"a": 1.0, "b": 3.0}
        )
        np.testing.assert_allclose(blended.sum(axis=1), 1.0)
        self.assertAlmostEqual(effective["b"], 0.75)

    def test_oof_weight_calibration_recovers_convex_mixture(self):
        rng = np.random.default_rng(19)
        first = rng.normal(size=(12, 9))
        second = rng.normal(size=(12, 9))
        prediction = np.stack([first, second], axis=-1)
        truth = 0.2 * first + 0.8 * second
        weights = _fit_simplex_weights(
            prediction,
            truth,
            np.ones_like(truth),
            np.ones_like(truth, dtype=bool),
            ridge=0.0,
        )
        np.testing.assert_allclose(weights, [0.2, 0.8], atol=1e-6)

    def test_structural_prior_uses_top_minus_z_sign(self):
        if not self.horizontal.exists():
            self.skipTest("sample train data is unavailable")
        from structural_model import FORMATION_TOPS

        horizontal = pd.read_csv(self.horizontal)
        example = build_alignment_example_from_paths(self.horizontal, self.typewell)

        class MarkerOracle:
            class config:
                max_query_distance_ft = 15000.0

            def predict_all(self, x, y, exclude_well_id=None):
                # Интерполируем отложенные колонки маркеров по X. Этот синтетический
                # оракул проверяет геометрию/знак каналов, а не интерполятор IDW.
                order = np.argsort(horizontal["X"].to_numpy())
                source_x = horizontal["X"].to_numpy()[order]
                return {
                    formation: np.interp(x, source_x, horizontal[formation].to_numpy()[order])
                    for formation in FORMATION_TOPS
                    if formation in horizontal
                }

            def nearest_control_distance(self, x, y, exclude_well_id=None):
                return {"oracle": np.zeros(len(x), dtype=float)}

        augmented = augment_with_structural_prior(example, horizontal, MarkerOracle())
        self.assertEqual(augmented.image.shape[0], len(ALL_ALIGNMENT_CHANNELS))
        coverage = augmented.image[
            len(ALIGNMENT_CHANNELS) + STRUCTURAL_ALIGNMENT_CHANNELS.index("structural_coverage"),
            :,
            0,
        ]
        self.assertGreater(float(coverage[example.bin_valid].mean()), 0.9)

    def test_local_structural_prediction_alignment_channels(self):
        if not self.horizontal.exists():
            self.skipTest("sample train data is unavailable")
        example = build_alignment_example_from_paths(self.horizontal, self.typewell)
        count = len(example.bin_valid)
        prior = np.linspace(-10.0, 15.0, count, dtype=np.float32)
        prior -= prior[example.ps_bin]
        prediction = LocalPriorPrediction(
            well_id=example.well_id,
            prior_relative=prior,
            plane_prior_relative=prior,
            formation_delta_top=np.repeat(prior[None], 6, axis=0),
            formation_spread=np.full(count, 2.0, dtype=np.float32),
            distance_ft=np.full(count, 2500.0, dtype=np.float32),
            control_coverage=np.full(count, 0.75, dtype=np.float32),
            bin_md=example.bin_md.copy(),
            ps_bin=example.ps_bin,
        )
        augmented = augment_with_local_structural_prediction(example, prediction)
        self.assertEqual(augmented.image.shape[0], len(ALL_LOCAL_ALIGNMENT_CHANNELS))
        channel = augmented.image[
            len(ALIGNMENT_CHANNELS)
            + LOCAL_STRUCTURAL_ALIGNMENT_CHANNELS.index("local_structural_prior_relative"),
            :,
            0,
        ]
        self.assertAlmostEqual(float(channel[example.ps_bin]), 0.0, places=6)
        self.assertTrue(np.isfinite(augmented.image).all())

    def test_catboost_candidate_sampling_builds_ranking_queries(self):
        if not self.horizontal.exists():
            self.skipTest("sample train data is unavailable")
        example = build_alignment_example_from_paths(self.horizontal, self.typewell)
        matrix, target, groups, weights = sampled_training_rows(
            example,
            SamplingConfig(candidates_per_bin=20, near_radius_bins=3, seed=7),
        )
        self.assertEqual(len(matrix), len(target))
        self.assertEqual(len(target), len(groups))
        self.assertEqual(len(target), len(weights))
        self.assertGreater(len(np.unique(groups)), 10)
        self.assertTrue(np.all((target >= 0.0) & (target <= 1.0)))
        for group in np.unique(groups)[:10]:
            self.assertGreater(float(target[groups == group].max()), 0.8)

    def test_catboost_viterbi_decoder_follows_non_monotone_path(self):
        if not self.horizontal.exists():
            self.skipTest("sample train data is unavailable")
        config = AlignmentConfig(
            visible_samples=32,
            target_samples=160,
            horizontal_bin_samples=32,
            tvt_radius_ft=10.0,
            tvt_step_ft=0.5,
        )
        example = build_alignment_example_from_paths(
            self.horizontal, self.typewell, config
        )
        probability = np.full(
            example.target_distribution.shape, 1e-5, dtype=np.float32
        )
        target_bins = np.flatnonzero(example.bin_valid & example.bin_is_target)
        desired = np.array([0.5, 1.5, 2.0, 1.0, -0.5], dtype=float)[: len(target_bins)]
        for bin_index, value in zip(target_bins, desired):
            state = int(np.argmin(np.abs(example.relative_tvt_grid - value)))
            probability[bin_index, state] = 1.0
        probability = scores_to_probability(np.log(probability))
        decoded, uncertainty = decode_viterbi_path(
            probability,
            example,
            DecoderConfig(transition_weight=0.05, max_step_ft=4.0),
        )
        np.testing.assert_allclose(decoded[target_bins[: len(desired)]], desired, atol=0.5)
        self.assertTrue(np.isfinite(uncertainty).all())

    def test_catboost_v2_spatial_context_uses_no_hidden_target(self):
        if not self.horizontal.exists():
            self.skipTest("sample train data is unavailable")
        horizontal = pd.read_csv(self.horizontal)
        example = build_alignment_example_from_paths(self.horizontal, self.typewell)
        first = build_well_context(example, horizontal)
        horizontal.loc[example.ps_index + 1 :, "TVT"] = 1_000_000.0
        second = build_well_context(example, horizontal)
        np.testing.assert_allclose(first.tangent_dx_dmd, second.tangent_dx_dmd)
        np.testing.assert_allclose(first.tangent_dy_dmd, second.tangent_dy_dmd)
        np.testing.assert_allclose(first.tangent_dz_dmd, second.tangent_dz_dmd)
        self.assertEqual(first.ps_x_million, second.ps_x_million)
        config = V2Config()
        candidates = np.array([0, 100, 200, 300], dtype=int)
        matrix = candidate_feature_matrix(
            example, first, example.ps_bin, candidates, config
        )
        self.assertEqual(matrix.shape, (len(candidates), len(v2_feature_names(config))))
        self.assertTrue(np.isfinite(matrix).all())
        self.assertNotIn("candidate_index_position", v2_feature_names(config))

    @unittest.skipUnless(torch is not None, "PyTorch is not installed")
    def test_written_manifest_is_reusable(self):
        if not self.horizontal.exists():
            self.skipTest("sample train data is unavailable")
        with tempfile.TemporaryDirectory() as directory:
            build_cache(
                self.root / "train",
                directory,
                well_ids=["000d7d20"],
                force=True,
            )
            # Регрессионный тест: после цикла записи/чтения JSON кортежи dataclass
            # в памяти становятся списками и не должны давать ложное несовпадение.
            build_cache(
                self.root / "train",
                directory,
                well_ids=["000d7d20"],
                force=False,
            )

    def test_winner_lite_augmentation_preserves_surface_geometry(self):
        if not self.horizontal.exists():
            self.skipTest("sample train data is unavailable")
        example = build_alignment_example_from_paths(self.horizontal, self.typewell)
        augmented = augment_alignment_example(
            example,
            AlignmentAugmentationConfig(
                enabled=True,
                z_shift_probability=1.0,
                gr_affine_probability=1.0,
                channel_mask_probability=0.0,
                typewell_mask_probability=0.0,
                tail_crop_probability=0.0,
                bootstrap_block_min=2,
                bootstrap_block_max=6,
            ),
            np.random.default_rng(7),
        )
        self.assertEqual(augmented["image"].shape, example.image.shape)
        self.assertTrue(np.isfinite(augmented["image"]).all())
        active = example.bin_valid & example.bin_is_target
        np.testing.assert_allclose(
            augmented["target"][active].sum(axis=1), 1.0, atol=2e-6
        )
        changed = active & (
            np.abs(
                augmented["true_tvt_relative"] - example.true_tvt_relative
            )
            > 1e-5
        )
        self.assertTrue(changed.any())
        old_surface = example.true_tvt_relative + particle_z_offset(example)
        grid = example.relative_tvt_grid.astype(float)
        radius = max(abs(float(grid[0])), abs(float(grid[-1])))
        zero_index = int(np.argmin(np.abs(grid)))
        new_z = (
            augmented["image"][
                ALIGNMENT_CHANNELS.index("z_diff_flat_surface"), :, zero_index
            ]
            * radius
            - float(grid[zero_index])
        )
        np.testing.assert_allclose(
            augmented["true_tvt_relative"][changed] + new_z[changed],
            old_surface[changed],
            atol=2e-4,
        )

    def test_particle_filter_ffbsi_returns_normalized_posterior(self):
        if not self.horizontal.exists():
            self.skipTest("sample train data is unavailable")
        example = build_alignment_example_from_paths(self.horizontal, self.typewell)
        prior = TransitionPrior(
            block_bins=2,
            rho=0.45,
            regular_residuals=np.array([-0.5, 0.0, 0.5]),
            jump_residuals=np.array([-8.0, 8.0]),
            regular_mean=0.0,
            regular_sigma=0.8,
            jump_mean=0.0,
            jump_sigma=8.0,
            jump_probability=0.02,
        )
        result = particle_filter_ffbsi(
            example,
            prior,
            ParticleFilterConfig(
                name="test",
                particles=32,
                trajectories=8,
                block_bins=2,
            ),
            seed=11,
        )
        target = example.bin_valid & example.bin_is_target
        self.assertEqual(result.heatmap.shape, example.target_distribution.shape)
        self.assertTrue(np.isfinite(result.relative_path[target]).all())
        np.testing.assert_allclose(result.heatmap[target].sum(axis=1), 1.0, atol=2e-6)
        self.assertAlmostEqual(float(result.relative_path[example.ps_bin]), 0.0)
        self.assertTrue(np.all(result.effective_sample_size > 0.0))
        self.assertTrue(np.all(result.effective_sample_size <= 32.0 + 1e-5))


class StructuralConvNetDataTests(unittest.TestCase):
    def test_bilinear_sampling_reproduces_plane(self):
        y, x = np.mgrid[0:4, 0:5]
        surface = (2.0 * x + 3.0 * y)[None]
        sampled = bilinear_sample(
            surface,
            np.array([0.25, 0.75]),
            np.array([0.50, 0.25]),
            (0.0, 1.0, 0.0, 1.0),
        )
        np.testing.assert_allclose(sampled[0], [6.5, 8.25])

    @unittest.skipUnless(torch is not None, "PyTorch is not installed")
    def test_block_mask_never_leaks_hidden_controls(self):
        shape = (6, 24, 32)
        observed = np.ones(shape, dtype=bool)
        values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        raster = SurfaceRaster(
            bounds=(0.0, 1.0, 0.0, 1.0),
            observed_values=values,
            observed_mask=observed,
            polynomial_prior=np.zeros(shape, dtype=np.float32),
            residual_scale=np.ones(6, dtype=np.float32),
            polynomial_coefficients=np.zeros((6, 6), dtype=float),
        )
        dataset = BlockMaskDataset(
            raster,
            RasterConfig(
                width=32,
                height=24,
                min_block_pixels=4,
                max_block_pixels=8,
                min_blocks=1,
                max_blocks=1,
            ),
            length=1,
            seed=7,
        )
        item = dataset[0]
        hidden = item["hidden_mask"].numpy().astype(bool)
        context = item["context_mask"].numpy().astype(bool)
        self.assertTrue(hidden.any())
        self.assertFalse((hidden & context).any())
        self.assertEqual(tuple(item["input"].shape), (15, 24, 32))

    @unittest.skipUnless(torch is not None, "PyTorch is not installed")
    def test_structural_unet_output_geometry(self):
        model = StructuralInpaintingUNet(
            ConvSurfaceConfig(base_channels=4, levels=2)
        )
        output = model(torch.randn(2, 15, 24, 32))
        self.assertEqual(tuple(output.shape), (2, 6, 24, 32))

    @unittest.skipUnless(torch is not None, "PyTorch is not installed")
    def test_local_structural_unet_path_loss(self):
        batch_size, query_count = 2, 20
        model = LocalStructuralUNet(LocalModelConfig(base_channels=4, levels=2))
        network_input = torch.randn(batch_size, len(LOCAL_INPUT_CHANNELS), 24, 24)
        query_grid = torch.zeros(batch_size, query_count, 2)
        query_grid[:, :, 0] = torch.linspace(-0.5, 0.5, query_count)
        batch = {
            "input": network_input,
            "query_grid": query_grid,
            "plane_delta_top": torch.zeros(batch_size, 6, query_count),
            "residual_scale": torch.ones(batch_size, 6),
            "target_delta_top": torch.zeros(batch_size, 6, query_count),
            "target_formation_valid": torch.ones(batch_size, 6, query_count, dtype=torch.bool),
            "delta_z": torch.zeros(batch_size, query_count),
            "true_tvt_relative": torch.zeros(batch_size, query_count),
            "query_valid": torch.ones(batch_size, query_count, dtype=torch.bool),
            "bin_is_target": torch.ones(batch_size, query_count, dtype=torch.bool),
            "row_count": torch.ones(batch_size, query_count),
            "ps_bin": torch.tensor([5, 5]),
        }
        output = model(network_input)
        self.assertEqual(tuple(output.shape), (batch_size, 6, 24, 24))
        loss, parts = local_structural_loss(output, batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(torch.isfinite(value) for value in parts.values()))


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class AlignmentUNetTests(unittest.TestCase):
    def test_numpy_integer_seed_is_supported(self):
        _seed_everything(np.int64(42))

    def test_model_ema_smooths_parameters_and_copies_buffers(self):
        model = torch.nn.BatchNorm1d(3)
        ema = ModelEMA(model, decay=0.75)
        with torch.no_grad():
            model.weight.fill_(2.0)
            model.running_mean.fill_(4.0)
        ema.update(model)
        torch.testing.assert_close(ema.module.weight, torch.full((3,), 1.25))
        torch.testing.assert_close(ema.module.running_mean, torch.full((3,), 4.0))
        self.assertEqual(ema.updates, 1)

    def test_forward_and_loss_are_finite(self):
        model = AlignmentUNet(UNetConfig(base_channels=4))
        image = torch.randn(2, len(ALIGNMENT_CHANNELS), 33, 40)
        logits = model(image)
        self.assertEqual(tuple(logits.shape), (2, 33, 40))
        target = torch.softmax(torch.randn_like(logits), dim=-1)
        weight = torch.ones(2, 33)
        grid = torch.linspace(-10.0, 9.5, 40).repeat(2, 1)
        loss, parts = alignment_loss(logits, target, weight, grid, image[:, 13])
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(np.isfinite(value) for value in parts.values()))

    def test_convnext_unet_forward_and_loss_are_finite(self):
        config = UNetConfig(
            architecture="convnext_tiny",
            convnext_depths=(1, 1, 1, 1),
            convnext_dims=(8, 16, 32, 64),
            convnext_stochastic_depth=0.0,
            pretrained=False,
        )
        model = build_alignment_model(config)
        image = torch.randn(2, len(ALIGNMENT_CHANNELS), 35, 43)
        logits = model(image)
        self.assertEqual(tuple(logits.shape), (2, 35, 43))
        target = torch.softmax(torch.randn_like(logits), dim=-1)
        weight = torch.ones(2, 35)
        grid = torch.linspace(-10.5, 10.5, 43).repeat(2, 1)
        loss, _ = alignment_loss(logits, target, weight, grid, image[:, 13])
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_convnext_stem_inflation_preserves_equal_channel_response(self):
        source = torch.randn(8, 3, 4, 4)
        inflated = AlignmentConvNeXtUNet._inflate_stem(
            source, len(ALIGNMENT_CHANNELS)
        )
        self.assertEqual(
            tuple(inflated.shape), (8, len(ALIGNMENT_CHANNELS), 4, 4)
        )
        torch.testing.assert_close(
            inflated.sum(dim=1), source.sum(dim=1), rtol=1e-5, atol=1e-6
        )

    def test_convnext_accepts_xy_pf_feature_family(self):
        channels = FEATURE_FAMILY_CHANNELS["xy_pf"]
        config = UNetConfig(
            architecture="convnext_tiny",
            in_channels=len(channels),
            convnext_depths=(1, 1, 1, 1),
            convnext_dims=(8, 16, 32, 64),
            convnext_stochastic_depth=0.0,
            pretrained=False,
        )
        model = build_alignment_model(config)
        output = model(torch.randn(1, len(channels), 35, 43))
        self.assertEqual(tuple(output.shape), (1, 35, 43))


if __name__ == "__main__":
    unittest.main()
