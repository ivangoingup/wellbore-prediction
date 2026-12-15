"""Энкодер ConvNeXt с декодером U-Net для двумерных карт выравнивания.

Энкодер достаточно точно повторяет реализацию ConvNeXt из torchvision, чтобы
загружать официальные классификационные веса ImageNet-1K без зависимости от
torchvision во время выполнения. Используются только параметры ``features.*``;
классификационная голова намеренно игнорируется.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # Кэш выравнивания должен оставаться доступным без PyTorch.
    torch = None
    nn = None
    F = None


CONVNEXT_TINY_WEIGHTS_URL = (
    "https://download.pytorch.org/models/convnext_tiny-983f1562.pth"
)
CONVNEXT_TINY_DEPTHS = (3, 3, 9, 3)
CONVNEXT_TINY_DIMS = (96, 192, 384, 768)


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for ConvNeXt-U-Net")


if nn is not None:

    class Permute(nn.Module):
        def __init__(self, dims: Sequence[int]):
            super().__init__()
            self.dims = tuple(dims)

        def forward(self, x):
            return torch.permute(x, self.dims)


    class LayerNorm2d(nn.LayerNorm):
        """Нормализация LayerNorm по каналам с совместимыми с torchvision параметрами."""

        def forward(self, x):
            x = x.permute(0, 2, 3, 1)
            x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
            return x.permute(0, 3, 1, 2)


    class StochasticDepth(nn.Module):
        """Отключение остаточной ветви по отдельным примерам (вариант ``row``)."""

        def __init__(self, probability: float):
            super().__init__()
            if not 0.0 <= probability <= 1.0:
                raise ValueError("stochastic depth probability must be in [0, 1]")
            self.probability = float(probability)

        def forward(self, x):
            if not self.training or self.probability == 0.0:
                return x
            survival = 1.0 - self.probability
            if survival == 0.0:
                return torch.zeros_like(x)
            shape = [x.shape[0]] + [1] * (x.ndim - 1)
            noise = torch.empty(shape, dtype=x.dtype, device=x.device)
            noise.bernoulli_(survival)
            return x * noise / survival


    class ConvNeXtBlock(nn.Module):
        """Блок ConvNeXt с ключами, соответствующими ``CNBlock`` из torchvision."""

        def __init__(
            self,
            channels: int,
            layer_scale: float = 1e-6,
            stochastic_depth_probability: float = 0.0,
        ):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=7,
                    padding=3,
                    groups=channels,
                    bias=True,
                ),
                Permute([0, 2, 3, 1]),
                nn.LayerNorm(channels, eps=1e-6),
                nn.Linear(channels, 4 * channels, bias=True),
                nn.GELU(),
                nn.Linear(4 * channels, channels, bias=True),
                Permute([0, 3, 1, 2]),
            )
            self.layer_scale = nn.Parameter(
                torch.ones(channels, 1, 1) * float(layer_scale)
            )
            self.stochastic_depth = StochasticDepth(stochastic_depth_probability)

        def forward(self, x):
            return x + self.stochastic_depth(self.layer_scale * self.block(x))


    class ConvNeXtEncoder(nn.Module):
        """Четырёхэтапный энкодер ConvNeXt, возвращающий по карте признаков на этап."""

        def __init__(
            self,
            in_channels: int,
            depths: Sequence[int] = CONVNEXT_TINY_DEPTHS,
            dims: Sequence[int] = CONVNEXT_TINY_DIMS,
            stochastic_depth_probability: float = 0.1,
            layer_scale: float = 1e-6,
        ):
            super().__init__()
            depths = tuple(int(value) for value in depths)
            dims = tuple(int(value) for value in dims)
            if len(depths) != 4 or len(dims) != 4:
                raise ValueError("ConvNeXt expects exactly four depths and four dimensions")
            if min(depths) < 1 or min(dims) < 1:
                raise ValueError("ConvNeXt depths and dimensions must be positive")

            layers: list[nn.Module] = [
                nn.Sequential(
                    nn.Conv2d(in_channels, dims[0], kernel_size=4, stride=4, bias=True),
                    LayerNorm2d(dims[0], eps=1e-6),
                )
            ]
            total_blocks = sum(depths)
            block_number = 0
            for stage_index, (depth, channels) in enumerate(zip(depths, dims)):
                blocks = []
                for _ in range(depth):
                    probability = (
                        stochastic_depth_probability * block_number / max(total_blocks - 1, 1)
                    )
                    blocks.append(
                        ConvNeXtBlock(
                            channels,
                            layer_scale=layer_scale,
                            stochastic_depth_probability=probability,
                        )
                    )
                    block_number += 1
                layers.append(nn.Sequential(*blocks))
                if stage_index < len(dims) - 1:
                    layers.append(
                        nn.Sequential(
                            LayerNorm2d(channels, eps=1e-6),
                            nn.Conv2d(
                                channels,
                                dims[stage_index + 1],
                                kernel_size=2,
                                stride=2,
                                bias=True,
                            ),
                        )
                    )
            # Имя и вложенность torchvision позволяют напрямую загружать официальные веса.
            self.features = nn.Sequential(*layers)
            self.depths = depths
            self.dims = dims
            self.apply(self._initialize)

        @staticmethod
        def _initialize(module: nn.Module) -> None:
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        def forward(self, x):
            outputs = []
            for layer_index, layer in enumerate(self.features):
                x = layer(x)
                if layer_index in (1, 3, 5, 7):
                    outputs.append(x)
            return outputs


    class ConvNeXtDecoderBlock(nn.Module):
        def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
            super().__init__()
            self.fuse = nn.Sequential(
                nn.Conv2d(in_channels + skip_channels, out_channels, 1, bias=False),
                LayerNorm2d(out_channels, eps=1e-6),
                nn.GELU(),
            )
            self.refine = ConvNeXtBlock(out_channels, layer_scale=1.0)

        def forward(self, x, skip):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            return self.refine(self.fuse(torch.cat([x, skip], dim=1)))


    class AlignmentConvNeXtUNet(nn.Module):
        """Предобучаемый на ImageNet энкодер ConvNeXt и облегчённый декодер U-Net."""

        def __init__(
            self,
            in_channels: int,
            depths: Sequence[int] = CONVNEXT_TINY_DEPTHS,
            dims: Sequence[int] = CONVNEXT_TINY_DIMS,
            stochastic_depth_probability: float = 0.1,
            pretrained: bool = False,
            pretrained_weights: str | Path | None = None,
        ):
            super().__init__()
            depths = tuple(int(value) for value in depths)
            dims = tuple(int(value) for value in dims)
            self.encoder = ConvNeXtEncoder(
                in_channels=in_channels,
                depths=depths,
                dims=dims,
                stochastic_depth_probability=stochastic_depth_probability,
            )
            self.decoders = nn.ModuleList(
                [
                    ConvNeXtDecoderBlock(dims[3], dims[2], dims[2]),
                    ConvNeXtDecoderBlock(dims[2], dims[1], dims[1]),
                    ConvNeXtDecoderBlock(dims[1], dims[0], dims[0]),
                ]
            )
            head_channels = max(dims[0] // 2, 16)
            groups = min(8, head_channels)
            while head_channels % groups:
                groups -= 1
            self.input_skip = nn.Sequential(
                nn.Conv2d(in_channels, head_channels, 3, padding=1, bias=False),
                nn.GroupNorm(groups, head_channels),
                nn.GELU(),
            )
            self.head = nn.Sequential(
                nn.Conv2d(
                    dims[0] + head_channels,
                    head_channels,
                    3,
                    padding=1,
                    bias=False,
                ),
                nn.GroupNorm(groups, head_channels),
                nn.GELU(),
                nn.Conv2d(head_channels, 1, 1),
            )
            self.decoders.apply(ConvNeXtEncoder._initialize)
            self.input_skip.apply(ConvNeXtEncoder._initialize)
            self.head.apply(ConvNeXtEncoder._initialize)
            self.in_channels = int(in_channels)
            self.depths = depths
            self.dims = dims
            if pretrained:
                self.load_pretrained_encoder(pretrained_weights)

        @staticmethod
        def _unwrap_state_dict(checkpoint) -> dict:
            if not isinstance(checkpoint, dict):
                raise TypeError("pretrained checkpoint must contain a state dictionary")
            for key in ("state_dict", "model_state", "model"):
                value = checkpoint.get(key)
                if isinstance(value, dict):
                    checkpoint = value
                    break
            return {
                key.removeprefix("module."): value
                for key, value in checkpoint.items()
                if torch.is_tensor(value)
            }

        @staticmethod
        def _inflate_stem(weight, in_channels: int):
            if weight.ndim != 4 or weight.shape[1] != 3:
                raise ValueError(
                    "official ConvNeXt stem must have shape [out_channels, 3, 4, 4]"
                )
            if in_channels == 3:
                return weight
            # Сохраняем отклик для одинаковых каналов и при инициализации
            # симметрично обрабатываем каждый канал выравнивания.
            mean = weight.mean(dim=1, keepdim=True)
            return mean.repeat(1, in_channels, 1, 1) * (3.0 / in_channels)

        def load_pretrained_encoder(self, weights: str | Path | None = None) -> None:
            if self.depths != CONVNEXT_TINY_DEPTHS or self.dims != CONVNEXT_TINY_DIMS:
                raise ValueError(
                    "official pretrained weights require ConvNeXt-Tiny depths/dimensions"
                )
            if weights is None:
                checkpoint = torch.hub.load_state_dict_from_url(
                    CONVNEXT_TINY_WEIGHTS_URL,
                    map_location="cpu",
                    progress=True,
                    check_hash=True,
                )
            else:
                checkpoint = torch.load(Path(weights), map_location="cpu", weights_only=False)
            state = self._unwrap_state_dict(checkpoint)
            feature_state = {
                key.removeprefix("encoder."): value
                for key, value in state.items()
                if key.removeprefix("encoder.").startswith("features.")
            }
            stem_key = "features.0.0.weight"
            if stem_key not in feature_state:
                raise ValueError("checkpoint does not contain torchvision ConvNeXt features")
            feature_state[stem_key] = self._inflate_stem(
                feature_state[stem_key], self.in_channels
            )
            missing, unexpected = self.encoder.load_state_dict(feature_state, strict=False)
            if missing or unexpected:
                raise ValueError(
                    "incompatible ConvNeXt checkpoint: "
                    f"missing={list(missing)}, unexpected={list(unexpected)}"
                )

        def forward(self, x):
            output_size = x.shape[-2:]
            input_skip = self.input_skip(x)
            skips = self.encoder(x)
            x = skips[-1]
            for decoder, skip in zip(self.decoders, reversed(skips[:-1])):
                x = decoder(x, skip)
            x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
            return self.head(torch.cat([x, input_skip], dim=1)).squeeze(1)

else:

    class AlignmentConvNeXtUNet:  # pragma: no cover — полезный резервный вариант при импорте
        def __init__(self, *args, **kwargs):
            _require_torch()
