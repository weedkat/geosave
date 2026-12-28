from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from tensordict import TensorDict

from geosave.geodata.raster.torch.geotensor import GeoTensor
from geosave.ml.torch.models.module import Module
from geosave.ml.torch.models.published import Published
from geosave.ml.torch.models.registry import ENCODER

if TYPE_CHECKING:
    from terratorch.models.backbones.prithvi_mae import PrithviViT


class BasePrithvi(Module):
    """Prithvi-EO backbone construction and pyramid extraction, shared by `Prithvi` and `PrithviTL`.

    The variants differ only in what their forward reads, so they are
    siblings: each declares its checkpoints in `MODEL_SPECS` and its own
    forward.
    """

    config_overrides = {"pretrained": False}

    pyramid_channels: Published[list[int]]
    pyramid_strides: Published[list[int]]
    input_size: Published[int | tuple[int, int]]

    MODEL_SPECS: dict[str, dict]

    def __init__(
        self,
        weights: str = "prithvi_eo_v2_300",
        pretrained: bool = False,
        checkpoint_path: str | None = None,
        bands: list[str] | None = None,
        input_size: int | tuple[int, int] = 224,
        out_indices: list[int] | None = None,
        drop_path_rate: float = 0.0,
        num_frames: int = 1,
        transpose_time_band: bool = True,
        vpt: bool = False,
        vpt_n_tokens: int | None = None,
        vpt_dropout: float = 0.0,
    ):
        """Build a terratorch Prithvi-EO backbone.

        Args:
            weights: Pretrained weights by TerraTorch registry name, which also
                fix the architecture. Must be a key of `MODEL_SPECS`.
            pretrained: load pretrained weights from HuggingFace hub (or `checkpoint_path`).
            checkpoint_path: matching local upstream checkpoint, used only with
                `pretrained=True`; `None` selects the public Hub checkpoint.
            bands: input bands in channel order, named as TerraTorch's `HLSBands`.
                They size and initialise only the patch embedding, one weight
                slice per input band; no pixel is changed. The checkpoint was
                pretrained on `BLUE, GREEN, RED, NIR_NARROW, SWIR_1, SWIR_2`
                (Sentinel-2 B02, B03, B04, B8A, B11, B12; B08 is `NIR_BROAD`),
                and those names keep their pretrained slice. Any other
                `HLSBands` name, or a misspelt one, gets a random slice with
                no error. `None` expects exactly those six, in that order.
            input_size: size the positional embedding buffer is built for, in pixels;
                tuple for non-square. Sizes `weights`' patch size does not divide
                are border-cropped. Call-time tensors may differ — the embedding is
                re-interpolated to whatever shape arrives.
            out_indices: which of the model's blocks to return features from. `None`
                uses this `weights`' default (see `MODEL_SPECS`).
            drop_path_rate: stochastic depth rate.
            num_frames: number of timesteps in the input (temporal stacking); `1` for
                single-timestep imagery.
            transpose_time_band: swap the time and band axes of an image
                series, from `(B, T, C, H, W)` as `gs.to_tensor` stacks it to
                `(B, C, T, H, W)` as Prithvi reads it. False passes series
                already in Prithvi's order. A single image, `(B, C, H, W)`,
                has no time axis to swap.
            vpt: add learnable Visual Prompt Tuning tokens per block.
                Backbone freezing is a separate training choice.
            vpt_n_tokens: prompt tokens per block. Required if `vpt` is True.
            vpt_dropout: dropout on VPT prompt tokens.

        Raises:
            ValueError: `weights` not in `MODEL_SPECS`.
        """
        super().__init__()
        model_specs = type(self).MODEL_SPECS
        if weights not in model_specs:
            raise ValueError(
                f"{weights!r} not in {type(self).__name__}.MODEL_SPECS; must be one of {list(model_specs)}"
            )

        self.out_indices: list[int] = (
            out_indices
            if out_indices is not None
            else list(model_specs[weights]["out_indices"])
        )
        # TerraTorch loads Lightning, so registering this class must not import it.
        from terratorch.registry import BACKBONE_REGISTRY

        model = BACKBONE_REGISTRY.build(
            weights,
            pretrained=pretrained,
            bands=bands,
            img_size=input_size,
            num_frames=num_frames,
            drop_path=drop_path_rate,
            out_indices=self.out_indices,
            ckpt_path=checkpoint_path,
            vpt=vpt,
            vpt_n_tokens=vpt_n_tokens,
            vpt_dropout=vpt_dropout,
        )
        self.model: PrithviViT = cast("PrithviViT", model)

        self.pyramid_channels = [self.model.out_channels[i] for i in self.out_indices]
        model_patch_size = self.model.patch_embed.patch_size  # (t, h, w)
        self.pyramid_strides = [model_patch_size[-1]] * len(self.out_indices)

        self.input_size = input_size
        self.transpose_time_band = transpose_time_band

    def _transpose_time_band(self, image: torch.Tensor) -> torch.Tensor:
        """Return the image in Prithvi's axis order, swapping a series' time and band axes when `transpose_time_band` is set."""
        if self.transpose_time_band and image.ndim == 5:
            return image.transpose(1, 2)  # (B, T, C, H, W) -> (B, C, T, H, W)
        return image

    def _extract_pyramid(
        self, features: list[torch.Tensor]
    ) -> tuple[TensorDict, TensorDict]:
        """Return the pyramid and CLS tokens of the `out_indices` blocks of the backbone's features.

        Args:
            features: Per-block `(B, 1+N_patches, embed_dim)` tokens, CLS first,
                as `forward_features` returns them.

        Returns:
            Feature maps (B, C, H, W) and CLS tokens (B, 1, D) in level order.
        """
        selected = [features[index] for index in self.out_indices]

        # Each block has T temporal patches, each with an H × W spatial grid.
        # [B, 1 + T·H·W, D]
        # ├── CLS     [B, 1, D]
        # └── patches [B, T·H·W, D] → [B, T·D, H, W]  time folded into channels
        maps = self.model.prepare_features_for_image_model(selected)

        prefixes = [tokens[:, :1, :] for tokens in selected]
        batch_size = selected[0].shape[:1]
        return (
            TensorDict.from_pytree(maps, batch_size=batch_size),
            TensorDict.from_pytree(prefixes, batch_size=batch_size),
        )


@ENCODER.register("prithvi")
class Prithvi(BasePrithvi):
    """Prithvi encoder accepting prepared images in geodata axis order.

    Inputs have shape (B, C, H, W) or (B, T, C, H, W). `PrithviTL` also reads
    acquisition time and location.
    """

    in_keys = ["image"]
    out_keys = ["pyramid", "prefix_tokens"]

    # Sample each transformer depth at even quarters.
    MODEL_SPECS: dict[str, dict] = {
        "prithvi_eo_v1_100": {"out_indices": (2, 5, 8, 11)},
        "prithvi_eo_v2_300": {"out_indices": (5, 11, 17, 23)},
        "prithvi_eo_v2_600": {"out_indices": (7, 15, 23, 31)},
    }

    def forward(self, image: torch.Tensor | GeoTensor) -> tuple[TensorDict, TensorDict]:
        """Extract multi-scale intermediate features from the ViT."""
        if isinstance(image, GeoTensor):
            image = image.tensor

        image_tensor = self._transpose_time_band(image)
        features = self.model.forward_features(image_tensor)
        return self._extract_pyramid(features)


@ENCODER.register("prithvi_tl")
class PrithviTL(BasePrithvi):
    """Prithvi encoder conditioned on acquisition time and geographic location.

    A GeoTensor supplies both coordinates. Tensor calls accept either
    coordinate tensor independently.
    """

    in_keys = ["image"]
    opt_in_keys = ("temporal_coords", "location_coords")
    out_keys = ["pyramid", "prefix_tokens"]

    MODEL_SPECS: dict[str, dict] = {
        "prithvi_eo_v2_tiny_tl": {"out_indices": (2, 5, 8, 11)},
        "prithvi_eo_v2_100_tl": {"out_indices": (2, 5, 8, 11)},
        "prithvi_eo_v2_300_tl": {"out_indices": (5, 11, 17, 23)},
        "prithvi_eo_v2_600_tl": {"out_indices": (7, 15, 23, 31)},
    }

    def __init__(
        self,
        weights: str = "prithvi_eo_v2_300_tl",
        pretrained: bool = False,
        checkpoint_path: str | None = None,
        bands: list[str] | None = None,
        input_size: int | tuple[int, int] = 224,
        out_indices: list[int] | None = None,
        drop_path_rate: float = 0.0,
        num_frames: int = 1,
        transpose_time_band: bool = True,
        vpt: bool = False,
        vpt_n_tokens: int | None = None,
        vpt_dropout: float = 0.0,
    ):
        """Build a Prithvi backbone with temporal and location embeddings.

        Args:
            weights: Pretrained weights by TerraTorch registry name, from this
                class's `MODEL_SPECS`.
            pretrained: Load upstream encoder weights. False initializes a new
                backbone; True reads `checkpoint_path` or downloads from Hugging Face.
            checkpoint_path: Matching local upstream checkpoint, used only when
                `pretrained` is True. None selects the public Hub checkpoint.
            bands: Input bands in channel order, using TerraTorch `HLSBands`
                names. None uses BLUE, GREEN, RED, NIR_NARROW, SWIR_1, SWIR_2.
                Matching names preserve pretrained patch-embedding slices;
                other names receive random slices. This does not change pixels.
            input_size: Spatial size used to construct position embeddings,
                as a side length or `(height, width)`. The backbone interpolates
                embeddings for call-time grids; patch remainders are cropped.
            out_indices: Transformer blocks returned as pyramid levels. None
                uses the selected model's configured depth samples.
            drop_path_rate: Backbone stochastic-depth probability.
            num_frames: Number of temporal frames supplied to the encoder.
            transpose_time_band: Swap an image series' time and band axes,
                from `(B, T, C, H, W)` to Prithvi's `(B, C, T, H, W)`, as for
                `Prithvi`.
            vpt: Add learnable prompt tokens per block; freezing is explicit.
            vpt_n_tokens: Number of prompt tokens per block; required for VPT.
            vpt_dropout: Dropout probability applied to the prompt tokens.

        Raises:
            ValueError: The model name is unsupported, or VPT lacks its token
                count. Upstream checkpoint-loading errors propagate.
        """
        super().__init__(
            weights=weights,
            pretrained=pretrained,
            checkpoint_path=checkpoint_path,
            bands=bands,
            input_size=input_size,
            out_indices=out_indices,
            drop_path_rate=drop_path_rate,
            num_frames=num_frames,
            transpose_time_band=transpose_time_band,
            vpt=vpt,
            vpt_n_tokens=vpt_n_tokens,
            vpt_dropout=vpt_dropout,
        )

    def forward(
        self,
        image: torch.Tensor | GeoTensor,
        temporal_coords: torch.Tensor | None = None,
        location_coords: torch.Tensor | None = None,
    ) -> tuple[TensorDict, TensorDict]:
        """Extract features using each image's location and acquisition time."""
        if image is None:
            raise ValueError("PrithviTL requires an image.")

        if isinstance(image, GeoTensor):
            # Pair each frame's year and zero-based day on the last axis.
            # (B, T) + (B, T) → (B, T, 2)
            day = image.day_of_year - 1
            temporal_coords = torch.stack([image.year, day], dim=-1).float()
            location_coords = image.centroid  # (B, 2) — latitude, longitude
            image = image.tensor

        image_tensor = self._transpose_time_band(image)
        features = self.model.forward_features(
            image_tensor,
            temporal_coords=temporal_coords,
            location_coords=location_coords,
        )
        return self._extract_pyramid(features)
