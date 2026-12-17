from typing import cast

import timm
from tensordict import TensorDict
from tensordict.nn import dispatch
from timm.models.eva import Eva

from geosave.ml.torch.models.composition.module import Module
from geosave.ml.torch.models.composition.published import Published
from geosave.ml.torch.models.registry import ENCODER

# Sample each model's block depth at even quarters.
MODEL_SPECS: dict[str, dict] = {
    "vit_small_patch16_dinov3.lvd1689m": {"out_indices": (2, 5, 8, 11)},
    "vit_small_patch16_dinov3_qkvb.lvd1689m": {"out_indices": (2, 5, 8, 11)},
    "vit_small_plus_patch16_dinov3.lvd1689m": {"out_indices": (2, 5, 8, 11)},
    "vit_small_plus_patch16_dinov3_qkvb.lvd1689m": {"out_indices": (2, 5, 8, 11)},
    "vit_base_patch16_dinov3.lvd1689m": {"out_indices": (2, 5, 8, 11)},
    "vit_base_patch16_dinov3_qkvb.lvd1689m": {"out_indices": (2, 5, 8, 11)},
    "vit_large_patch16_dinov3.lvd1689m": {"out_indices": (5, 11, 17, 23)},
    "vit_large_patch16_dinov3_qkvb.lvd1689m": {"out_indices": (5, 11, 17, 23)},
    "vit_large_patch16_dinov3.sat493m": {"out_indices": (5, 11, 17, 23)},
    "vit_large_patch16_dinov3_qkvb.sat493m": {"out_indices": (5, 11, 17, 23)},
    "vit_huge_plus_patch16_dinov3.lvd1689m": {"out_indices": (7, 15, 23, 31)},
    "vit_huge_plus_patch16_dinov3_qkvb.lvd1689m": {"out_indices": (7, 15, 23, 31)},
    "vit_7b_patch16_dinov3.lvd1689m": {"out_indices": (9, 19, 29, 39)},
    "vit_7b_patch16_dinov3.sat493m": {"out_indices": (9, 19, 29, 39)},
}


class BaseDINOv3(Module):
    """timm DINOv3 backbone construction, shared by `DINOv3` and `DINOv3Embedding`.

    The variants differ only in which of timm's forwards they run and what
    they return, so they are siblings with one construction.
    """

    config_overrides = {"pretrained": False}

    MODEL_SPECS = MODEL_SPECS

    input_size: Published[int | tuple[int, int]]

    def __init__(
        self,
        weights: str = "vit_base_patch16_dinov3.lvd1689m",
        pretrained: bool = False,
        in_channels: int = 3,
        input_size: int | tuple[int, int] = 224,
        drop_path_rate: float = 0.0,
        proj_drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        init_values: float | None = 1e-5,
        dynamic_img_size: bool = True,
        dynamic_img_pad: bool = False,
    ):
        """Build a timm DINOv3 backbone.

        Args:
            weights: Pretrained weights by timm name, which also fix the
                architecture, such as `vit_large_patch16_dinov3.sat493m`. Must be
                a key of `MODEL_SPECS`.
            pretrained: load pretrained weights from timm hub.
            in_channels: input image channel count. It sizes and initialises
                only the patch embedding; no pixel is changed. The checkpoint
                is RGB, so with `pretrained` the first three channels keep their
                kernel slices only when they are red, green and blue, in that
                order. timm repeats those three slices over further channels
                and scales every slice by `3 / in_channels`.
            input_size: input spatial size; tuple for non-square.
            drop_path_rate: stochastic depth rate.
            proj_drop_rate: dropout on attention output projection.
            attn_drop_rate: dropout on attention weights.
            init_values: initial layer-scale value; DINOv3 pretraining uses 1e-5.
                Only the init — a real checkpoint's trained values override this at
                load time, so it never affects `pretrained=True` weight compatibility.
            dynamic_img_size: interpolate positional embeddings for variable input sizes.
            dynamic_img_pad: pad input to nearest patch multiple when dynamic sizing.

        Raises:
            ValueError: `weights` is not in `MODEL_SPECS`.
        """
        super().__init__()
        if weights not in MODEL_SPECS:
            raise ValueError(
                f"{weights!r} not in MODEL_SPECS; must be one of {list(MODEL_SPECS)}"
            )

        model = timm.create_model(
            weights,
            pretrained=pretrained,
            in_chans=in_channels,
            num_classes=0,
            img_size=input_size,
            drop_path_rate=drop_path_rate,
            proj_drop_rate=proj_drop_rate,
            attn_drop_rate=attn_drop_rate,
            init_values=init_values,
            # Shapes the register-token embedding, so an off-spec count breaks loading.
            num_reg_tokens=4,
            dynamic_img_size=dynamic_img_size,
            dynamic_img_pad=dynamic_img_pad,
        )
        self.model = cast(Eva, model)
        self.input_size = input_size


@ENCODER.register("dinov3")
class DINOv3(BaseDINOv3):
    """A DINOv3 encoder returning a feature pyramid from intermediate blocks, with their prefix tokens."""

    in_keys = ["image"]
    out_keys = ["pyramid", "prefix_tokens"]

    pyramid_channels: Published[list[int]]
    pyramid_strides: Published[list[int]]

    def __init__(
        self,
        weights: str = "vit_base_patch16_dinov3.lvd1689m",
        pretrained: bool = False,
        in_channels: int = 3,
        input_size: int | tuple[int, int] = 224,
        out_indices: list[int] | None = None,
        drop_path_rate: float = 0.0,
        proj_drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        init_values: float | None = 1e-5,
        dynamic_img_size: bool = True,
        dynamic_img_pad: bool = False,
    ):
        """Build a timm DINOv3 backbone and choose its pyramid levels.

        Args:
            weights: As for `BaseDINOv3`.
            pretrained: As for `BaseDINOv3`.
            in_channels: As for `BaseDINOv3`.
            input_size: As for `BaseDINOv3`.
            out_indices: Transformer blocks to return as pyramid levels.
                None or an empty list uses this model's four depth samples.
            drop_path_rate: As for `BaseDINOv3`.
            proj_drop_rate: As for `BaseDINOv3`.
            attn_drop_rate: As for `BaseDINOv3`.
            init_values: As for `BaseDINOv3`.
            dynamic_img_size: As for `BaseDINOv3`.
            dynamic_img_pad: As for `BaseDINOv3`.

        Raises:
            ValueError: `weights` is not in `MODEL_SPECS`.
        """
        super().__init__(
            weights=weights,
            pretrained=pretrained,
            in_channels=in_channels,
            input_size=input_size,
            drop_path_rate=drop_path_rate,
            proj_drop_rate=proj_drop_rate,
            attn_drop_rate=attn_drop_rate,
            init_values=init_values,
            dynamic_img_size=dynamic_img_size,
            dynamic_img_pad=dynamic_img_pad,
        )
        self.out_indices: list[int] = out_indices or list(
            MODEL_SPECS[weights]["out_indices"]
        )

        feature_info: list = self.model.feature_info
        self.pyramid_channels = [
            int(feature_info[i]["num_chs"]) for i in self.out_indices
        ]
        self.pyramid_strides = [  # [16, 16, 16, 16]
            int(feature_info[i]["reduction"]) for i in self.out_indices
        ]

        # Blocks after the last level and the final norm get no gradient, which
        # DistributedDataParallel refuses.
        self.model.prune_intermediate_layers(self.out_indices, prune_norm=True)

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict):
        """Extract spatial features and prefix tokens from selected ViT blocks."""
        image = tensordict["image"]

        # DINOv3 Small with 224 × 224 images and 16 × 16 patches, per block
        # [B, 201, 384] = [CLS | 4 registers | 196 patches]
        #                  └── prefix ──────┘   └── 14 × 14 grid
        # timm returns one (features, tokens) pair per selected block
        #   features  [B, 384, 14, 14]  spatial grid, channels first
        #   tokens    [B, 5, 384]       CLS and registers, no grid positions
        pairs = self.model.forward_intermediates(
            image,
            indices=self.out_indices,
            intermediates_only=True,
            return_prefix_tokens=True,
            output_fmt="NCHW",
        )

        pyramid, prefix_tokens = zip(*pairs)
        tensordict["pyramid"] = TensorDict.from_pytree(
            pyramid, batch_size=image.shape[:1]
        )
        tensordict["prefix_tokens"] = TensorDict.from_pytree(
            prefix_tokens, batch_size=image.shape[:1]
        )
        return tensordict


@ENCODER.register("dinov3_embedding")
class DINOv3Embedding(BaseDINOv3):
    """A DINOv3 encoder returning one pooled embedding per image, as image feature extraction does.

    The embedding is timm's pre-logits output: the final tokens, normalized
    and pooled with the model's `global_pool`.
    """

    in_keys = ["image"]
    out_keys = ["embedding"]

    embedding_channels: Published[int]

    def __init__(
        self,
        weights: str = "vit_base_patch16_dinov3.lvd1689m",
        pretrained: bool = False,
        in_channels: int = 3,
        input_size: int | tuple[int, int] = 224,
        drop_path_rate: float = 0.0,
        proj_drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        init_values: float | None = 1e-5,
        dynamic_img_size: bool = True,
        dynamic_img_pad: bool = False,
    ):
        """Build a timm DINOv3 backbone; arguments as for `BaseDINOv3`.

        Raises:
            ValueError: `weights` is not in `MODEL_SPECS`.
        """
        super().__init__(
            weights=weights,
            pretrained=pretrained,
            in_channels=in_channels,
            input_size=input_size,
            drop_path_rate=drop_path_rate,
            proj_drop_rate=proj_drop_rate,
            attn_drop_rate=attn_drop_rate,
            init_values=init_values,
            dynamic_img_size=dynamic_img_size,
            dynamic_img_pad=dynamic_img_pad,
        )
        self.embedding_channels = int(self.model.num_features)

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict):
        """Return each image's pooled embedding."""
        image = tensordict["image"]
        # DINOv3 Small, 224 × 224 input, one embedding per image
        # [B, 201, 384] → [B, 384] via the backbone's pooling head
        tokens = self.model.forward_features(image)
        tensordict["embedding"] = self.model.forward_head(tokens, pre_logits=True)
        return tensordict
