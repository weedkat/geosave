from __future__ import annotations

import torch
from huggingface_hub import hf_hub_download

from geosave.geodata.raster.torch.geotensor import GeoTensor
from geosave.ml.torch.models.module import Module
from geosave.ml.torch.models.registry import REGRESSION

_REPO_ID = "ibm-granite/granite-geospatial-biomass"
_CKPT_FILENAME = "biomass_model.ckpt"


@REGRESSION.register("ibm_granite_biomass")
class GraniteGeospatialBiomass(Module):
    """IBM Granite Geospatial Biomass with Prithvi Swin-B, UperNet and a regression head.

    Estimates pixelwise above-ground biomass from HLS S30 surface reflectance,
    prepared per the checkpoint's preprocessing spec with the six bands ordered
    BLUE (B02), GREEN (B03), RED (B04), NIR_NARROW (B8A), SWIR_1 (B11), SWIR_2 (B12).

    Args:
        pretrained: Download and load checkpoint from HuggingFace hub.
        map_location: Device for checkpoint loading.
        in_channels: Six input bands in HLS S30 order.
        out_channels: One above-ground biomass estimate per pixel.

    Raises:
        ValueError: The requested channel counts differ from the fixed network.
        RuntimeError: If checkpoint keys don't match the built model.
    """

    config_overrides = {"pretrained": False}

    in_keys = ["image"]
    out_keys = ["logits"]

    def __init__(
        self,
        pretrained: bool = False,
        map_location: str | torch.device = "cpu",
        *,
        in_channels: int = 6,
        out_channels: int = 1,
    ) -> None:
        super().__init__()
        if in_channels != 6 or out_channels != 1:
            raise ValueError(
                "Granite biomass requires in_channels=6 and out_channels=1"
            )

        # TerraTorch loads Lightning, so registering this class must not import it.
        from terratorch.datasets.utils import HLSBands
        from terratorch.tasks import PixelwiseRegressionTask

        # HLS S30 (Sentinel-2 derived): B02, B03, B04, B8A, B11, B12
        bands = [
            HLSBands.BLUE,
            HLSBands.GREEN,
            HLSBands.RED,
            HLSBands.NIR_NARROW,
            HLSBands.SWIR_1,
            HLSBands.SWIR_2,
        ]

        task = PixelwiseRegressionTask(
            # https://huggingface.co/ibm-granite/granite-geospatial-biomass/blob/main/config.yaml
            model_args={
                "decoder": "UperNetDecoder",
                "pretrained": False,
                "backbone": "prithvi_swin_B",
                "backbone_drop_path_rate": 0.3,
                "decoder_channels": 32,
                "in_channels": in_channels,
                "bands": bands,
                "num_frames": 1,
                "head_dropout": 0.16194593880230534,
                "head_final_act": "torch.nn.ReLU",
                "head_learned_upscale_layers": 2,
            },
            model_factory="PrithviModelFactory",
            loss="mse",
            ignore_index=-1,
        )
        self.model = task.model

        if pretrained:
            ckpt_path = hf_hub_download(repo_id=_REPO_ID, filename=_CKPT_FILENAME)
            # Lightning checkpoint; weights_only=False required for non-tensor objects in state
            ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
            state = {
                k.removeprefix("model."): v
                for k, v in ckpt["state_dict"].items()
                if k.startswith("model.")
            }
            self.model.load_state_dict(state)

    def forward(self, image: torch.Tensor | GeoTensor) -> torch.Tensor:
        """Run biomass regression on a pre-normalized 6-band HLS S30 image."""
        if isinstance(image, GeoTensor):
            image = image.tensor

        # The task squeezes its single channel; the channel axis is restored.
        prediction = self.model(image)
        return prediction.output.unsqueeze(1)
