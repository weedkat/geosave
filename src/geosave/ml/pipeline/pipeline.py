"""Run a model from a region, or named raster inputs, to its prediction: the stages and their order."""

import inspect
import sys
from dataclasses import asdict, is_dataclass, replace
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from pydoc import locate
from typing import Any, Self

import xarray as xr
from dask.base import compute
from huggingface_hub import ModelHubMixin, snapshot_download
from jsonargparse import ArgumentParser

from geosave.geodata.io.openers import open_raster_tree
from geosave.geodata.products.base import RasterProduct
from geosave.geodata.raster.transform.packing import storage_encoding
from geosave.geodata.utils import storage
from geosave.typing import URLPath

from .ingestion.ingestor import Ingestor
from .prediction.base import Predictor
from .preprocessing.preprocessor import Preprocessor
from .publishing.base import Publisher
from .typing import PipelineData

# The public namespaces a configuration names GeoSave classes by, so a release
# keeps loading after the modules that define them move.
_PUBLIC_NAMESPACES = (
    "geosave.ml",
    "geosave.ml.torch",
    "geosave.geodata.products",
)
_MODEL_FOLDER = "model"
_STAGING_STORE = "rasters.zarr"


class Pipeline(ModelHubMixin):
    """Run a model from a region, or named raster inputs, to its prediction.

    ```text
    stage          in                                     out
    ingestor       metadata["region"] or supplied rasters  rasters: raw Datasets
    preprocessor   rasters                                rasters: named model inputs
    predictor      rasters, model                         prediction: Dataset or GeoDataFrame
    publisher      prediction, destination                metadata["catalog"]   (called by you: pipeline.publisher)
    ```

    Call `pipeline(data)` with a `PipelineData` object. Supply Datasets
    by name in `data.rasters`. For inputs with a configured product, the
    ingestor can fetch missing Datasets for `data.metadata["region"]`.
    Preprocessing transforms supplied and fetched observations alike.

    Save locally with `save_pretrained` or share with `push_to_hub`.
    Load the release directory or Hub repository with `Pipeline.from_pretrained`.

    ```text
    config.json    the model's class_path, every stage by class_path and its constructor arguments
    model/         the model, saved by its own save_pretrained
    ```

    A release records the model and stage settings. Choose the device,
    precision, batch size and staging folder for each prediction. Pass
    the destination to the publisher when saving a result.

    Args:
        model: The trained model, a Hugging Face Hub model such as `ModelChain`.
        predictor: Samples inputs, runs the model and interprets its outputs
            for the task. Dense predictors also cut chips and merge results.
        preprocessor: Ordered steps that prepare named model inputs; None
            passes inputs that are already model inputs through.
        ingestor: Fetch missing raw observations. None requires supplied rasters.
        publisher: Writer of the prediction under the destination its call is given.

    Raises:
        TypeError: The model is not a Hugging Face Hub model, so it cannot be released.

    Examples:
        Use the local release from the Train guide’s sample pair with
        the image from First map.

        >>> import geosave as gs
        >>> from geosave.ml import Pipeline, PipelineData
        >>> pipeline = Pipeline.from_pretrained("sample-pipeline")
        >>> scene = gs.open_raster("sample-scene.tif")
        >>> result = pipeline(PipelineData(rasters={"image": scene}), device="cpu")
        >>> result.prediction["class_id"].shape
        (1, 337, 267)
    """

    def __init__(
        self,
        model: ModelHubMixin,
        predictor: Predictor,
        *,
        preprocessor: Preprocessor | None = None,
        ingestor: Ingestor | None = None,
        publisher: Publisher | None = None,
    ) -> None:
        if not isinstance(model, ModelHubMixin):
            raise TypeError(
                f"{type(model).__name__} is not a ModelHubMixin; inherit "
                "huggingface_hub.PyTorchModelHubMixin to release it"
            )

        self.model = model
        self.ingestor = ingestor
        self.preprocessor = preprocessor or Preprocessor([])
        self.predictor = predictor
        self.publisher = publisher

    # ModelHubMixin writes the constructor arguments to config.json through these hooks.
    @classmethod
    def _is_jsonable(cls, value: Any) -> bool:
        return True

    @classmethod
    def _encode_arg(cls, arg: Any) -> Any:
        """Return an argument as JSON: an object by its class path and its constructor arguments, read back by name."""
        if arg is None or isinstance(arg, bool | int | float | str):
            return arg

        if isinstance(arg, datetime):
            return arg.isoformat()

        if isinstance(arg, timedelta):
            return str(arg)

        if isinstance(arg, Enum):
            return arg.name

        if isinstance(arg, list | tuple):
            return [cls._encode_arg(item) for item in arg]

        if isinstance(arg, dict):
            return {key: cls._encode_arg(value) for key, value in arg.items()}

        # A custom product can be a dataclass. Keep its import path so the
        # concrete RasterProduct subclass can be reconstructed on reload.
        if is_dataclass(arg) and not isinstance(arg, (type, RasterProduct)):
            return asdict(arg)

        # A Hub model saves itself into the release's model folder.
        if isinstance(arg, ModelHubMixin):
            return {"class_path": _find_class_path(type(arg))}

        init_args = {}
        for name, parameter in inspect.signature(type(arg)).parameters.items():
            if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                continue
            init_args[name] = cls._encode_arg(getattr(arg, name))

        return {"class_path": _find_class_path(type(arg)), "init_args": init_args}

    @classmethod
    def _decode_arg(cls, expected_type: Any, value: Any) -> Any:
        # _from_pretrained rebuilds the stages, after the model.
        return value

    def _save_pretrained(self, save_directory: Path) -> None:
        """Write the model into the release's model folder."""
        self.model.save_pretrained(save_directory / _MODEL_FOLDER)

    @classmethod
    def _from_pretrained(
        cls,
        *,
        model_id: str,
        revision: str | None,
        cache_dir: str | Path | None,
        force_download: bool,
        local_files_only: bool,
        token: str | bool | None,
        **stage_configs: Any,
    ) -> Self:
        """Load the model from the release's model folder, then build every stage around it."""
        folder = Path(model_id)
        if not folder.is_dir():
            folder = Path(
                snapshot_download(
                    model_id,
                    revision=revision,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    local_files_only=local_files_only,
                    token=token,
                )
            )

        model_class = locate(stage_configs.pop("model")["class_path"])
        if not isinstance(model_class, type) or not issubclass(
            model_class, ModelHubMixin
        ):
            raise TypeError(
                "the released model must be an importable ModelHubMixin class"
            )
        model = model_class.from_pretrained(folder / _MODEL_FOLDER)

        # jsonargparse checks every value against its annotation: int keys, enums, dataclasses.
        parser = ArgumentParser(exit_on_error=False)
        parser.add_class_arguments(cls, skip={"model"})
        parsed_stages = parser.parse_object(stage_configs)
        stages = vars(parser.instantiate_classes(parsed_stages))

        return cls(model, **stages)

    def __call__(
        self,
        data: PipelineData,
        *,
        device: str = "auto",
        dtype: str = "float32",
        batch_size: int = 8,
        staging_folder: URLPath | None = None,
    ) -> PipelineData:
        """Run ingestion, preprocessing and prediction.

        The pipeline stages newly fetched raw rasters or loads
        them into memory before preprocessing so providers are read once.

        Args:
            data: `metadata["region"]`, or `rasters` holding named Datasets.
            device: Device to run the model on; "auto" picks CUDA when present.
            dtype: Floating-point type the model computes in, such as "bfloat16".
            batch_size: Model inputs per model call.
            staging_folder: Folder newly ingested rasters and intermediate
                results are written to and reopened from; None holds them in memory.

        Returns:
            The data with its `prediction` Dataset or GeoDataFrame.

        Raises:
            KeyError: An ingestor lacks its named Dataset or a region, or a supplied
                Dataset lacks a requested band.
            FileExistsError: The staging folder already holds a tree.

        Examples:
            >>> data = pipeline(PipelineData(metadata={"region": region}))
            >>> data = pipeline(PipelineData({"image": scene}), device="cuda:0", dtype="bfloat16")
        """
        supplied_names = set(data.rasters)
        if self.ingestor is not None:
            data = self.ingestor(data)

        added_names = [name for name in data.rasters if name not in supplied_names]
        if added_names:
            added_rasters = {name: data.rasters[name] for name in added_names}

            if staging_folder is None:
                (ingested_rasters,) = compute(added_rasters)
            else:
                # Only newly acquired product Datasets enter raw storage.
                datasets = {}
                for name, raster in added_rasters.items():
                    assert isinstance(raster, xr.Dataset)
                    datasets[name] = raster.copy(deep=False)
                    for band in datasets[name].data_vars.values():
                        band.encoding = {}

                path = storage.create_upath(staging_folder) / _STAGING_STORE
                xr.DataTree.from_dict(datasets).gs.to_zarr(path)
                staged_tree = open_raster_tree(path, chunks={})

                ingested_rasters = {}
                for name, raster in added_rasters.items():
                    assert isinstance(raster, xr.Dataset)
                    staged_raster = staged_tree.children[name].to_dataset(inherit=False)
                    # Zarr may add a fill code. Keep the logical metadata and
                    # future write precision of the input, including decoded bands.
                    for key, band in staged_raster.data_vars.items():
                        source = raster[key]
                        band.attrs = source.attrs
                        band.encoding.update(storage_encoding(source))
                    ingested_rasters[name] = staged_raster

            data = replace(data, rasters={**data.rasters, **ingested_rasters})

        data = self.preprocessor(data)

        return self.predictor(
            data,
            self.model,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
            staging_folder=staging_folder,
        )


def _find_class_path(cls: type) -> str:
    """Return the path a configuration names a class by.

    A GeoSave class is named by the public namespace that exports it, such as
    `geosave.ml.torch.SegmentationPredictor`, or by the package exporting the
    module that defines it, such as a task method's
    `geosave.ml.torch.tasks.segmentation.supervised.SemSegModule`; any
    other class by the module that defines it. Only modules already imported
    are searched, so naming a class loads no ML framework.

    Examples:
        >>> _find_class_path(SegmentationPredictor)
        'geosave.ml.torch.SegmentationPredictor'
    """
    for namespace in _PUBLIC_NAMESPACES:
        module = sys.modules.get(namespace)
        if module is not None and getattr(module, cls.__name__, None) is cls:
            return f"{namespace}.{cls.__name__}"

    package = cls.__module__.rpartition(".")[0]
    exporter = sys.modules.get(package)
    if exporter is not None and getattr(exporter, cls.__name__, None) is cls:
        return f"{package}.{cls.__name__}"

    return f"{cls.__module__}.{cls.__qualname__}"
