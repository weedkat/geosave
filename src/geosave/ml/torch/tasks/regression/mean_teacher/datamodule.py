"""Batch labeled chips beside weak and strong views of unlabeled chips."""

from geosave.ml.torch.tasks.regression.supervised import datamodule as supervised


class DataModule(supervised.RegressionDataModule):
    """Feed Mean Teacher; validation and test are supervised regression's.

    Not implemented yet.

    ```text
    train batch   labeled chips and targets, beside weak and strong views of unlabeled chips
    strong view   photometric augmentations only, so teacher values fit
    ```
    """

    def __init__(self) -> None:
        raise NotImplementedError
