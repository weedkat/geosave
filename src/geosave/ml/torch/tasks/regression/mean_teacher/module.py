"""Mean Teacher regression: an EMA teacher's weak-view values supervise strong views."""

from geosave.ml.torch.tasks.regression.supervised import module as supervised


class Module(supervised.RegressionModule):
    """Train pixelwise regression with Mean Teacher; validation and test are supervised regression's.

    Not implemented yet.

    ```text
    labeled loss       criterion on the student's known target values
    consistency loss   criterion(student(strong), teacher(weak))
    weight             unlabeled_weight * exp(-5 (1 - t)^2) over rampup_steps
    teacher            EMA of the student after each optimizer step, keeping `ema`
    ```
    """

    def __init__(self) -> None:
        raise NotImplementedError
