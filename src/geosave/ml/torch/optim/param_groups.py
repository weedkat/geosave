"""Torch param groups of a model, selected by glob patterns over parameter names."""

from fnmatch import fnmatch
from typing import Any

from torch import nn


def group_parameters(
    model: nn.Module, param_groups: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """Return the model's named parameters as torch param groups, for an optimizer.

    ```text
    param_groups                                  optimizer groups
      {params: "encoder.model.patch_embed.*",     frozen, left out
       requires_grad: false}
      {params: "encoder.model.blocks.2[0-3].*",   [1] lr 1e-4    encoder.model.blocks.20.attn.qkv.weight, ...
       lr: 0.0001}
      {params: "encoder.*", lr: 0.00001}          [2] lr 1e-5    encoder.model.blocks.0.norm1.weight, ...
      (unmatched)                                 [0] optimizer  decoder.*, head.*
    ```

    A parameter joins the first pattern matching its name; `*` crosses dots.
    Other keys are the optimizer's options for that group.

    Args:
        model: The model whose `named_parameters()` the patterns match.
        param_groups: Torch param groups whose `params` is a glob pattern;
            `requires_grad: false` freezes the group. None: one group.

    Returns:
        The unmatched parameters, then each trainable entry, as
        `(name, parameter)` pairs torch records as `param_names`.

    Examples:
        >>> [name for name, _ in model.named_parameters()][:2]
        ['encoder.model.cls_token', 'encoder.model.patch_embed.proj.weight']
        >>> groups = group_parameters(model, [{"params": "encoder.*", "lr": 1e-5}])
        >>> torch.optim.AdamW(groups, lr=1e-3)

        # LightningCLI YAML, as a task module takes it:
        optimizer:
          class_path: torch.optim.AdamW
          init_args: {lr: 0.001, weight_decay: 0.05}       # unmatched parameters
        param_groups:
          - {params: "encoder.model.patch_embed.*", requires_grad: false}
          - {params: "encoder.model.blocks.2[0-3].*", lr: 0.0001}
          - {params: "encoder.*", lr: 0.00001}
          - {params: "*norm*", weight_decay: 0.0}          # decoder and head norms
    """
    unmatched_params = dict(model.named_parameters())

    groups = []
    for group in param_groups or []:
        options = dict(group)
        pattern = options.pop("params")
        requires_grad = options.pop("requires_grad", True)

        matched_params = []
        for name in list(unmatched_params):
            if fnmatch(name, pattern):
                matched_params.append((name, unmatched_params.pop(name)))

        if not requires_grad:
            for _, parameter in matched_params:
                parameter.requires_grad_(False)
            continue

        groups.append({**options, "params": matched_params})

    groups.insert(0, {"params": list(unmatched_params.items())})

    return groups
