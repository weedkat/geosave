import torch

from geosave.ml.torch import ProbOhemCrossEntropy2d


def test_hard_pixels_are_selected_by_target_class_probability():
    # Identical scores for all three pixels. Only the second target disagrees.
    logits = torch.tensor([[[[5.0, 5.0, 5.0]], [[0.0, 0.0, 0.0]]]])
    target = torch.tensor([[[0, 1, 255]]])
    criterion = ProbOhemCrossEntropy2d(ignore_index=255, reduction="none", min_kept=1)

    loss = criterion(logits, target)

    expected = torch.nn.functional.cross_entropy(
        logits, torch.tensor([[[255, 1, 255]]]), ignore_index=255, reduction="none"
    )
    torch.testing.assert_close(loss, expected)
