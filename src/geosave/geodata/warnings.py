"""Warnings for data GeoSave cannot read in full."""


class GeoSaveWarning(UserWarning):
    """Base category for GeoSave warnings.

    Escalate the family with ``warnings.simplefilter("error", GeoSaveWarning)``.
    """


class UnreadMaskWarning(GeoSaveWarning):
    """A band's absence mask is not read."""
