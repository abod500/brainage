"""Custom torchio transforms."""

import numpy as np
import SimpleITK as sitk
import torchio as tio


class ChannelScale(tio.IntensityTransform):
    """Divide each channel by a fixed, precomputed scale (``{channel: scale}``)."""

    def __init__(self, scales: dict[str, float], **kwargs):
        super().__init__(**kwargs)
        self.scales = dict(scales)
        self.args_names = ["scales"]

    def apply_transform(self, subject: tio.Subject) -> tio.Subject:
        for name, scale in self.scales.items():
            subject[name].set_data(subject[name].data / scale)
        return subject


class ClipMin(tio.IntensityTransform):
    """Clip each listed channel from below (``{channel: minimum}``), e.g. to remove negative MT / R2s values."""

    def __init__(self, minimums: dict[str, float], **kwargs):
        super().__init__(**kwargs)
        self.minimums = dict(minimums)
        self.args_names = ["minimums"]

    def apply_transform(self, subject: tio.Subject) -> tio.Subject:
        for name, minimum in self.minimums.items():
            subject[name].set_data(subject[name].data.clamp(min=minimum))
        return subject


class RoundedResample(tio.Resample):
    """``tio.Resample`` that rounds the output size instead of flooring it.

    Header voxel sizes such as 0.9999999999999999 make the floor drop a voxel for some subjects
    only, so the volumes would no longer stack into a batch.
    """

    @staticmethod
    def get_reference_image(floating_sitk, spacing):
        """Output grid centred on the input, with ``np.round`` instead of ``np.floor`` for the size.

        Adapted from torchio's ``Resample.get_reference_image``
        (torchio/transforms/preprocessing/spatial/resample.py, https://github.com/TorchIO-project/torchio).
        """
        old_spacing = np.array(floating_sitk.GetSpacing(), dtype=float)
        new_spacing = np.array(spacing, dtype=float)
        old_size = np.array(floating_sitk.GetSize())
        center = (
            np.array(floating_sitk.TransformIndexToPhysicalPoint((old_size - 1).tolist()))
            + np.array(floating_sitk.GetOrigin())
        ) / 2
        new_size = np.maximum(np.round(old_size * old_spacing / new_spacing), 1)
        new_size[old_size == 1] = 1
        direction = np.asarray(floating_sitk.GetDirection(), dtype=float).reshape(3, 3)
        origin = center - direction @ ((new_size - 1) / 2 * new_spacing)
        reference = sitk.Image(
            new_size.astype(int).tolist(),
            floating_sitk.GetPixelID(),
            floating_sitk.GetNumberOfComponentsPerPixel(),
        )
        reference.SetDirection(floating_sitk.GetDirection())
        reference.SetSpacing(new_spacing.tolist())
        reference.SetOrigin(origin.tolist())
        return reference
