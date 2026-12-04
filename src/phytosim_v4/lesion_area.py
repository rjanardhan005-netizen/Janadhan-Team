"""Offline measurement for reviewed binary masks. No disease thresholds are shipped."""
from bisect import bisect_right
import numpy as np


def measure(leaf, lesion, *, quality_ok, localized, reviewed, crop, disease, scales=None):
    """Use a common pixel grid. Only explicitly reviewed, localized lesions are measurable.

    scales maps (crop, disease) to a source and four lower-inclusive stage boundaries
    in fractional units. An ordinal prediction never supplies a mask or a threshold.
    """
    def abstain(reason):
        return dict(status="withheld", reason=reason, fraction=None, stage=None)
    if not quality_ok or not localized or not reviewed:
        return abstain("Requires a clear single leaf and reviewed localized damage")
    if leaf is None or lesion is None:
        return abstain("Missing mask")
    leaf, lesion = np.asarray(leaf), np.asarray(lesion)
    if leaf.ndim != 2 or leaf.shape != lesion.shape or not leaf.size:
        return abstain("Masks need matching two-dimensional grids")
    if any(not np.isin(m, [0, 1, 255]).all() for m in (leaf, lesion)):
        return abstain("Nonbinary mask")
    leaf, lesion = leaf.astype(bool), lesion.astype(bool)
    if not leaf.any() or (lesion & ~leaf).any():
        return abstain("Empty leaf or lesion outside leaf")
    fraction = int(lesion.sum()) / int(leaf.sum())
    result = dict(status="experimental", fraction=fraction, stage=None,
                  leaf_pixels=int(leaf.sum()), affected_pixels=int(lesion.sum()))
    scale = (scales or {}).get((crop, disease))
    if scale:
        cuts = scale["boundaries"]
        if not scale.get("source") or len(cuts)!=4 or not 0 < cuts[0] < cuts[1] < cuts[2] < cuts[3] <= 1:
            raise ValueError("A cited disease scale needs four increasing fractional cutoffs")
        result.update(stage=bisect_right(cuts, fraction), source=scale["source"])
    return result
