"""RadContour: text-prompted 3D segmentation of CT, MRI and PET volumes with frozen multimodal LLMs.

    import radcontour
    res = radcontour.segment("scan.nii.gz", ["liver", "spleen"], modality="CT", out_dir="results/scan")
    res.masks["liver"]          # (z, y, x) bool
    res.volume_ml("liver")

No training, no segmentation network: a general-purpose multimodal LLM plans the target from free text, localizes it
coarse to fine on rendered slices, traces closed outlines on keyframes, and deterministic geometry assembles them into
a 3D mask. Research use only; not a medical device.
"""

__version__ = "1.0.0"

from .api import Result, segment  # noqa: E402
from .loaders import Scan, list_series, load  # noqa: E402
from .pipeline import Config, make_config  # noqa: E402

__all__ = ["segment", "Result", "load", "list_series", "Scan", "Config", "make_config", "__version__"]
