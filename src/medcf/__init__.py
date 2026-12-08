"""Medical counterfactual explanations for skin-lesion classification.

The package is organised around four concerns:

* ``medcf.data`` -- lesion-level splits and the HAM10000 data pipeline.
* ``medcf.diffusion`` -- noise schedules, U-Nets, DDPM models and samplers.
* ``medcf.classifiers`` -- the frozen diagnostic classifiers being explained.
* ``medcf.counterfactuals`` / ``medcf.analysis`` -- generation and reliability
  analysis (implemented in later phases).
"""

from __future__ import annotations

__version__ = "0.1.0"

CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
NUM_CLASSES = len(CLASSES)

__all__ = ["CLASSES", "NUM_CLASSES", "__version__"]
