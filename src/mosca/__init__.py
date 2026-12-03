"""Mosca_Loca: Connectome-grounded prototypes on Apple Silicon Mac Mini."""

from mosca.runtime import configure_threads

# Thread pinning MUST happen before importing numpy, scipy, pyarrow, cv2, or sklearn.
configure_threads()

__version__ = "0.1.0"
__all__ = ["__version__", "configure_threads"]
