"""
scPhenoAudit: Confounding-audit and statistical-calibration toolkit for
bulk-to-single-cell phenotype mapping.
"""

__version__ = "1.0.1"

from .core import (
    compute_regulon_activity,
    scphenoaudit_map,
    run_scissor_baseline,
    run_scpas_baseline,
    run_linear_corr_baseline,
    run_linear_corr_chunked,
    run_lp_sgl_baseline,
)

__all__ = [
    "__version__",
    "compute_regulon_activity",
    "scphenoaudit_map",
    "run_scissor_baseline",
    "run_scpas_baseline",
    "run_linear_corr_baseline",
    "run_linear_corr_chunked",
    "run_lp_sgl_baseline",
]
