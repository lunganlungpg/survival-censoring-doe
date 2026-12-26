"""survdoe: optimal designs for experiments that wait for an event."""

from .cox import cox_information, partial_loglik
from .design import Design, best_inspections, efficiency, evaluate, information, optimise
from .fit import fit, frailty_loglik
from .model import Model

__all__ = [
    "Design",
    "Model",
    "best_inspections",
    "cox_information",
    "efficiency",
    "evaluate",
    "fit",
    "frailty_loglik",
    "information",
    "optimise",
    "partial_loglik",
]
__version__ = "0.1.0"
