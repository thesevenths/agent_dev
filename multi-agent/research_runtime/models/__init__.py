"""ModelSpec / ExperimentSpec and strict proposal validation.

SciNet++ config menu is NOT the boundary of model design. ModelSpec expresses
an architecture graph (modules + connections + tensor shapes + losses) so the
LLM can propose structures that do not exist in any predefined menu.

Four judgement layers are kept separate:
  1. protocol legality   -- schema validates
  2. architecture legality -- known modules, valid connections, shape math
  3. resource executability -- parameter/compute estimate within budget
  4. scientific validity -- ONLY real experiments can decide (never schema)
"""
from .model_spec import (
    MODEL_PRIMITIVES,
    ArchitectureValidationError,
    ExperimentSpecV2,
    ModelSpec,
    ModelModule,
    ModelConnection,
    TensorShape,
    validate_architecture,
    validate_proposal_strict,
)
from .model_execution import ModelExecutionResult, execute_model_spec

__all__ = [
    "ModelSpec", "ModelModule", "ModelConnection", "TensorShape",
    "ExperimentSpecV2", "MODEL_PRIMITIVES",
    "validate_architecture", "validate_proposal_strict",
    "ArchitectureValidationError", "ModelExecutionResult", "execute_model_spec",
]
