# ModelSpec Support Matrix (P1)

Baseline HEAD: `fece08c9f4f906ce1a9cba3a6fddc14563e1ba1c`
Authority: `models/model_execution.py:execute_model_spec` (the ONLY real builder/executor).

## Module status

| Primitive | Status | Evidence | Rejection |
|---|---|---|---|
| MLP | SUPPORTED | maps `hidden_dim/units` → `model.predictor_hidden` real override | — |
| Encoder | SUPPORTED | same predictor_hidden override | — |
| Decoder | SUPPORTED | parameterised override | — |
| JEPAPredictor | SUPPORTED | real builder path | — |
| VICRegVariance | SUPPORTED | real builder path | — |
| VICRegCovariance | SUPPORTED | real builder path | — |
| TemporalPrediction | SUPPORTED | real builder path | — |
| ProjectionHead | SUPPORTED | real builder path | — |
| CNN | BLOCKED | no real SciNet++ builder | `ValueError: primitive has no real builder` |
| RNN | BLOCKED | no real SciNet++ builder | rejected |
| Transformer | BLOCKED | no real SciNet++ builder | rejected |
| Attention | BLOCKED | no real SciNet++ builder | rejected |
| ResidualBlock | BLOCKED | no real SciNet++ builder | rejected |
| Normalization | BLOCKED | no real SciNet++ builder | rejected |
| CustomLoss | BLOCKED | no real SciNet++ builder | rejected |
| CUSTOM | BLOCKED | sandbox not implemented | `LEVEL3_BLOCKED` |

## Graph semantics

- `models/model_spec.py:validate_architecture` enforces: unique module_id, known
  primitive, connection endpoints, no orphan modules, DAG (cycle detection).
- Tensor shapes are validated for schema legality, NOT compiled into a backend
  graph. The supported execution path is a **finite parameterised model** whose
  topology is fixed by SciNet++; connections do NOT build arbitrary graphs.
- Therefore the system MUST NOT be advertised as a general architecture compiler.
  Claimed scope: finite parameterised JEPA/VICReg-style configurations.

## Verification status

- STATIC_PASS: registry/rejection behavior (unit tests).
- DYNAMIC_PASS: **BLOCKED** — real SciNet++ not installed (torch missing,
  SCINET_PYTHON unset). No claimed real training execution.
- Forged module / unmapped primitive → rejected (negative tests exist).

## P1 decision

Implemented as finite parameterised model with explicit BLOCKED registry for all
unsupported modules. This satisfies "明确技术限制和拒绝策略"; no general topology
compiler is claimed.
