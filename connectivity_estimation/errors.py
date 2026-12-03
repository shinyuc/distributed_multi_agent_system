"""Numerical and input failures in standalone estimator steps."""

from typing import Literal

StepErrorCode = Literal[
    "invalid_denominator",
    "nonfinite",
    "missing_message",
    "duplicate_message",
    "unexpected_neighbor",
    "invalid_stamp",
    "invalid_geometry",
]


class EstimatorStepError(RuntimeError):
    """Failure details for a step whose candidate must not be committed."""

    code: StepErrorCode
    quantity: str
    value: float | None

    def __init__(
        self, code: StepErrorCode, quantity: str, detail: str, *, value: float | None = None,
    ) -> None:
        super().__init__(detail)
        self.code = code
        self.quantity = quantity
        self.value = value
