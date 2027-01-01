"""The one error type that the CLI turns into a message instead of a traceback."""


class RiskInputError(ValueError):
    """The input is wrong or insufficient, so no report can be produced."""
