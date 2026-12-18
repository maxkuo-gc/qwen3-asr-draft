"""The one exception this package raises on purpose."""


class InputError(ValueError):
    """Something the user can fix. The command line prints the message without a traceback."""
