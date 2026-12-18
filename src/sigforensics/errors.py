"""Errors that are safe to show to the person running the tool."""


class UserError(Exception):
    """The input cannot be analysed. The message is shown to the user."""


class EncryptedPdf(UserError):
    """The PDF asks for a password. This tool does not remove passwords."""


class EmptyInk(UserError):
    """No stroke pixels were found in a signature crop."""
