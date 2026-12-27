"""The errors a translation stops with."""

from __future__ import annotations

from typing import Any


class TranslationRefused(ValueError):
    """The source holds something the target cannot state, or the result failed its verification.

    `certificate` is the certificate as far as it was written, with `status: "refused"` and an
    entry that names the construct, so a caller has the reason in structured form.
    """

    def __init__(self, message: str, certificate: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.certificate = certificate


class Refusal(ValueError):
    """A named construct that stops the translation, before a certificate is attached."""

    def __init__(self, construct: str, explanation: str) -> None:
        super().__init__(explanation)
        self.construct = construct
