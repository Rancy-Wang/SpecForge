"""Output softcap. Padded rows are retained for binding, never for scoring."""

from dataclasses import dataclass
from typing import ClassVar

from .._validation import positive_int, positive_number
from .base import TargetLogitSpec


@dataclass(frozen=True, kw_only=True)
class SoftcapLogitTransformSpec(TargetLogitSpec):
    type: ClassVar[str] = "softcap"
    softcap: float
    valid_vocab_size: int
    selector_softcap_mode: str

    def __post_init__(self):
        positive_number("softcap", self.softcap)
        positive_int("valid_vocab_size", self.valid_vocab_size)
        if self.selector_softcap_mode != "after_correction":
            raise ValueError("Inkling2 requires selector_softcap_mode=after_correction")
