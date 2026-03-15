from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class OCRTextBlock:
    text: str
    confidence: float
    bbox: list[list[int]]


class OCRAdapter(Protocol):
    def extract(self, image: np.ndarray) -> list[OCRTextBlock]:
        ...

    def extract_text(
        self,
        image: np.ndarray,
        allowlist: str | None = None,
    ) -> tuple[str, float]:
        ...
