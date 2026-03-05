from __future__ import annotations

import re


def convert_to_safe_filename(name: str) -> str:
    latex_mappings = {
        r"\\widehat\{P\}": "P_hat",
        r"\\mathbb\{P\}": "P",
        r"\\widehat\{\\vartheta\}": "theta_hat",
        r"\\widehat\{\\mathbb\{P\}\}": "P_hat",
        r"\\vartheta": "theta",
        r"\^\*": "_star",
    }
    for pattern, replacement in latex_mappings.items():
        name = re.sub(pattern, replacement, name)

    name = re.sub(r"\$", "", name)
    name = re.sub(r"\s+", "_", name)

    return name.strip("_").strip(".").lower()
