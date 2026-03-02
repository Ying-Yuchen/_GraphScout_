# graph_retool/generator/exploration/codeblock.py
from __future__ import annotations
import re
from typing import Optional


def extract_first_code_block(text: str) -> Optional[str]:
    """
    Extract the first <code>...</code> block from LLM output.
    If it contains ```python ...```, extract inside.
    """
    m = re.search(r"<code>(.*?)</code>", text, flags=re.DOTALL | re.IGNORECASE)
    if not m:
        return None
    code_block = m.group(1)

    m2 = re.search(r"```python(.*?)```", code_block, flags=re.DOTALL | re.IGNORECASE)
    if m2:
        return m2.group(1).strip()
    return code_block.strip()
