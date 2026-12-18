# SPDX-License-Identifier: Apache-2.0
"""Select the patched package before an editable base checkout can shadow it."""

import sys
from importlib.util import spec_from_file_location
from pathlib import Path


class Qwen36AscendFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "vllm_ascend":
            return None
        root = Path(__file__).resolve().with_name("qwen36_310p_patch_runtime") / "vllm_ascend"
        return spec_from_file_location(fullname, root / "__init__.py", submodule_search_locations=[str(root)])


def activate():
    if not any(isinstance(finder, Qwen36AscendFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, Qwen36AscendFinder())
