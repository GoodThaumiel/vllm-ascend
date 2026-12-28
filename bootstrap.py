# SPDX-License-Identifier: Apache-2.0
"""Leave the base plugin and its unmodified submodules on their original import paths."""
import os
import sys
from importlib.util import spec_from_file_location

_ROOT = os.path.join(os.path.dirname(__file__), "qwen36_310p_patch_runtime")


class DeltaFinder:
    def find_spec(self, fullname, path=None, target=None):
        relative = MODULES.get(fullname)
        if not relative:
            return None
        origin = os.path.join(_ROOT, relative)
        locations = None
        if relative.endswith("/__init__.py"):
            # Patched packages still have children in the base distribution.
            leaf = fullname.rsplit(".", 1)[-1]
            locations = [os.path.dirname(origin), *(os.path.join(p, leaf) for p in path or ())]
        return spec_from_file_location(fullname, origin, submodule_search_locations=locations)


def activate():
    if not any(isinstance(item, DeltaFinder) for item in sys.meta_path):
        sys.meta_path.insert(0, DeltaFinder())


MODULES = {}  # The builder appends only the affected import paths.
