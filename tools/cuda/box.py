"""A GPU machine's cache, VOXASR_BOX_CACHE, as tools/cuda/common.sh sets it: from the environment, else common.sh's
default, so the default lives in one place."""

import subprocess
from pathlib import Path


def cache() -> str:
    common = Path(__file__).resolve().with_name("common.sh")
    return subprocess.run(["bash", "-c", '. "$1" > /dev/null && printf %s "$VOXASR_BOX_CACHE"', "bash", str(common)],
                          capture_output=True, text=True, check=True).stdout
