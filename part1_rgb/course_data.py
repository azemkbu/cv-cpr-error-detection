"""Load the course-provided video and submission helpers."""

import os
import sys
from pathlib import Path

starter = Path(
    os.environ.get("CPR_STARTER", "/projectnb/cs541/materials/cpr_challenge/starter")
)
if starter.is_dir():
    sys.path.insert(0, str(starter))

from cpr_data import check_submission, data_file, video_file

__all__ = ["check_submission", "data_file", "video_file"]
