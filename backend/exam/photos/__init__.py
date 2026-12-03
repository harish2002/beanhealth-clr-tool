"""
BeanHealth CLR — Nine-photo gaze examination (upload mode: head still, eyes move).

    from exam.photos import examine_photos
    result = examine_photos({"primary": rgb, "right": rgb, ...})
"""

from exam.photos.examine import PHOTO_EXAM_VERSION, examine_photos
from exam.photos.models import ALL_POSITIONS, GAZE_POSITIONS, TILT_POSITIONS, PhotoExamResult

__all__ = ["ALL_POSITIONS", "GAZE_POSITIONS", "PHOTO_EXAM_VERSION", "TILT_POSITIONS", "PhotoExamResult",
           "examine_photos"]
