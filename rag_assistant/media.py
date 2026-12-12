"""The video formats the pipeline accepts, in one place.

The dashboard, the converter and the transcriber each need to recognise a
video by its name; keeping their own lists let them drift apart.
"""
import os

VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mkv', '.mov')


def is_video(name):
    """Whether a filename ends in a video extension, in any letter case."""
    return name.lower().endswith(VIDEO_EXTENSIONS)


def strip_video_extension(name):
    """The name without a trailing video extension, in any letter case."""
    return os.path.splitext(name)[0] if is_video(name) else name
