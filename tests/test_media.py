"""The one list of video extensions, and the scripts that must use it."""
import os
from pathlib import Path

import pytest

import media
from _pipeline import load

ROOT = Path(__file__).parent.parent
SCRIPTS = ["video_to_mp3.py", "dashboard.py", "mp3_to_json.py"]


@pytest.mark.parametrize("name", [
    "lecture.mp4", "Lecture.MP4", "clip.AvI", "talk.mkv", "talk.MOV", "a.b.mp4",
])
def test_a_video_name_is_recognised_in_any_case(name):
    assert media.is_video(name) is True


@pytest.mark.parametrize("name", ["notes.txt", "mp4", "lecture.mp3", "lecture.mp4.mp3", ""])
def test_other_names_are_not_videos(name):
    assert media.is_video(name) is False


@pytest.mark.parametrize("name, expected", [
    ("lecture.mp4", "lecture"),
    ("Lecture.MOV", "Lecture"),
    ("lecture.mp3", "lecture.mp3"),
    ("lecture", "lecture"),
])
def test_the_video_extension_is_stripped_in_any_case(name, expected):
    assert media.strip_video_extension(name) == expected


def test_every_extension_is_four_characters_for_the_strip_to_be_right():
    assert {len(ext) for ext in media.VIDEO_EXTENSIONS} == {4}


def test_the_transcriber_strips_an_uppercase_video_extension_from_a_title():
    ns = load("mp3_to_json.py", functions=["split_audio_name"],
              namespace={"os": os, "strip_video_extension": media.strip_video_extension})
    assert ns["split_audio_name"]("audios/3_Intro.MP4.mp3") == ("3", "Intro")


@pytest.mark.parametrize("script", SCRIPTS)
def test_no_script_keeps_its_own_list_of_extensions(script):
    source = (ROOT / script).read_text(encoding="utf-8")
    assert "from media import" in source
    for extension in media.VIDEO_EXTENSIONS:
        assert f"'{extension}'" not in source and f'"{extension}"' not in source
