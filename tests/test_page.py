"""The page's script, run by Node in a stand-in for the browser: see page.js."""
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
SCRIPT = Path(__file__).with_name("page.js")

pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node to run the page's script")


@pytest.mark.parametrize("check", [
    "only an administrator can preview and import a checked file",
    "a first password opens only the password form",
    "the link of the previous course is cleared",
    "a late link is dropped",
    "a late link is dropped after coming back too",
    "a late answer to a question is dropped",
    "a late status is dropped",
    "a late list of students is dropped",
    "a language is remembered for the course it was set for",
    "a shared account is offered to its own course only",
])
def test_the_page(check):
    done = subprocess.run([NODE, str(SCRIPT), check], capture_output=True, text=True, encoding="utf-8", timeout=30)

    assert done.returncode == 0, done.stderr
