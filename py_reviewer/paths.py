"""One convention for filesystem paths: backslashes on screen, forward slashes on disk.

Windows accepts both separators, so they crept in from different sources: the folder
dialog hands back ``F:\\data``, a project file written elsewhere says ``F:/data``, and the
console then shows both forms in a row. Everything shown to the operator goes through
:func:`display_path`, everything written into a project or the settings goes through
:func:`store_path`.
"""
from __future__ import annotations

import ntpath

__all__ = ["display_path", "store_path"]


def _norm(path) -> str:
    if not path:
        return ""
    text = str(path).strip().replace("/", "\\")
    if not text:
        return ""
    # ntpath keeps a UNC prefix ("\\\\server\\share") intact and collapses "a//b", "a\\b"
    return ntpath.normpath(text)


def display_path(path) -> str:
    """The path the way Explorer shows it: backslashes, single separators, no tail slash."""
    return _norm(path)


def store_path(path) -> str:
    """The path the way project files keep it: forward slashes, single separators."""
    return _norm(path).replace("\\", "/")
