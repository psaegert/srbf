"""What a fit holds of its computer: the memory of its processes and the temporary files it has written, together.

One limit holds for both (:data:`FIT_MEMORY_GIB`): on many machines the temporary files lie in memory themselves, and a
method that moves its data into a file needs the space there instead. :class:`srbf.subprocess_adapter.WorkerProcess` looks
at a fit every two seconds and ends one that holds more (docs/adapters.md, Memory limits).

Every byte counts once. Memory that several processes share is divided among them, and a part of a temporary file that is
mapped into memory counts with the file. Everything here is read from ``/proc`` and from the files' own records.
"""
from __future__ import annotations

import os
import stat
from typing import Collection, Iterable, NamedTuple

#: What the processes of one fit may hold in memory and temporary files together, the worker with everything it has loaded
#: among them, and what a fit may use of a graphics card's memory, in GiB.
FIT_MEMORY_GIB, CARD_MEMORY_GIB = 32.0, 24.0


class Held(NamedTuple):
    """Bytes that a fit holds: in the ``memory`` of its processes, and in temporary ``files``."""

    memory: int
    files: int

    @property
    def together(self) -> int:
        return self.memory + self.files


#: The temporary files of a worker: path and bytes by device and inode, so that a file with two names counts once.
Files = dict[tuple[int, int], tuple[str, int]]


def temporary_files(folder: str, pids: Iterable[int]) -> Files:
    """Every file in ``folder``, the worker's own folder for temporary files, and every file outside of it that one of its
    processes ``pids`` holds open and either writes or has deleted already. A file counts with the space it takes, as the
    system reports it."""
    found: Files = {}

    def add(path: str, status: os.stat_result) -> None:
        if stat.S_ISREG(status.st_mode):
            found[status.st_dev, status.st_ino] = (path, status.st_blocks * 512)

    folders = [os.path.realpath(folder)]
    while folders:
        try:
            with os.scandir(folders.pop()) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            folders.append(entry.path)
                        else:
                            add(entry.path, entry.stat(follow_symlinks=False))
                    except OSError:         # deleted while we looked
                        continue
        except OSError:
            continue
    for pid in pids:
        try:
            numbers = os.listdir(f"/proc/{pid}/fd")
        except OSError:                     # the process has ended
            continue
        for number in numbers:
            link = f"/proc/{pid}/fd/{number}"
            try:
                path = os.readlink(link)
                if path.startswith("/"):    # not a pipe or a socket
                    status = os.stat(link)
                    if status.st_nlink == 0 or os.lstat(link).st_mode & stat.S_IWUSR:      # the link is writable if the file is
                        add(path, status)
            except OSError:
                continue
    return found


def written(files: Files, before: Files) -> dict[str, int]:
    """The bytes that each of ``files`` has gained since ``before``, by path, without those that gained none."""
    gained = {path: size - before.get(key, ("", 0))[1] for key, (path, size) in files.items()}
    return {path: size for path, size in gained.items() if size > 0}


def memory_at_most(pids: Iterable[int]) -> int:
    """Bytes that these processes hold in main memory or swapped out, what several of them share counted in each. Never less
    than :func:`memory_of`, and read in no time."""
    held = 0
    for pid in pids:
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8") as fh:
                held += sum(int(line.split()[1]) for line in fh if line.startswith(("VmRSS:", "VmSwap:")))
        except OSError:                     # the process has ended
            continue
    return held * 1024


def memory_of(pids: Iterable[int], files: Collection[str]) -> int:
    """Bytes that these processes hold in main memory or swapped out, shared memory divided among the processes that share
    it, without the mapped parts of ``files``. The system goes through all of the memory for it, about 25 ms per GiB."""
    held = 0
    for pid in pids:
        try:
            with open(f"/proc/{pid}/smaps", encoding="utf-8", errors="surrogateescape") as fh:
                counts = True
                for line in fh:
                    name, _, rest = line.partition(" ")
                    if not name.endswith(":"):                  # a mapping begins: address, rights, offset, device, inode, path
                        fields = line.rstrip("\n").split(None, 5)
                        counts = len(fields) < 6 or fields[5] not in files
                    elif counts and name in ("Pss:", "SwapPss:"):
                        held += int(rest.split()[0])
        except OSError:
            continue
    return held * 1024


__all__ = ["CARD_MEMORY_GIB", "FIT_MEMORY_GIB", "Files", "Held", "memory_at_most", "memory_of", "temporary_files", "written"]
