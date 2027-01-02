"""What each protocol froze, by dev id (:data:`srbf.releases.PROTOCOL_DEV`): the fingerprint of every shipped method's
answer path (:func:`srbf.answer_path.answer_paths`), of the two judges' sources (:func:`srbf.answer_path.judge_digests`)
and of the repository files the protocol runs with (:data:`srbf.answer_path.FROZEN_FILES`: environment locks, configs,
the timing ladder).

Written by ``scripts/freeze_paths.py`` on the day a dev id is tagged; not edited by hand. Under a frozen dev id nothing
it names may move (``tests/test_frozen_paths.py``): a method or a file added later is new, not moved, and joins the set
with ``--add``; a change to an entry is written with ``--update KEY`` in the pull request that makes it, so the diff
shows which method's results it touches.

The answer replay's group (``answers``, :mod:`srbf.answer_replay`) gives each method the digest of its answers, or
``unrepeatable`` when two replays of the same code disagreed. :data:`UNREPEATABLE` names those methods per dev id that
froze answers: their answers are not held, only their fingerprint and request replay are.
"""
from __future__ import annotations

FROZEN: dict[str, dict[str, dict[str, str]]] = {}

#: Per dev id that froze answers, the methods frozen as ``unrepeatable`` (written with the set, from its answers group).
UNREPEATABLE: dict[str, list[str]] = {}
