#!/usr/bin/env python3
"""Offline test for track.tracking_uri() endpoint resolution. Stdlib only.

ping() is monkeypatched, so no network is touched. Run: python3 scripts/test_track_offline.py
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track  # noqa: E402

NAS, LOCAL = track.CANDIDATE_URIS[0], track.CANDIDATE_URIS[1]


class TrackingUriTest(unittest.TestCase):
    def setUp(self):
        self._env = os.environ.pop("TRACKING_URI", None)
        self._root, self._ping = track.REPO_ROOT, track.ping
        self.tmp = tempfile.TemporaryDirectory()
        track.REPO_ROOT = Path(self.tmp.name)  # an empty repo: no .env
        self.probed: list[str] = []
        self.alive: set[str] = set()

        def fake_ping(uri=None, timeout=5.0):
            self.probed.append(uri)
            return uri in self.alive

        track.ping = fake_ping

    def tearDown(self):
        track.ping, track.REPO_ROOT = self._ping, self._root
        os.environ.pop("TRACKING_URI", None)
        if self._env is not None:
            os.environ["TRACKING_URI"] = self._env
        self.tmp.cleanup()

    def resolve(self) -> tuple[str, str]:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            uri = track.tracking_uri()
        return uri, err.getvalue()

    def test_explicit_but_dead_stays_strict(self):
        os.environ["TRACKING_URI"] = "http://dead.example:1"
        self.alive = {NAS, LOCAL}
        self.assertEqual(self.resolve()[0], "http://dead.example:1")
        self.assertEqual(self.probed, [])

    def test_dotenv_wins_over_probing(self):
        (track.REPO_ROOT / ".env").write_text('TRACKING_URI="http://env.example:2"\n')
        self.alive = {NAS, LOCAL}
        self.assertEqual(self.resolve()[0], "http://env.example:2")
        self.assertEqual(self.probed, [])

    def test_nas_preferred_when_both_answer(self):
        self.alive = {NAS, LOCAL}
        uri, err = self.resolve()
        self.assertEqual(uri, NAS)
        self.assertIn(NAS, err)

    def test_local_chosen_when_nas_dead(self):
        self.alive = {LOCAL}
        uri, err = self.resolve()
        self.assertEqual(uri, LOCAL)
        self.assertEqual(self.probed, [NAS, LOCAL])
        self.assertIn(LOCAL, err)

    def test_none_answers_returns_first_candidate(self):
        uri, err = self.resolve()
        self.assertEqual(uri, NAS)
        self.assertIn("no candidate answered", err)


if __name__ == "__main__":
    unittest.main(verbosity=2)
