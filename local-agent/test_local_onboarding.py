"""Run with UNCRACKED_TEST_BASE pointing at a disposable local dev server."""

import json
import os
import unittest
import urllib.parse
import urllib.request


@unittest.skipUnless(os.environ.get("UNCRACKED_TEST_BASE"), "local server not configured")
class LocalOnboardingTest(unittest.TestCase):
    def test_new_key_authenticates_across_routes(self):
        base = os.environ["UNCRACKED_TEST_BASE"].rstrip("/")
        if urllib.parse.urlparse(base).hostname not in {"localhost", "127.0.0.1", "::1"}:
            self.fail("UNCRACKED_TEST_BASE must point to a local development server")
        body = json.dumps({"terms_accepted": True, "github_handle": "http-test"}).encode()
        request = urllib.request.Request(
            base + "/api/v1/contributors/onboard",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            account = json.load(response)

        request = urllib.request.Request(
            base + "/api/v1/contributors/me",
            headers={"Authorization": "Bearer " + account["api_key"]},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            profile = json.load(response)
        self.assertEqual(profile["contributor"]["id"], account["contributor"]["id"])


if __name__ == "__main__":
    unittest.main()
