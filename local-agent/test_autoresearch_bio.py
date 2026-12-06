import importlib.util
import json
import random
import shutil
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "autoresearch_bio", Path(__file__).with_name("autoresearch_bio.py")
)
agent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent)


class GraveyardContextTest(unittest.TestCase):
    def test_canonical_json_uses_javascript_number_format(self):
        self.assertEqual(
            agent.canonical_stringify({"doses": [1.0, 0.000001, 0.0000001, -0.0]}),
            '{"doses":[1,0.000001,1e-7,0]}',
        )

    @unittest.skipUnless(shutil.which("node"), "Node is not installed")
    def test_dose_numbers_match_javascript(self):
        rng = random.Random(42)
        values = [rng.uniform(0, 20) for _ in range(500)] + [1.0, 1e-7, 1e-6, -0.0]
        script = 'let s="";process.stdin.on("data",x=>s+=x);process.stdin.on("end",()=>console.log(JSON.stringify(JSON.parse(s))))'
        expected = subprocess.check_output(
            ["node", "-e", script], input=json.dumps(values).encode(), timeout=10
        ).decode().strip()
        self.assertEqual(agent.canonical_stringify(values), expected)

    def test_prior_failure_is_given_to_model(self):
        target = {"id": "target", "slug": "test", "track": "cell_perturbation"}

        def response(url, **kwargs):
            if url.endswith("/contributors/me"):
                return {"contributor": {"id": "person", "github_handle": "tester"}}
            if "/targets?q=" in url:
                return {"targets": [target]}
            return {
                "graveyard": [
                    {"failure_tags": ["low_signal"], "failure_summary": "Prior attempt failed"}
                ]
            }

        with (
            patch.object(agent, "http_json", side_effect=response),
            patch.object(agent, "http_text", return_value="brief"),
            patch.object(
                agent,
                "query_local_llm",
                return_value='{"perturbations":[{"identifier":"example"}]}',
            ) as model,
        ):
            agent.run_cycle(
                "http://localhost", "key", "http://model", "test", None,
                "test", False, None, Path("unused"), True,
            )
            self.assertIn("Prior attempt failed", model.call_args.args[3])

    def test_rejected_candidate_is_regenerated_and_recommitted(self):
        target = {"id": "target", "slug": "test", "track": "cell_perturbation"}
        commits = []
        reveals = []

        def response(url, **kwargs):
            if url.endswith("/contributors/me"):
                return {"contributor": {"id": "person", "github_handle": "tester"}}
            if "/targets?q=" in url:
                return {"targets": [target]}
            if "/graveyard?" in url:
                return {"graveyard": []}
            if url.endswith("/leases"):
                return {"lease": {"id": "lease"}}
            if url.endswith("/commits"):
                commits.append(kwargs["body"]["commit_hash"])
                return {"commit": {"id": str(len(commits))}}
            if url.endswith("/submissions/reveal"):
                reveals.append(kwargs["body"])
                if len(reveals) == 1:
                    raise RuntimeError('HTTP 400: {"code":"PAYLOAD_CONSTRAINT_VIOLATION","message":"Unknown name"}')
                return {"submission": {"id": "submission"}}
            if "/submissions/" in url:
                return {"submission": {"verification_tier": "tier0_screened"}}
            return {}

        proposals = [
            '{"perturbations":[{"identifier":"bad"}]}',
            '{"perturbations":[{"identifier":"good"}]}',
        ]
        with (
            patch.object(agent, "http_json", side_effect=response),
            patch.object(agent, "http_text", return_value="brief"),
            patch.object(agent, "query_local_llm", side_effect=proposals) as model,
            patch.object(agent, "append_results_tsv"),
        ):
            agent.run_cycle(
                "http://localhost", "key", "http://model", "test", None,
                "test", False, None, Path("unused"), False,
            )
        self.assertEqual(len(commits), 2)
        self.assertNotEqual(commits[0], commits[1])
        self.assertIn("Unknown name", model.call_args.args[3])

    def test_track_a_refuses_text_only_sequence_hallucination_by_default(self):
        target = {"id": "target", "slug": "egfr-ecd", "track": "binder_design"}

        def response(url, **kwargs):
            if url.endswith("/contributors/me"):
                return {"contributor": {"id": "person", "github_handle": "tester"}}
            if "/targets?q=" in url:
                return {"targets": [target]}
            return {}

        with patch.object(agent, "http_json", side_effect=response):
            with self.assertRaisesRegex(RuntimeError, "Text-only LLMs cannot fold"):
                agent.run_cycle(
                    "http://localhost", "key", "http://model", "test", None,
                    "egfr-ecd", False, None, Path("unused"), True,
                )

    def test_broker_defaults_to_cell_perturbation_track(self):
        seen_urls = []
        target = {"id": "target", "slug": "cart-thyroid-sensitization", "track": "cell_perturbation"}

        def response(url, **kwargs):
            seen_urls.append(url)
            if url.endswith("/contributors/me"):
                return {"contributor": {"id": "person", "github_handle": "tester"}}
            if "/targets/next" in url:
                return {"target": target}
            return {"graveyard": []}

        with (
            patch.object(agent, "http_json", side_effect=response),
            patch.object(agent, "http_text", return_value="brief"),
            patch.object(
                agent,
                "query_local_llm",
                return_value='{"perturbations":[{"identifier":"Entinostat"}]}',
            ),
        ):
            agent.run_cycle(
                "http://localhost", "key", "http://model", "test", None,
                None, False, None, Path("unused"), True,
            )
        self.assertTrue(any("track=cell_perturbation" in u for u in seen_urls))


if __name__ == "__main__":
    unittest.main()
