import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[3] / 'VerifierScientist/experiments/guidance_rl_2026-11-02/control/finalize_authorized_launch.py'
spec = importlib.util.spec_from_file_location('authorized_launch', SCRIPT)
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)


class AuthorizedLaunchTests(unittest.TestCase):
    def test_stale_code_never_reaches_preflight_or_authorizes(self):
        with patch.object(launch, 'fingerprint', return_value={'changed': True}), patch.object(launch, 'preflight') as preflight:
            with self.assertRaisesRegex(ValueError, 'changed'):
                launch.authorize({}, {'fingerprint': {'old': True}})
            preflight.assert_not_called()

    def test_fixture_failure_and_budget_increase_do_not_create_approval(self):
        with TemporaryDirectory() as directory:
            exp = Path(directory); (exp / 'control').mkdir()
            (exp / 'control/user_authorization.json').write_text(json.dumps({'max_api_usd': 10}))
            with patch.object(launch, 'EXP', exp), patch.object(launch, 'fingerprint', return_value={}), patch.object(launch, 'preflight', side_effect=ValueError('fixture incomplete')) as preflight:
                with self.assertRaisesRegex(ValueError, 'exactly USD 10'):
                    launch.authorize({'api': {'max_usd': 11}}, {'fingerprint': {}})
                preflight.assert_not_called()
                with self.assertRaisesRegex(ValueError, 'fixture incomplete'):
                    launch.authorize({'api': {'max_usd': 10}}, {'fingerprint': {}})
            self.assertFalse((exp / 'control/review_approved.json').exists())
