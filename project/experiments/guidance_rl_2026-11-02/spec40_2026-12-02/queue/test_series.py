"""Regression checks for one-at-a-time submission, no scheduler access."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import series


class SerialTrainingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.state = {'current': {'arm':'main','job':'123','attempt':1},'history':[]}
        self.path = patch.object(series,'STATE',Path(self.temp.name)/'state.json')
        self.path.start()
        self.addCleanup(self.path.stop)
        self.acct={'jobname':'vs40-main','exit_status':'0','failed':'0','deleted_by':'NONE'}

    def test_running_or_waiting_never_submits(self):
        with patch.object(series,'scheduler') as cmd:
            for status in ('r','qw','hqw'):
                series.tick(self.state,{'123':('vs40-main',status)})
            cmd.assert_not_called()

    def test_release_and_results_required(self):
        with patch.object(series,'account',return_value=self.acct), patch.object(series,'scheduler',return_value='456') as cmd:
            with patch.object(series,'accepted',return_value=False):
                series.tick(self.state,{})
                cmd.assert_not_called()
            with patch.object(series,'accepted',return_value=True):
                series.tick(self.state,{})
                self.assertEqual(self.state['current']['arm'],'fixed')
                self.assertEqual(self.state['current']['job'],'456')
                series.tick(self.state,{'456':('vs40-fixed','qw')})
                cmd.assert_called_once()

    def test_cancellation_and_unconfirmed_submission(self):
        with patch.object(series,'account',return_value={**self.acct,'deleted_by':'yzhou25'}), patch.object(series,'scheduler') as cmd:
            series.tick(self.state,{})
            self.assertIn('terminal',self.state)
            cmd.assert_not_called()
        self.state.pop('terminal')
        self.state['pending']={'arm':'fixed','name':'vs40-fixed','attempt':1}
        with patch.object(series,'scheduler') as cmd:
            with self.assertRaises(RuntimeError):series.tick(self.state,{})
            series.tick(self.state,{'456':('vs40-fixed','qw')})
            cmd.assert_not_called()
            self.assertEqual(self.state['current']['job'],'456')


if __name__=='__main__':
    unittest.main()
