"""Launcher tests use a fake uv; no database, model API or investigation runs."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class InvestigationLauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='narrative-launcher-test-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.project = self.root / 'project'
        self.project.mkdir()
        self.script = self.project / 'run_one_investigation.sh'
        shutil.copyfile(Path(__file__).with_name('run_one_investigation.sh'), self.script)
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        self.log = self.root / 'calls.jsonl'
        fake = self.bin / 'uv'
        fake.write_text('#!' + sys.executable + '\n' + '''
import json, os, sys
with open(os.environ['FIXTURE_LOG'], 'a') as out:
    out.write(json.dumps({'args':sys.argv[1:], 'cwd':os.getcwd()})+'\\n')
args = sys.argv[1:]
assert args[:3] == ['run', '--locked', 'python']
if args[3] == 'list_empty_investigations.py':
    count = int(os.environ.get('FIXTURE_IDS', '0'))
    print('Fixture listing header')
    for number in range(1, count+1):
        print(number)
    status = int(os.environ.get('FIXTURE_LIST_EXIT', '0'))
    if status: print('fixture listing error', file=sys.stderr)
elif args[3] == 'investigate.py':
    status = int(os.environ.get('FIXTURE_RUN_EXIT', '0'))
    if status: print('fixture investigation error', file=sys.stderr)
else:
    raise AssertionError('Unexpected fake-uv command')
sys.exit(status)
''')
        fake.chmod(0o755)
        self.env = dict(os.environ, PATH=str(self.bin) + os.pathsep + os.environ['PATH'],
                        FIXTURE_LOG=str(self.log), POSTGRES_DSN='dbname=fixture')

    def launch(self, *args, **env):
        return subprocess.run(['bash', str(self.script), *args], cwd=self.root,
                              env=dict(self.env, **env), text=True, capture_output=True)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_empty_queue_does_not_run_investigation(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('No pending investigations', result.stderr)
        self.assertEqual(len(self.calls()), 1)
        self.assertEqual(self.calls()[0]['cwd'], str(self.project))
        self.assertEqual(self.calls()[0]['args'][4:], ['--dsn', 'dbname=fixture', '--skip-ollama'])

    def test_large_listing_runs_only_first_without_sigpipe(self):
        result = self.launch(FIXTURE_IDS='10000')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.calls()), 2)
        self.assertEqual(self.calls()[1]['args'],
                         ['run', '--locked', 'python', 'investigate.py', '1', '--dsn', 'dbname=fixture'])
        self.assertIn('Investigation 1 completed.', result.stdout)

    def test_listing_failure_is_visible_and_retains_exit(self):
        result = self.launch(FIXTURE_LIST_EXIT='42')
        self.assertEqual(result.returncode, 42)
        self.assertIn('fixture listing error', result.stderr)
        self.assertIn('Failed to list pending investigations (exit 42)', result.stderr)
        self.assertNotIn('No pending investigations', result.stderr)
        self.assertEqual(len(self.calls()), 1)

    def test_investigation_failure_is_visible_and_retains_exit(self):
        result = self.launch(FIXTURE_IDS='1', FIXTURE_RUN_EXIT='17')
        self.assertEqual(result.returncode, 17)
        self.assertIn('fixture investigation error', result.stderr)
        self.assertIn('Investigation 1 failed (exit 17)', result.stderr)

    def test_explicit_dsn_with_spaces_overrides_environment(self):
        dsn = 'host=/fixture socket dbname=explicit user=fixture'
        result = self.launch(dsn, FIXTURE_IDS='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        for call in self.calls():
            self.assertEqual(call['args'][call['args'].index('--dsn')+1], dsn)


if __name__ == '__main__':
    unittest.main()
