import os
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
from janitor import CONFIG, Janitor, JobStatus, Proc

SLEEP = 'import time; time.sleep(120)'
ZOMBIE_PARENT = 'import subprocess,sys,time; subprocess.Popen([sys.executable,"-c","pass"]); time.sleep(120)'
TREE_PARENT = 'import subprocess,sys,time; subprocess.Popen([sys.executable,"-c","import time; time.sleep(120)"]); time.sleep(120)'
STALE = 'gf_zz9_20990101_0001'
LIVE = 'gf_zz9_20990101_0002'
TEST_RE = r'gf_zz9_\d{8}_\d{4,6}'
PROT_PARENT = 'import subprocess,sys,time; subprocess.Popen([sys.executable,"-c",' + repr(TREE_PARENT) + ',"vscode-"+"server"]); time.sleep(120)'


class Stub:
    def __init__(self, statuses):
        self.statuses = statuses

    def fetch(self):
        return self.statuses


class JanitorCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = dict(CONFIG, min_age_s=0, unknown_age_s=0, grace_s=2, job_re=TEST_RE, interval_s=0, log_file=self.tmp.name + '/j.log',
                        pid_file=self.tmp.name + '/j.pid', stop_file=self.tmp.name + '/STOP',
                        train_path=self.tmp.name + '/never/train.py', train_suffix='never/train.py')
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            p.kill()
            p.wait()
        self.tmp.cleanup()

    def spawn(self, code, *argv, argv0=None, cwd=None):
        p = subprocess.Popen([argv0 or sys.executable, '-c', code, *argv], executable=sys.executable, cwd=cwd)
        self.procs.append(p)
        time.sleep(0.5)
        return p

    def janitor(self, statuses, **over):
        return Janitor(dict(self.cfg, **over), Stub(statuses))

    def alive(self, pid):
        p = Proc.read(pid)
        return bool(p) and p.state != 'Z'

    def wait_gone(self, pid, t=5):
        end = time.time() + t
        while time.time() < end and Proc.read(pid):
            time.sleep(0.1)
        return Proc.read(pid) is None

    def children_of(self, pid):
        return [p.pid for p in Proc.snapshot().values() if p.ppid == pid]

    def test_stale_tree_killed_running_kept_others_untouched(self):
        stale = self.spawn(TREE_PARENT, STALE)
        kid = self.children_of(stale.pid)[0]
        live = self.spawn(SLEEP, LIVE)
        other = self.spawn(SLEEP, 'unrelated')
        self.janitor({STALE: 'SUCCEEDED', LIVE: 'RUNNING'}).run_round()
        stale.wait(timeout=5)
        self.assertTrue(self.wait_gone(kid))
        self.assertTrue(self.alive(live.pid))
        self.assertTrue(self.alive(other.pid))

    def test_unknown_job_is_stale(self):
        p = self.spawn(SLEEP, STALE)
        self.janitor({}).run_round()
        p.wait(timeout=5)

    def test_no_dashboard_nothing_stale(self):
        p = self.spawn(SLEEP, STALE)
        self.janitor(None).run_round()
        self.assertTrue(self.alive(p.pid))

    def test_young_untouched(self):
        p = self.spawn(SLEEP, STALE)
        self.janitor({STALE: 'FAILED'}, min_age_s=3600).run_round()
        self.assertTrue(self.alive(p.pid))

    def test_dry_run(self):
        p = self.spawn(SLEEP, STALE)
        self.janitor({STALE: 'FAILED'}, dry_run=True).run_round()
        self.assertTrue(self.alive(p.pid))

    def test_zombie_reaped_via_stale_parent(self):
        parent = self.spawn(ZOMBIE_PARENT, STALE)
        zs = [p for p in Proc.snapshot().values() if p.state == 'Z' and p.ppid == parent.pid]
        self.assertTrue(zs)
        self.janitor({STALE: 'FAILED'}).run_round()
        parent.wait(timeout=5)
        self.assertTrue(self.wait_gone(zs[0].pid, 10))

    def test_zombie_with_live_parent_kept_parent_untouched(self):
        parent = self.spawn(ZOMBIE_PARENT, LIVE)
        self.janitor({LIVE: 'RUNNING'}).run_round()
        self.assertTrue(self.alive(parent.pid))

    def test_train_driver_stale_without_running_job(self):
        train = self.tmp.name + '/train.py'
        p = self.spawn(SLEEP, train)
        self.janitor({}, train_path=train).run_round()
        p.wait(timeout=5)
        q = self.spawn(SLEEP, train)
        self.janitor({'gf_zz9_20990101_0003': 'RUNNING'}, train_path=train).run_round()
        self.assertTrue(self.alive(q.pid))

    def test_stop_file(self):
        open(self.cfg['stop_file'], 'w').close()
        self.assertEqual(self.janitor({}).run(), 'stop')

    def test_idle_exit_after_two_rounds(self):
        j = self.janitor({})
        self.assertEqual(j.run(), 'idle')
        self.assertEqual(j.idle, 2)

    def test_active_job_prevents_idle(self):
        j = self.janitor({LIVE: 'PENDING'})
        j.run_round()
        j.run_round()
        self.assertEqual(j.idle, 0)

    def test_single_instance_guard(self):
        holder = self.janitor({})
        self.assertTrue(holder.acquire())
        self.assertEqual(self.janitor({}).run(), 'locked')
        holder.release()
        self.assertEqual(self.janitor({}).run(), 'idle')

    def test_guard_lock_held_by_live_instance(self):
        a = self.janitor({})
        self.assertTrue(a.acquire())
        self.assertFalse(self.janitor({}).acquire())
        a.release()
        b = self.janitor({})
        self.assertTrue(b.acquire())
        b.release()

    def test_unknown_job_young_kept(self):
        p = self.spawn(SLEEP, STALE)
        self.janitor({}, unknown_age_s=3600).run_round()
        self.assertTrue(self.alive(p.pid))

    def test_bystander_argv0_untouched(self):
        p = self.spawn(SLEEP, STALE, argv0='tail')
        self.janitor({STALE: 'FAILED'}).run_round()
        self.assertTrue(self.alive(p.pid))

    def test_protected_descendants_kept(self):
        root = self.spawn(PROT_PARENT, STALE)
        time.sleep(1.5)
        mid = self.children_of(root.pid)[0]
        grand = self.children_of(mid)[0]
        self.janitor({STALE: 'FAILED'}).run_round()
        root.wait(timeout=5)
        self.assertTrue(self.alive(mid))
        self.assertTrue(self.alive(grand))

    def test_relative_train_driver_matched_and_editor_not(self):
        os.makedirs(self.tmp.name + '/main')
        train = self.tmp.name + '/main/train.py'
        drv = self.spawn(SLEEP, 'main/train.py', cwd=self.tmp.name)
        ed = self.spawn(SLEEP, train, argv0='vim')
        j = self.janitor({'gf_zz9_20990101_0003': 'RUNNING'}, train_path=train)
        j.run_round()
        self.assertEqual(j.idle, 0)
        self.assertTrue(self.alive(drv.pid))
        self.janitor({}, train_path=train).run_round()
        drv.wait(timeout=5)
        self.assertTrue(self.alive(ed.pid))

    def test_identity_check_prevents_wrong_signal(self):
        p = self.spawn(SLEEP, 'unrelated')
        q = Proc.read(p.pid)
        q.start += 100
        self.janitor({}).send(q, 9)
        self.assertTrue(self.alive(p.pid))

    def test_one_dashboard_failing_means_nothing_stale(self):
        class Fake(JobStatus):
            def reachable(self, url):
                return True

            def list_jobs(self, url):
                if url == 'bad':
                    raise RuntimeError('x')
                return []
        self.assertIsNone(Fake(dict(self.cfg, dashboards=['ok', 'bad'])).fetch())
        self.assertEqual(Fake(dict(self.cfg, dashboards=['ok'])).fetch(), {})

    def test_refused_dashboard_skipped(self):
        class Fake(JobStatus):
            def reachable(self, url):
                return url == 'up'

            def list_jobs(self, url):
                return []
        self.assertEqual(Fake(dict(self.cfg, dashboards=['down', 'up'])).fetch(), {})
        self.assertIsNone(Fake(dict(self.cfg, dashboards=['down'])).fetch())


if __name__ == '__main__':
    unittest.main()
