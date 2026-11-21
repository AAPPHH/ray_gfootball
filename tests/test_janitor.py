import os
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
from janitor import CONFIG, Janitor, Proc

SLEEP = 'import time; time.sleep(120)'
ZOMBIE_PARENT = 'import subprocess,sys,time; subprocess.Popen([sys.executable,"-c","pass"]); time.sleep(120)'
TREE_PARENT = 'import subprocess,sys,time; subprocess.Popen([sys.executable,"-c","import time; time.sleep(120)"]); time.sleep(120)'
STALE = 'gf_e1_20990101_0001'
LIVE = 'gf_e2_20990101_0002'


class Stub:
    def __init__(self, statuses):
        self.statuses = statuses

    def fetch(self):
        return self.statuses


class JanitorCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = dict(CONFIG, min_age_s=0, grace_s=2, interval_s=0, log_file=self.tmp.name + '/j.log',
                        pid_file=self.tmp.name + '/j.pid', stop_file=self.tmp.name + '/STOP',
                        train_path=self.tmp.name + '/never/train.py')
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            p.kill()
            p.wait()
        self.tmp.cleanup()

    def spawn(self, code, *argv):
        p = subprocess.Popen([sys.executable, '-c', code, *argv])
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
        self.janitor({'gf_e3_20990101_0003': 'RUNNING'}, train_path=train).run_round()
        self.assertTrue(self.alive(q.pid))

    def test_stop_file(self):
        open(self.cfg['stop_file'], 'w').close()
        self.assertEqual(self.janitor({}).run(), 'stop')

    def test_idle_exit_after_two_rounds(self):
        j = self.janitor({})
        self.assertEqual(j.run(), 'idle')
        self.assertEqual(j.idle, 2)
        self.assertFalse(os.path.exists(self.cfg['pid_file']))

    def test_active_job_prevents_idle(self):
        j = self.janitor({LIVE: 'PENDING'})
        j.run_round()
        j.run_round()
        self.assertEqual(j.idle, 0)

    def test_single_instance_guard(self):
        holder = self.spawn(SLEEP, 'janitor')
        with open(self.cfg['pid_file'], 'w') as f:
            f.write(str(holder.pid))
        self.assertEqual(self.janitor({}).run(), 'locked')
        self.assertTrue(os.path.exists(self.cfg['pid_file']))
        holder.kill()
        holder.wait()
        self.assertEqual(self.janitor({}).run(), 'idle')


if __name__ == '__main__':
    unittest.main()
