import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import janitor
from janitor import Janitor, Proc, Registry

SLEEP = 'import time; time.sleep(120)'
WITH_CHILD = 'import subprocess,sys,time; c=subprocess.Popen([sys.executable,"-c","import time; time.sleep(120)"]); print(c.pid, flush=True); time.sleep(120)'
WITH_ZOMBIE = 'import os,time\nc=os.fork()\nif c==0: os._exit(0)\nprint(c, flush=True)\ntime.sleep(120)'


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        d = self.dir.name
        self.cfg = {
            'registry_file': d + '/reg.jsonl', 'stop_file': d + '/STOP', 'pid_file': d + '/j.pid',
            'log_file': d + '/j.log', 'lock_file': d + '/j.lock', 'grace_s': 1, 'interval_s': 0.2, 'poll_s': 0.05,
        }
        self.statuses = {}
        self.procs = []
        self.extra = []
        self.now = time.time()

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
            p.wait()
        for pid in self.extra:
            try:
                os.kill(pid, 9)
            except OSError:
                pass
        self.dir.cleanup()

    def spawn(self, code=SLEEP, *args, child=False):
        p = subprocess.Popen([sys.executable, '-c', code, *args], stdout=subprocess.PIPE if child else None, text=True)
        self.procs.append(p)
        if child:
            cpid = int(p.stdout.readline())
            self.extra.append(cpid)
            time.sleep(0.2)
            return p, cpid
        return p

    def janitor(self, **over):
        cfg = dict(self.cfg, **over)
        return Janitor(cfg, fetch=lambda: self.statuses, now=lambda: self.now)

    def register(self, p, job=None):
        return Janitor.register(p.pid, job, 'test', config=self.cfg)

    def log_text(self):
        with open(self.cfg['log_file']) as f:
            return f.read()

    def entries(self):
        return Registry(self.cfg['registry_file']).load()

    @staticmethod
    def alive(pid):
        p = Proc.read(pid)
        return bool(p and p.state != 'Z')

    def wait_gone(self, pid, t=5):
        end = time.time() + t
        while time.time() < end and self.alive(pid):
            time.sleep(0.05)
        return not self.alive(pid)


class TestRound(Base):
    def test_terminal_kills_tree(self):
        p, cpid = self.spawn(WITH_CHILD, child=True)
        self.register(p, 'gf_a')
        self.statuses = {'gf_a': 'SUCCEEDED'}
        self.janitor().round()
        p.wait(timeout=5)
        self.assertTrue(self.wait_gone(cpid))
        self.assertEqual(self.entries(), [])

    def test_running_and_pending_kept(self):
        a, b = self.spawn(), self.spawn()
        self.register(a, 'gf_a')
        self.register(b, 'gf_b')
        self.statuses = {'gf_a': 'RUNNING', 'gf_b': 'PENDING'}
        self.janitor().round()
        self.assertIsNone(a.poll())
        self.assertIsNone(b.poll())
        self.assertEqual(len(self.entries()), 2)

    def test_multi_job_needs_all_terminal(self):
        a = self.spawn()
        self.register(a, 'gf_a,gf_b')
        self.statuses = {'gf_a': 'SUCCEEDED', 'gf_b': 'RUNNING'}
        self.janitor().round()
        self.assertIsNone(a.poll())
        self.statuses = {'gf_a': 'SUCCEEDED', 'gf_b': 'FAILED'}
        self.janitor().round()
        a.wait(timeout=5)

    def test_unregistered_same_job_untouched(self):
        reg = self.spawn()
        other = self.spawn(SLEEP, 'gf_a')
        self.register(reg, 'gf_a')
        self.statuses = {'gf_a': 'FAILED'}
        self.janitor().round()
        reg.wait(timeout=5)
        self.assertIsNone(other.poll())

    def test_pid_reuse_drops_entry(self):
        a = self.spawn()
        self.register(a, 'gf_a')
        entries = self.entries()
        entries[0]['start'] += 1
        with open(self.cfg['registry_file'], 'w') as f:
            f.write(json.dumps(entries[0]) + '\n')
        self.statuses = {'gf_a': 'FAILED'}
        self.janitor().round()
        self.assertEqual(self.entries(), [])
        self.assertIsNone(a.poll())

    def test_dead_pid_dropped(self):
        a = self.spawn()
        self.register(a, 'gf_a')
        a.kill()
        a.wait()
        self.statuses = {'gf_a': 'RUNNING'}
        self.janitor().round()
        self.assertEqual(self.entries(), [])

    def test_dashboard_error_kills_nothing_and_no_idle(self):
        a = self.spawn()
        self.register(a, 'gf_a')
        self.statuses = None
        j = self.janitor()
        for _ in range(3):
            self.assertFalse(j.round())
        self.assertIsNone(a.poll())
        self.assertEqual(j.idle, 0)
        os.remove(self.cfg['registry_file'])
        self.assertFalse(j.round())
        self.assertEqual(j.idle, 0)

    def test_unknown_job_grace_from_first_missing(self):
        a = self.spawn()
        self.register(a, 'gf_a')
        j = self.janitor(unknown_grace_s=3600)
        j.round()
        first = self.entries()[0]['first_missing']['gf_a']
        self.assertEqual(first, self.now)
        self.now += 3599
        j.round()
        self.assertIsNone(a.poll())
        self.assertEqual(self.entries()[0]['first_missing']['gf_a'], first)
        self.now += 2
        j.round()
        a.wait(timeout=5)
        self.assertEqual(self.entries(), [])

    def test_null_job_not_killed_unless_max_age(self):
        a = self.spawn()
        self.register(a)
        self.statuses = {'gf_x': 'SUCCEEDED'}
        self.now += 10 ** 7
        self.janitor().round()
        self.assertIsNone(a.poll())
        self.assertEqual(len(self.entries()), 1)
        self.janitor(max_age_s=100).round()
        a.wait(timeout=5)

    def test_dry_run_logs_only(self):
        a = self.spawn()
        self.register(a, 'gf_a')
        self.statuses = {'gf_a': 'FAILED'}
        self.janitor(dry_run=True).round()
        self.assertIsNone(a.poll())
        self.assertEqual(len(self.entries()), 1)
        self.assertIn('would kill', self.log_text())

    def test_protected_never_killed(self):
        a = self.spawn('import time; time.sleep(120)  # raylet')
        self.register(a, 'gf_a')
        self.statuses = {'gf_a': 'FAILED'}
        self.janitor(protected_re=r'time\.sleep').round()
        self.assertIsNone(a.poll())


class TestZombies(Base):
    def test_zombie_child_of_stale_registered_parent_reaped(self):
        p, zpid = self.spawn(WITH_ZOMBIE, child=True)
        self.assertEqual(Proc.read(zpid).state, 'Z')
        self.register(p, 'gf_a')
        self.statuses = {'gf_a': 'FAILED'}
        self.janitor().round()
        p.wait(timeout=5)
        self.assertIn(f'zombie pid={zpid}', self.log_text())
        self.wait_zombie_reaped(zpid)

    def wait_zombie_reaped(self, zpid):
        end = time.time() + 5
        while time.time() < end and Proc.read(zpid):
            time.sleep(0.05)
        z = Proc.read(zpid)
        self.assertTrue(z is None or z.ppid != 0)

    def test_unregistered_zombie_parent_not_signalled(self):
        p, zpid = self.spawn(WITH_ZOMBIE, child=True)
        self.statuses = {'gf_a': 'RUNNING'}
        self.janitor().round()
        time.sleep(0.3)
        self.assertIsNone(p.poll())
        self.assertEqual(Proc.read(zpid).state, 'Z')
        self.assertIn(f'zombie pid={zpid}', self.log_text())


class TestLifecycle(Base):
    def test_idle_exit(self):
        self.statuses = {'gf_a': 'SUCCEEDED'}
        self.assertEqual(self.janitor(idle_rounds=2).run(), 'idle')

    def test_active_job_blocks_idle(self):
        self.statuses = {'gf_a': 'RUNNING'}
        j = self.janitor()
        for _ in range(4):
            self.assertFalse(j.round())

    def test_nonempty_registry_blocks_idle(self):
        a = self.spawn()
        self.register(a, 'gf_a')
        self.statuses = {'gf_a': 'RUNNING'}
        j = self.janitor()
        for _ in range(3):
            self.assertFalse(j.round())

    def test_stale_stop_file_ignored_and_removed(self):
        open(self.cfg['stop_file'], 'w').close()
        old = time.time() - 100
        os.utime(self.cfg['stop_file'], (old, old))
        self.statuses = {'gf_a': 'RUNNING'}
        j = self.janitor(interval_s=0.2)
        out = []
        t = threading.Thread(target=lambda: out.append(j.run()))
        t.start()
        time.sleep(0.6)
        self.assertTrue(t.is_alive())
        self.assertFalse(os.path.exists(self.cfg['stop_file']))
        open(self.cfg['stop_file'], 'w').close()
        t.join(timeout=5)
        self.assertEqual(out, ['stop'])

    def test_lock_prevents_second_instance(self):
        a, b = self.janitor(), self.janitor()
        self.assertTrue(a.acquire())
        self.assertFalse(b.acquire())
        self.assertEqual(b.run(), 'locked')
        a.release()
        self.assertTrue(b.acquire())
        b.release()

    def test_logging_error_does_not_crash(self):
        j = self.janitor(log_file='/proc/nonexistent/x.log')
        j.log('x')

    def test_register_cli(self):
        a = self.spawn()
        src = open(janitor.__file__).read().replace("BASE + '/lake/ray/janitor_registry.jsonl'", repr(self.cfg['registry_file']))
        script = self.dir.name + '/jan.py'
        open(script, 'w').write(src)
        r = subprocess.run([sys.executable, script, 'register', str(a.pid), 'gf_z', 'n1', 'n2'])
        self.assertEqual(r.returncode, 0)
        e = self.entries()[0]
        self.assertEqual((e['pid'], e['job'], e['note']), (a.pid, 'gf_z', 'n1 n2'))


if __name__ == '__main__':
    unittest.main()
