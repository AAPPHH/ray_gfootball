import fcntl
import os
import re
import signal
import socket
import time
from urllib.parse import urlparse

BASE = '/home/john/ray_gfootball/.worktrees/dreamer'
CONFIG = {
    'interval_s': 1800,
    'grace_s': 10,
    'min_age_s': 120,
    'idle_rounds': 2,
    'dry_run': False,
    'job_re': r'gf_(?:expert|bc|e\d+|d\d+)_\d{8}_\d{4,6}',
    'train_path': BASE + '/main/train.py',
    'train_suffix': 'main/train.py',
    'dashboards': ['http://127.0.0.1:8275'],
    'stop_file': BASE + '/lake/ray/STOP_janitor',
    'pid_file': BASE + '/lake/ray/janitor.pid',
    'log_file': BASE + '/lake/ray/janitor.log',
    'protected_re': r'raylet|gcs_server|ray::|dashboard|vscode-server|JobSupervisor|job_supervisor',
    'protected_argv0_re': r'^claude',
    'match_argv0_re': r'^(?:python[\d.]*|ray|bash|sh|dash|zsh)$',
    'train_argv0_re': r'^python[\d.]*$',
    'unknown_age_s': 3600,
    'http_timeout_s': 20,
    'terminal': ['SUCCEEDED', 'FAILED', 'STOPPED'],
    'active': ['RUNNING', 'PENDING'],
}


class Proc:
    TICKS = os.sysconf('SC_CLK_TCK')

    def __init__(self, pid, state, ppid, start, uid, cmdline, argv=()):
        self.pid, self.state, self.ppid, self.start, self.uid, self.cmdline, self.argv = pid, state, ppid, start, uid, cmdline, list(argv)

    @classmethod
    def read(cls, pid):
        try:
            with open(f'/proc/{pid}/stat') as f:
                raw = f.read()
            rest = raw[raw.rindex(')') + 2:].split()
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                raw_cmd = f.read()
            argv = [a.decode(errors='replace') for a in raw_cmd.split(b'\0') if a]
            return cls(pid, rest[0], int(rest[1]), int(rest[19]) / cls.TICKS, os.stat(f'/proc/{pid}').st_uid, ' '.join(argv), argv)
        except (OSError, ValueError, IndexError):
            return None

    @classmethod
    def snapshot(cls):
        procs = {}
        for name in os.listdir('/proc'):
            if name.isdigit():
                p = cls.read(int(name))
                if p:
                    procs[p.pid] = p
        return procs

    @property
    def age(self):
        with open('/proc/uptime') as f:
            return float(f.read().split()[0]) - self.start

    @property
    def argv0(self):
        return os.path.basename(self.argv[0]) if self.argv else ''

    @property
    def cwd(self):
        try:
            return os.readlink(f'/proc/{self.pid}/cwd')
        except OSError:
            return ''


class JobStatus:
    def __init__(self, config):
        self.c = config

    def reachable(self, url):
        u = urlparse(url)
        try:
            socket.create_connection((u.hostname, u.port or 80), timeout=3).close()
            return True
        except OSError:
            return False

    def list_jobs(self, url):
        from ray.job_submission import JobSubmissionClient
        return JobSubmissionClient(url).list_jobs()

    def fetch(self):
        merged, answered = {}, False
        old = socket.getdefaulttimeout()
        socket.setdefaulttimeout(self.c['http_timeout_s'])
        try:
            for url in self.c['dashboards']:
                if not self.reachable(url):
                    continue
                try:
                    jobs = self.list_jobs(url)
                except Exception:
                    return None
                answered = True
                for j in jobs:
                    st = getattr(j.status, 'value', str(j.status))
                    jid = j.submission_id or j.job_id
                    if jid and (jid not in merged or st in self.c['active']):
                        merged[jid] = st
        finally:
            socket.setdefaulttimeout(old)
        return merged if answered else None


class Janitor:
    def __init__(self, config, status=None):
        self.c = config
        self.job_re = re.compile(config['job_re'])
        self.protected = re.compile(config['protected_re'])
        self.protected_argv0 = re.compile(config['protected_argv0_re'])
        self.match_argv0 = re.compile(config['match_argv0_re'])
        self.train_argv0 = re.compile(config['train_argv0_re'])
        self.lock_fd = None
        self.status = status or JobStatus(config)
        self.uid = os.getuid()
        self.idle = 0

    def log(self, msg):
        os.makedirs(os.path.dirname(self.c['log_file']), exist_ok=True)
        with open(self.c['log_file'], 'a') as f:
            f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')

    def acquire(self):
        os.makedirs(os.path.dirname(self.c['pid_file']), exist_ok=True)
        fd = os.open(self.c['pid_file'], os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode())
        self.lock_fd = fd
        return True

    def release(self):
        if self.lock_fd is not None:
            os.close(self.lock_fd)
            self.lock_fd = None

    def ancestors(self, procs):
        out, pid = set(), os.getpid()
        while pid and pid not in out:
            out.add(pid)
            p = procs.get(pid)
            pid = p.ppid if p else 0
        return out

    def never(self, p, safe):
        return p.pid in safe or p.uid != self.uid or bool(self.protected.search(p.cmdline)) or bool(self.protected_argv0.match(p.argv0))

    def children(self, procs):
        kids = {}
        for p in procs.values():
            kids.setdefault(p.ppid, []).append(p.pid)
        return kids

    def subtree(self, pid, kids, procs, safe, seen):
        q = procs[pid]
        if pid in seen or q.state == 'Z' or self.never(q, safe):
            return []
        seen.add(pid)
        out = []
        for k in kids.get(pid, []):
            out += self.subtree(k, kids, procs, safe, seen)
        return out + [q] if q.age >= self.c['min_age_s'] else out

    def is_train(self, p):
        if not self.train_argv0.match(p.argv0):
            return False
        target = os.path.normpath(self.c['train_path'])
        return any(a.endswith('train.py') and os.path.normpath(os.path.join(p.cwd or '/', a)) == target for a in p.argv[1:])

    def maybe_train(self, p):
        return bool(self.train_argv0.match(p.argv0)) and not p.cwd and any(a.endswith(self.c['train_suffix']) for a in p.argv[1:])

    def job_ids(self, p):
        return set(self.job_re.findall(p.cmdline)) if self.match_argv0.match(p.argv0) else set()

    def is_stale(self, p, statuses):
        ids = self.job_ids(p)
        if ids:
            return all(self.id_stale(i, p, statuses) for i in ids)
        if self.is_train(p):
            return not any(i.startswith('gf_') and s == 'RUNNING' for i, s in statuses.items())
        return False

    def id_stale(self, i, p, statuses):
        s = statuses.get(i)
        if s in self.c['active']:
            return False
        return p.age >= self.c['unknown_age_s'] if s is None else True

    def stale_roots(self, procs, statuses, safe):
        return {p.pid: p for p in procs.values() if p.state != 'Z' and not self.never(p, safe) and p.age >= self.c['min_age_s'] and self.is_stale(p, statuses)}

    def alive(self, p):
        q = Proc.read(p.pid)
        return bool(q) and q.start == p.start and q.state != 'Z'

    def send(self, p, sig):
        q = Proc.read(p.pid)
        if q and q.start == p.start:
            try:
                os.kill(p.pid, sig)
            except OSError:
                pass

    def terminate(self, victims):
        for p in victims:
            self.send(p, signal.SIGTERM)
        end = time.time() + self.c['grace_s']
        while time.time() < end and any(self.alive(p) for p in victims):
            time.sleep(0.2)
        for p in victims:
            if self.alive(p):
                self.log(f'SIGKILL pid={p.pid}')
                self.send(p, signal.SIGKILL)

    def run_round(self):
        statuses = self.status.fetch()
        procs = Proc.snapshot()
        safe = self.ancestors(procs)
        safe.add(os.getpid())
        zombies = [p for p in procs.values() if p.state == 'Z' and p.uid == self.uid]
        roots = self.stale_roots(procs, statuses, safe) if statuses is not None else {}
        kids = self.children(procs)
        victims, seen = [], set()
        for r in roots.values():
            victims += self.subtree(r.pid, kids, procs, safe, seen)
        for z in zombies:
            par = procs.get(z.ppid)
            self.log(f'zombie pid={z.pid} parent={z.ppid} cmd={par.cmdline[:120] if par else None}')
            if par and z.ppid != 1 and not self.never(par, safe) and not self.c['dry_run']:
                self.send(par, signal.SIGCHLD)
            if z.ppid in roots:
                self.log(f'zombie pid={z.pid} parent {z.ppid} is stale, terminating parent')
        for p in victims:
            self.log(f'{"would kill" if self.c["dry_run"] else "kill"} pid={p.pid} stale cmd={p.cmdline[:120]}')
        if victims and not self.c['dry_run']:
            self.terminate(victims)
        active = None if statuses is None else [i for i, s in statuses.items() if i.startswith('gf_') and s in self.c['active']]
        trains = [p for p in procs.values() if p.pid not in safe and p.state != 'Z' and p.uid == self.uid and (self.is_train(p) or self.maybe_train(p))]
        idle = not victims and active == [] and not trains
        self.idle = self.idle + 1 if idle else 0
        self.log(f'round zombies={len(zombies)} stale_roots={len(roots)} killed={len(victims)} active_jobs={"?" if active is None else len(active)} train={len(trains)} idle={self.idle}')
        return len(victims)

    def stop_requested(self):
        return os.path.exists(self.c['stop_file'])

    def sleep(self):
        end = time.time() + self.c['interval_s']
        while time.time() < end and not self.stop_requested():
            time.sleep(min(5, max(0, end - time.time())))

    def run(self):
        if not self.acquire():
            self.log('exit: another janitor is running')
            return 'locked'
        try:
            while True:
                if self.stop_requested():
                    self.log('exit: stop file')
                    return 'stop'
                self.run_round()
                if self.idle >= self.c['idle_rounds']:
                    self.log('exit: nothing left to do')
                    return 'idle'
                self.sleep()
        finally:
            self.release()


if __name__ == '__main__':
    Janitor(CONFIG).run()
