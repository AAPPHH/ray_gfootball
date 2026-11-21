import os
import re
import signal
import sys
import time

BASE = '/home/john/ray_gfootball/.worktrees/dreamer'
CONFIG = {
    'interval_s': 1800,
    'grace_s': 10,
    'min_age_s': 120,
    'idle_rounds': 2,
    'dry_run': False,
    'job_re': r'gf_(?:expert|bc|e\d+|d\d+)_\d{8}_\d{4,6}',
    'train_path': BASE + '/main/train.py',
    'dashboards': ['http://127.0.0.1:8275', 'http://127.0.0.1:8265'],
    'stop_file': BASE + '/lake/ray/STOP_janitor',
    'pid_file': BASE + '/lake/ray/janitor.pid',
    'log_file': BASE + '/lake/ray/janitor.log',
    'protected_re': r'raylet|gcs_server|ray::|dashboard|vscode-server|JobSupervisor|job_supervisor',
    'protected_argv0_re': r'^claude',
    'terminal': ['SUCCEEDED', 'FAILED', 'STOPPED'],
    'active': ['RUNNING', 'PENDING'],
}


class Proc:
    TICKS = os.sysconf('SC_CLK_TCK')

    def __init__(self, pid, state, ppid, start, uid, cmdline):
        self.pid, self.state, self.ppid, self.start, self.uid, self.cmdline = pid, state, ppid, start, uid, cmdline

    @classmethod
    def read(cls, pid):
        try:
            with open(f'/proc/{pid}/stat') as f:
                raw = f.read()
            rest = raw[raw.rindex(')') + 2:].split()
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                cmd = f.read().replace(b'\0', b' ').decode(errors='replace').strip()
            return cls(pid, rest[0], int(rest[1]), int(rest[19]) / cls.TICKS, os.stat(f'/proc/{pid}').st_uid, cmd)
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
        return os.path.basename(self.cmdline.split(' ')[0]) if self.cmdline else ''


class JobStatus:
    def __init__(self, config):
        self.c = config

    def fetch(self):
        from ray.job_submission import JobSubmissionClient
        merged, answered = {}, False
        for url in self.c['dashboards']:
            try:
                jobs = JobSubmissionClient(url).list_jobs()
            except Exception:
                continue
            answered = True
            for j in jobs:
                st = getattr(j.status, 'value', str(j.status))
                jid = j.submission_id or j.job_id
                if jid and (jid not in merged or st in self.c['active']):
                    merged[jid] = st
        return merged if answered else None


class Janitor:
    def __init__(self, config, status=None):
        self.c = config
        self.job_re = re.compile(config['job_re'])
        self.protected = re.compile(config['protected_re'])
        self.protected_argv0 = re.compile(config['protected_argv0_re'])
        self.status = status or JobStatus(config)
        self.uid = os.getuid()
        self.idle = 0

    def log(self, msg):
        os.makedirs(os.path.dirname(self.c['log_file']), exist_ok=True)
        with open(self.c['log_file'], 'a') as f:
            f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')

    def acquire(self):
        os.makedirs(os.path.dirname(self.c['pid_file']), exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.c['pid_file'], os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if self.holder_alive():
                    return False
                try:
                    os.remove(self.c['pid_file'])
                except FileNotFoundError:
                    pass
                continue
            with os.fdopen(fd, 'w') as f:
                f.write(str(os.getpid()))
            return True
        return False

    def holder_alive(self):
        try:
            with open(self.c['pid_file']) as f:
                pid = int(f.read().strip())
        except (OSError, ValueError):
            return False
        p = Proc.read(pid)
        return bool(p) and p.state != 'Z' and pid != os.getpid() and 'janitor' in p.cmdline

    def release(self):
        try:
            with open(self.c['pid_file']) as f:
                if int(f.read().strip()) == os.getpid():
                    os.remove(self.c['pid_file'])
        except (OSError, ValueError):
            pass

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

    def subtree(self, pid, kids):
        out = []
        for k in kids.get(pid, []):
            out += self.subtree(k, kids)
        return out + [pid]

    def is_stale(self, p, statuses):
        ids = set(self.job_re.findall(p.cmdline))
        train = self.c['train_path'] in p.cmdline
        if not ids and not train:
            return False
        if ids and all(statuses.get(i) not in self.c['active'] for i in ids):
            return True
        if train and not ids:
            return not any(i.startswith('gf_') and s == 'RUNNING' for i, s in statuses.items())
        return False

    def stale_roots(self, procs, statuses, safe):
        roots = {}
        for p in procs.values():
            if p.state == 'Z' or self.never(p, safe) or p.age < self.c['min_age_s'] or not self.is_stale(p, statuses):
                continue
            roots[p.pid] = p
        return roots

    def alive(self, pid):
        p = Proc.read(pid)
        return bool(p) and p.state != 'Z'

    def terminate(self, pids):
        for pid in pids:
            self.send(pid, signal.SIGTERM)
        end = time.time() + self.c['grace_s']
        while time.time() < end and any(self.alive(p) for p in pids):
            time.sleep(0.2)
        for pid in pids:
            if self.alive(pid):
                self.log(f'SIGKILL pid={pid}')
                self.send(pid, signal.SIGKILL)

    def send(self, pid, sig):
        try:
            os.kill(pid, sig)
        except OSError:
            pass

    def run_round(self):
        procs = Proc.snapshot()
        statuses = self.status.fetch()
        safe = self.ancestors(procs)
        safe.add(os.getpid())
        zombies = [p for p in procs.values() if p.state == 'Z' and p.uid == self.uid]
        roots = self.stale_roots(procs, statuses, safe) if statuses is not None else {}
        kids = self.children(procs)
        victims, seen = [], set()
        for r in roots.values():
            for pid in self.subtree(r.pid, kids):
                q = procs[pid]
                if pid in seen or q.state == 'Z' or self.never(q, safe) or q.age < self.c['min_age_s']:
                    continue
                seen.add(pid)
                victims.append(pid)
        for z in zombies:
            par = procs.get(z.ppid)
            self.log(f'zombie pid={z.pid} parent={z.ppid} cmd={par.cmdline[:120] if par else None}')
            if par and z.ppid != 1 and not self.c['dry_run']:
                self.send(z.ppid, signal.SIGCHLD)
            if z.ppid in roots:
                self.log(f'zombie pid={z.pid} parent {z.ppid} is stale, terminating parent')
        for pid in victims:
            self.log(f'{"would kill" if self.c["dry_run"] else "kill"} pid={pid} stale cmd={procs[pid].cmdline[:120]}')
        if victims and not self.c['dry_run']:
            self.terminate(victims)
        active = None if statuses is None else [i for i, s in statuses.items() if i.startswith('gf_') and s in self.c['active']]
        trains = [p for p in procs.values() if self.c['train_path'] in p.cmdline and p.pid not in safe and p.state != 'Z']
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
