import fcntl
import json
import os
import re
import signal
import sys
import time
import urllib.request

BASE = '/home/john/ray_gfootball/.worktrees/dreamer'
CONFIG = {
    'interval_s': 1800,
    'grace_s': 10,
    'unknown_grace_s': 3600,
    'idle_rounds': 2,
    'max_age_s': None,
    'dry_run': False,
    'dashboard': 'http://127.0.0.1:8275',
    'http_timeout_s': 20,
    'registry_file': BASE + '/lake/ray/janitor_registry.jsonl',
    'stop_file': BASE + '/lake/ray/STOP_janitor',
    'pid_file': BASE + '/lake/ray/janitor.pid',
    'log_file': BASE + '/lake/ray/janitor.log',
    'lock_file': f'/tmp/gf_janitor_{os.getuid()}.lock',
    'protected_re': r'raylet|gcs_server|ray::|dashboard|JobSupervisor|vscode-server',
    'protected_argv0_re': r'^claude',
    'terminal': ['SUCCEEDED', 'FAILED', 'STOPPED'],
    'active': ['RUNNING', 'PENDING'],
    'job_prefix': 'gf_',
    'poll_s': 1,
}


class Proc:
    def __init__(self, pid, state, ppid, start, uid, argv):
        self.pid, self.state, self.ppid, self.start, self.uid, self.argv = pid, state, ppid, start, uid, argv
        self.cmdline = ' '.join(argv)

    @classmethod
    def read(cls, pid):
        try:
            with open(f'/proc/{pid}/stat') as f:
                raw = f.read()
            rest = raw[raw.rindex(')') + 2:].split()
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                argv = [a.decode(errors='replace') for a in f.read().split(b'\0') if a]
            return cls(pid, rest[0], int(rest[1]), int(rest[19]), os.stat(f'/proc/{pid}').st_uid, argv)
        except (OSError, ValueError, IndexError):
            return None

    @classmethod
    def snapshot(cls):
        out = {}
        for name in os.listdir('/proc'):
            if name.isdigit():
                p = cls.read(int(name))
                if p:
                    out[p.pid] = p
        return out


class Registry:
    def __init__(self, path):
        self.path = path
        self.lock_path = path + '.lock'

    def locked(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX)
        return fd

    def load(self):
        out = []
        try:
            with open(self.path) as f:
                for line in f:
                    try:
                        e = json.loads(line)
                        int(e['pid'])
                        int(e['start'])
                        out.append(e)
                    except (ValueError, KeyError, TypeError):
                        pass
        except FileNotFoundError:
            pass
        return out

    def append(self, entry):
        fd = self.locked()
        try:
            wfd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                os.write(wfd, (json.dumps(entry) + '\n').encode())
            finally:
                os.close(wfd)
        finally:
            os.close(fd)

    def apply(self, drops, updates):
        fd = self.locked()
        try:
            entries = []
            for e in self.load():
                k = (e['pid'], e['start'])
                if k in drops:
                    continue
                entries.append(updates.get(k, e))
            tmp = self.path + f'.tmp{os.getpid()}'
            with open(tmp, 'w') as f:
                f.write(''.join(json.dumps(e) + '\n' for e in entries))
            os.rename(tmp, self.path)
        finally:
            os.close(fd)

    @staticmethod
    def jobs(entry):
        return [j for j in (entry.get('job') or '').split(',') if j]


class Killer:
    def __init__(self, config):
        self.config = config
        self.ancestors = self.chain(os.getpid())

    @staticmethod
    def chain(pid):
        out = set()
        while pid > 1 and pid not in out:
            out.add(pid)
            p = Proc.read(pid)
            if not p:
                break
            pid = p.ppid
        return out

    def protected(self, p):
        if re.search(self.config['protected_re'], p.cmdline):
            return True
        return bool(p.argv and re.search(self.config['protected_argv0_re'], os.path.basename(p.argv[0])))

    def targets(self, entry, snap):
        root = snap.get(entry['pid'])
        if not root or root.start != entry['start']:
            return []
        out, queue = [], [root]
        children = {}
        for p in snap.values():
            children.setdefault(p.ppid, []).append(p)
        while queue:
            p = queue.pop(0)
            if p.uid != os.getuid() or p.pid in self.ancestors or p.pid == os.getpid() or self.protected(p):
                continue
            if p.state not in ('Z', 'X'):
                out.append(p)
            queue.extend(children.get(p.pid, []))
        return out

    @staticmethod
    def send(p, sig):
        cur = Proc.read(p.pid)
        if not cur or cur.start != p.start or cur.state == 'Z':
            return False
        try:
            os.kill(p.pid, sig)
            return True
        except OSError:
            return False

    def alive(self, p):
        cur = Proc.read(p.pid)
        return bool(cur and cur.start == p.start and cur.state != 'Z')

    def kill(self, targets, log):
        sent = [p for p in targets if self.send(p, signal.SIGTERM)]
        deadline = time.time() + self.config['grace_s']
        while time.time() < deadline and any(self.alive(p) for p in sent):
            time.sleep(0.2)
        for p in targets:
            if self.alive(p) and self.send(p, signal.SIGKILL):
                log(f'SIGKILL pid={p.pid}')
        return len(sent)


class Janitor:
    def __init__(self, config=None, fetch=None, now=time.time):
        self.config = dict(CONFIG, **(config or {}))
        self.registry = Registry(self.config['registry_file'])
        self.killer = Killer(self.config)
        self.fetch = fetch or self.fetch_statuses
        self.now = now
        self.idle = 0
        self.started = time.time()
        self.lock_fd = None

    def log(self, msg):
        try:
            os.makedirs(os.path.dirname(self.config['log_file']), exist_ok=True)
            with open(self.config['log_file'], 'a') as f:
                f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')
        except Exception:
            pass

    def fetch_statuses(self):
        try:
            with urllib.request.urlopen(self.config['dashboard'].rstrip('/') + '/api/jobs/', timeout=self.config['http_timeout_s']) as r:
                data = json.loads(r.read())
            return {j['submission_id']: j['status'] for j in data if j.get('submission_id')}
        except Exception as e:
            self.log(f'status fetch failed: {type(e).__name__}')
            return None

    def acquire(self):
        self.lock_fd = os.open(self.config['lock_file'], os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(self.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(self.lock_fd)
            self.lock_fd = None
            return False
        try:
            os.makedirs(os.path.dirname(self.config['pid_file']), exist_ok=True)
            with open(self.config['pid_file'], 'w') as f:
                f.write(str(os.getpid()))
        except OSError:
            pass
        return True

    def release(self):
        if self.lock_fd is not None:
            os.close(self.lock_fd)
            self.lock_fd = None

    def stop_requested(self):
        try:
            return os.stat(self.config['stop_file']).st_mtime > self.started
        except OSError:
            return False

    def clear_stale_stop(self):
        try:
            os.remove(self.config['stop_file'])
        except OSError:
            pass

    def entry_terminal(self, entry, statuses, now):
        missing = dict(entry.get('first_missing') or {})
        result = True
        for j in Registry.jobs(entry):
            st = statuses.get(j)
            if st is None:
                missing.setdefault(j, now)
                if now - missing[j] < self.config['unknown_grace_s']:
                    result = False
            else:
                missing.pop(j, None)
                if st not in self.config['terminal']:
                    result = False
        if missing:
            entry['first_missing'] = missing
        else:
            entry.pop('first_missing', None)
        return result

    def should_kill(self, entry, statuses, now):
        if not Registry.jobs(entry):
            age = self.config['max_age_s']
            return age is not None and now - entry.get('added', now) > age
        return statuses is not None and self.entry_terminal(entry, statuses, now)

    def log_zombies(self, snap, registered):
        for p in snap.values():
            if p.state == 'Z' and p.uid == os.getuid():
                par = snap.get(p.ppid)
                self.log(f'zombie pid={p.pid} parent={p.ppid} {par.cmdline[:80] if par else "?"} registered={p.ppid in registered}')

    def round(self):
        now = self.now()
        statuses = self.fetch()
        snap = Proc.snapshot()
        entries = self.registry.load()
        drops, updates, kept, killed = set(), {}, 0, 0
        self.log_zombies(snap, {e['pid'] for e in entries})
        for e in entries:
            key = (e['pid'], e['start'])
            p = snap.get(e['pid'])
            if not p or p.start != e['start']:
                drops.add(key)
                self.log(f'drop dead pid={e["pid"]}')
                continue
            if self.should_kill(e, statuses, now):
                tg = self.killer.targets(e, snap)
                self.log(f'{"would kill" if self.config["dry_run"] else "kill"} pid={e["pid"]} job={e.get("job")} tree={[t.pid for t in tg]}')
                if not self.config['dry_run']:
                    killed += self.killer.kill(tg, self.log)
                    drops.add(key)
                    continue
            kept += 1
            updates[key] = e
        self.registry.apply(drops, updates)
        remaining = len(entries) - len(drops)
        active = statuses is not None and any(
            j.startswith(self.config['job_prefix']) and s in self.config['active'] for j, s in statuses.items())
        if remaining == 0 and statuses is not None and not active:
            self.idle += 1
        else:
            self.idle = 0
        self.log(f'round entries={len(entries)} kept={kept} dropped={len(drops)} killed={killed} statuses={"none" if statuses is None else len(statuses)} idle={self.idle}')
        return self.idle >= self.config['idle_rounds']

    def sleep(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            if self.stop_requested():
                return True
            time.sleep(min(self.config['poll_s'], max(0, end - time.time())))
        return False

    def run(self):
        if not self.acquire():
            return 'locked'
        try:
            self.clear_stale_stop()
            self.started = time.time()
            self.log('start')
            while True:
                try:
                    if self.round():
                        self.log('exit idle')
                        return 'idle'
                except Exception as e:
                    self.log(f'round error {type(e).__name__}: {e}')
                if self.sleep(self.config['interval_s']):
                    self.log('exit stop file')
                    return 'stop'
        finally:
            self.release()

    @classmethod
    def register(cls, pid, job=None, note='', config=None):
        cfg = dict(CONFIG, **(config or {}))
        p = Proc.read(int(pid))
        if not p:
            return None
        entry = {'pid': p.pid, 'start': p.start, 'job': job or None, 'added': time.time(), 'note': note}
        Registry(cfg['registry_file']).append(entry)
        return entry


if __name__ == '__main__':
    args = sys.argv[1:]
    if args and args[0] == 'register' and len(args) >= 2:
        job = args[2] if len(args) > 2 and args[2] not in ('-', 'null') else None
        sys.exit(0 if Janitor.register(args[1], job, ' '.join(args[3:])) else 1)
    Janitor().run()
