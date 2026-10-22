"""Hang fix (22 Oct, job 1903677 stage-0 hang): the bash stage watchdog run_watched_stage of the three cost-lane submit scripts.
The function block (between '# >>> stage watchdog' and '# <<< stage watchdog') is extracted from the scripts and sourced in bash:
a silent SGE log -> WATCHDOG line + rc 124 + the command and its children dead; a fast or a log-writing command -> its own rc;
no SGE_STDOUT_PATH -> WARNING line and the command runs as before. Runs with the setsid path on Linux and the plain bash -c
fallback in Git Bash on Windows (no setsid there). Nothing is simulated."""
import os, re, shutil, subprocess
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SCRIPTS = [os.path.join(ROOT, 'scripts', s) for s in (
    'submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_fullT.sh',
    'submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_comparators.sh',
    'submit_comparators_missing_prices.sh')]
BLOCK_RE = re.compile(rb'# >>> stage watchdog.*?# <<< stage watchdog\n', re.S)


def _bash():
    for b in (shutil.which('bash'), r'C:\Program Files\Git\bin\bash.exe'):
        if b and os.path.exists(b) and 'System32' not in b: return b
    return None


BASH = _bash()
pytestmark = pytest.mark.skipif(BASH is None, reason='bash not available')


def _posix(p):
    return str(p).replace('\\', '/')


def _block():
    return BLOCK_RE.search(open(SCRIPTS[0], 'rb').read()).group(0)


def _run(tmp_path, body, **env_kw):
    """source the watchdog block, then run body (bash); returns CompletedProcess."""
    blk = tmp_path / 'wd_block.sh'; blk.write_bytes(_block())
    drv = tmp_path / 'drv.sh'
    drv.write_bytes((f'. "{_posix(blk)}"\ncd "{_posix(tmp_path)}"\n' + body).encode())
    env = dict(os.environ)
    for k in ('SGE_STDOUT_PATH', 'HOI_STAGE_SILENCE_S', 'HOI_STAGE_SILENCE_MIN', 'HOI_WATCHDOG_POLL_S'):
        env.pop(k, None)
    env.update({k: str(v) for k, v in env_kw.items()})
    env['TMPDIR'] = _posix(tmp_path)
    return subprocess.run([BASH, _posix(drv)], capture_output=True, text=True, env=env, timeout=120)


def _log(tmp_path):
    p = tmp_path / 'job.log'; p.write_text('')
    return _posix(p)


# ------------------------------------------------------------------ static ---------------------------------------------------------
def test_block_identical_in_the_three_scripts_lf_and_syntax():
    blocks = []
    for s in SCRIPTS:
        b = open(s, 'rb').read()
        assert b'\r' not in b, f'{s} has CR bytes'
        m = BLOCK_RE.findall(b); assert len(m) == 1, f'{s}: {len(m)} watchdog blocks'
        blocks.append(m[0])
        assert subprocess.run([BASH, '-n', _posix(s)]).returncode == 0, s
    assert blocks[0] == blocks[1] == blocks[2], 'the watchdog block differs between the scripts'


def test_only_the_price_stages_are_watched():   # fullT: stage 0 prices + the price-coverage preflight
    full, comp, miss = (open(s).read() for s in SCRIPTS)
    assert re.search(r'elif \[ "\$\{PLAN_KIND\[\$i\]\}" = prices \] \|\| \[ "\$\{PLAN_KIND\[\$i\]\}" = coverage \]; then '
                     r'run_watched_stage "\$nm" "\$cmd"; rc=\$\?', full)
    assert 'ERROR: stage 0 (prices) failed: nothing evaluated' in full
    assert re.search(r'if \[ "\$\{STAGE_NAMES\[\$i\]\}" = prices \]; then run_watched_stage ', comp)
    assert re.search(r'0\*\) run_watched_stage "\$\{STAGE_NAMES\[\$i\]\}" "\$WD_PRELUDE"', miss)
    assert re.search(r'0\*\|1a\*\) echo "stage \$\{STAGE_NAMES\[\$i\]\} failed: no pool is started"; break', miss)
    for t in (full, comp, miss):
        assert t.count('run_watched_stage "') == 1, 'run_watched_stage must be called exactly once (the price stage)'
        assert 'watchdog : ' in t and '$(watchdog_setting)' in t


# ------------------------------------------------------------------ behaviour ------------------------------------------------------
def test_silent_log_kills_with_rc_124(tmp_path):
    body = ('t0=$(date +%s)\n'
            'run_watched_stage prices_test \'echo $$ > pid_sh; sleep 600 & echo $! > pid_sleep; echo "prices F1 M=16: gmres_small[m=3] ..."; wait\'\n'
            'rc=$?; echo "RC=$rc DT=$(( $(date +%s) - t0 ))"\n'
            'for f in pid_sh pid_sleep; do p=$(cat $f); if kill -0 $p 2>/dev/null; then echo "ALIVE $f"; fi; done\n')
    p = _run(tmp_path, body, SGE_STDOUT_PATH=_log(tmp_path), HOI_STAGE_SILENCE_S=3, HOI_WATCHDOG_POLL_S=1)
    out = p.stdout
    assert 'RC=124' in out, out + p.stderr
    assert re.search(r'WATCHDOG: stage prices_test: log silent \d+s > 3s; last line: ', out), out
    assert 'ALIVE' not in out, out
    assert int(re.search(r'DT=(\d+)', out).group(1)) < 60


def test_fast_command_rc_passes_through(tmp_path):
    p = _run(tmp_path, 'run_watched_stage fast \'echo hello; exit 7\'; echo "RC=$?"\n',
             SGE_STDOUT_PATH=_log(tmp_path), HOI_STAGE_SILENCE_S=3, HOI_WATCHDOG_POLL_S=1)
    assert 'RC=7' in p.stdout and 'hello' in p.stdout and 'WATCHDOG:' not in p.stdout, p.stdout + p.stderr
    p0 = _run(tmp_path, 'run_watched_stage ok true; echo "RC=$?"\n', SGE_STDOUT_PATH=_log(tmp_path), HOI_STAGE_SILENCE_S=3,
              HOI_WATCHDOG_POLL_S=1)
    assert 'RC=0' in p0.stdout, p0.stdout + p0.stderr


def test_log_that_keeps_growing_is_not_killed(tmp_path):
    log = _log(tmp_path)
    body = f'run_watched_stage ticking \'for i in 1 2 3 4 5 6 7; do echo tick >> "{log}"; sleep 1; done; exit 5\'; echo "RC=$?"\n'
    p = _run(tmp_path, body, SGE_STDOUT_PATH=log, HOI_STAGE_SILENCE_S=3, HOI_WATCHDOG_POLL_S=1)
    assert 'RC=5' in p.stdout and 'WATCHDOG:' not in p.stdout, p.stdout + p.stderr


def test_no_sge_stdout_path_runs_unwatched(tmp_path):
    p = _run(tmp_path, 'run_watched_stage nolog \'echo ran; exit 3\'; echo "RC=$?"\n')
    assert 'WARNING: no SGE_STDOUT_PATH: stage watchdog off' in p.stdout and 'ran' in p.stdout and 'RC=3' in p.stdout, p.stdout
    p2 = _run(tmp_path, 'run_watched_stage nolog \'exit 4\'; echo "RC=$?"\n', SGE_STDOUT_PATH=_posix(tmp_path / 'absent.log'))
    assert 'stage watchdog off' in p2.stdout and 'RC=4' in p2.stdout, p2.stdout


def test_quoted_command_and_function_prelude(tmp_path):
    """the stage commands are printf %q strings; missing_prices passes cmp_prefix + its variables as a declare prelude"""
    body = ('myfn() { echo "fn sees [$V1] [$V2]"; return 6; }\n'
            'V1="a b"; V2="F1 F2"\n'
            'pre="$(declare -f myfn)"$\'\\n\'"$(declare -p V1 V2)"\n'
            'cmd="$(printf \'%q \' printf \'<%s>\\n\' \'x y\' "it\'s")"\n'
            'run_watched_stage q "$cmd"; echo "RC1=$?"\n'
            'run_watched_stage f "$pre"$\'\\n\'"myfn"; echo "RC2=$?"\n')
    p = _run(tmp_path, body, SGE_STDOUT_PATH=_log(tmp_path), HOI_STAGE_SILENCE_S=30, HOI_WATCHDOG_POLL_S=1)
    out = p.stdout
    assert "<x y>" in out and "<it's>" in out and 'RC1=0' in out, out + p.stderr
    assert 'fn sees [a b] [F1 F2]' in out and 'RC2=6' in out, out + p.stderr


def test_limit_from_env(tmp_path):
    body = ('echo "L=$(watchdog_limit_s) P=$(watchdog_poll_s)"\n'
            'HOI_STAGE_SILENCE_MIN=2; echo "L2=$(watchdog_limit_s)"\n'
            'HOI_STAGE_SILENCE_S=7; echo "L3=$(watchdog_limit_s)"\n'
            'HOI_STAGE_SILENCE_S=x; HOI_STAGE_SILENCE_MIN=y; HOI_WATCHDOG_POLL_S=0; echo "L4=$(watchdog_limit_s 2>/dev/null) P4=$(watchdog_poll_s)"\n')
    p = _run(tmp_path, body)
    assert 'L=1800 P=30' in p.stdout and 'L2=120' in p.stdout and 'L3=7' in p.stdout and 'L4=1800 P4=30' in p.stdout, p.stdout


# ------------------------------------------------------------------ detach fix (23 Oct, job 1903678) ----------------------------
# mseas ~/.bash_profile 'set -mb' -> job control ON in the SGE login shell -> 'setsid bash -c ... &' made the background job a
# process-group leader, util-linux setsid FORKED and its parent exited 0 at once: 'stage 0 exit=0' after ~1 s while the prices
# process ran on, detached, alongside the 24-worker pool. A fake setsid with the util-linux behaviour reproduces it on any Linux.
FAKE_SETSID = """#!{py}
import os, sys
if os.getpid() == os.getpgrp() or os.environ.get('FAKE_SETSID_ALWAYS_FORK') == '1':   # util-linux: fork when leading a group
    if os.fork() > 0:
        os._exit(0)
os.setsid()
os.execvp(sys.argv[1], sys.argv[1:])
"""
POSIX_JC = hasattr(os, 'fork') and shutil.which('ps') is not None and os.name == 'posix'
jc_only = pytest.mark.skipif(not POSIX_JC, reason='needs POSIX bash job control, os.fork and ps (not Git Bash)')


def _fake_setsid_env(tmp_path, always_fork=False):
    import sys
    d = tmp_path / 'fakebin'; d.mkdir(exist_ok=True)
    s = d / 'setsid'; s.write_text(FAKE_SETSID.format(py=sys.executable)); s.chmod(0o755)
    env = dict(PATH=f'{d}{os.pathsep}{os.environ.get("PATH", "")}')
    if always_fork: env['FAKE_SETSID_ALWAYS_FORK'] = '1'
    return env


SLOW = ('t0=$(date +%s)\n'
        'run_watched_stage prices_slow \'sleep 2; echo finished > marker; exit 3\'; rc=$?\n'
        'echo "RC=$rc DT=$(( $(date +%s) - t0 )) MARKER=$(cat marker 2>/dev/null || echo absent)"\n')


@jc_only
def test_fake_setsid_reproduces_the_detach(tmp_path):
    """sanity of the reproduction: under set -m a background 'fake setsid' returns 0 at once while its command runs on"""
    body = ('set -m\nt0=$(date +%s)\nsetsid bash -c \'sleep 2; echo finished > marker\' & p=$!\nwait $p; rc=$?\n'
            'echo "RC=$rc DT=$(( $(date +%s) - t0 )) MARKER=$(cat marker 2>/dev/null || echo absent)"\nsleep 3\n')
    p = _run(tmp_path, body, **_fake_setsid_env(tmp_path))
    assert re.search(r'RC=0 DT=[01] MARKER=absent', p.stdout), p.stdout + p.stderr


@jc_only
def test_job_control_on_waits_for_the_command(tmp_path):
    """the incident: job control on + a forking setsid on PATH -> the stage returns AFTER the command, with its rc"""
    p = _run(tmp_path, 'set -m\n' + SLOW, SGE_STDOUT_PATH=_log(tmp_path), HOI_STAGE_SILENCE_S=30, HOI_WATCHDOG_POLL_S=1,
             **_fake_setsid_env(tmp_path))
    out = p.stdout
    assert 'job control on: background job = own process group, no setsid' in out, out + p.stderr
    m = re.search(r'RC=(\d+) DT=(\d+) MARKER=(\w+)', out); assert m, out + p.stderr
    assert m.group(1) == '3' and int(m.group(2)) >= 2 and m.group(3) == 'finished', out + p.stderr


@jc_only
def test_forking_setsid_is_still_waited_for(tmp_path):
    """fail-safe: even when setsid forks (forced here with job control off), the pid / rc files keep the watchdog on the stage"""
    p = _run(tmp_path, SLOW.replace('sleep 2', 'sleep 4'), SGE_STDOUT_PATH=_log(tmp_path), HOI_STAGE_SILENCE_S=30,
             HOI_WATCHDOG_POLL_S=1, **_fake_setsid_env(tmp_path, always_fork=True))
    out = p.stdout
    assert 'job control off: setsid' in out, out + p.stderr
    assert re.search(r'WARNING: stage prices_slow: launcher pid \d+ exited while stage pid \d+ runs \(detached\)', out), out
    m = re.search(r'RC=(\d+) DT=(\d+) MARKER=(\w+)', out); assert m, out + p.stderr
    assert m.group(1) == '3' and int(m.group(2)) >= 4 and m.group(3) == 'finished', out + p.stderr


@jc_only
@pytest.mark.parametrize('mode', ['set -m', 'force-fork'])
def test_silence_kill_under_job_control_and_detach(tmp_path, mode):
    """the silence path still kills the real stage (and its children) with rc 124 in both detach-prone set-ups"""
    env = _fake_setsid_env(tmp_path, always_fork=(mode == 'force-fork'))
    body = (('set -m\n' if mode == 'set -m' else '') +
            'run_watched_stage prices_silent \'echo $$ > pid_sh; sleep 600 & echo $! > pid_sleep; echo working; wait\'; rc=$?\n'
            'echo "RC=$rc"\nsleep 1\n'
            'for f in pid_sh pid_sleep; do p=$(cat $f); if kill -0 $p 2>/dev/null; then echo "ALIVE $f"; fi; done\n')
    p = _run(tmp_path, body, SGE_STDOUT_PATH=_log(tmp_path), HOI_STAGE_SILENCE_S=3, HOI_WATCHDOG_POLL_S=1, **env)
    out = p.stdout
    assert 'RC=124' in out and 'WATCHDOG: stage prices_silent: log silent' in out, out + p.stderr
    assert 'ALIVE' not in out, out


def test_job_mode_turns_job_control_off_and_logs_it():
    for s in SCRIPTS:
        t = open(s).read()
        i = t.index('if [ "${MODE:-}" = job ]; then\n')
        head = t[i:i + 400]
        assert 'JC0="$-"; set +m' in head and 'shell flags at job start' in head, s


def test_fullT_coverage_preflight_wiring():
    full = open(SCRIPTS[0]).read()
    assert 'price-coverage --groups "$GROUPS_" --M "$MS" --price-dir "$PRICE_DIR" --arms "$ARMS"' in full
    assert 'PLAN_KIND+=(coverage)' in full
    # added before the '--stage prices' return, so every stage mode (all / prices / eval) runs it
    assert full.index('PLAN_KIND+=(coverage)') < full.index('[ "$STAGE" = prices ] && return 0')
    assert 'no ladder is started"; break' in full and 'WOULD FAIL' in full
    assert 'base tables present are reused, missing net / feature keys of the arms are appended' in full
