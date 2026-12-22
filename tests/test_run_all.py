"""Static checks of run_all.bat (HAN review part H6). The batch file cannot run here, so this
checks what most often breaks one: labels, scripts, flags and arch.py keys.

    python tests/test_run_all.py      (or: python -m pytest tests)
"""
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from arch import archs  # noqa: E402

BAT = open(os.path.join(REPO, 'run_all.bat'), encoding='utf-8').read()
LINES = [l.strip() for l in BAT.splitlines() if l.strip() and not l.strip().upper().startswith('REM')]


def variables():
    """`set NAME=value` lines, with %NAME% references expanded (the batch file's own order)."""
    out = {'PY': 'python', 'TEMP': 'TEMP', '~nx0': 'run_all.bat'}
    for line in LINES:
        m = re.match(r'(?:if not defined \w+ )?set ([A-Z_]+)=(.*)$', line)
        if m and not line.startswith('set /p'):
            out.setdefault(m.group(1), re.sub(r'%(\w+)%', lambda v: out.get(v.group(1), v.group(0)), m.group(2)))
    return out


def expand(text, env):
    return re.sub(r'%(\w+)%', lambda v: env.get(v.group(1), v.group(0)), text)


def test_every_label_used_is_defined():
    defined = set(re.findall(r'^:(\w+)', BAT, flags=re.M))
    used = set(re.findall(r'call :(\w+)', BAT)) | set(re.findall(r'goto (\w+)', BAT))
    used -= {'eof'}
    stages = re.search(r'for %%S in \(([^)]*)\) do \(\s*if /i "%STAGE%"=="%%S"', BAT).group(1).split()
    assert not (used | set(stages)) - defined, (used | set(stages)) - defined


def test_scripts_and_flags_exist():
    env = variables()
    seen = 0
    for line in LINES:
        for script, args in re.findall(r'%PY% (\w+\.py)([^&|]*)', line):
            path = os.path.join(REPO, script)
            assert os.path.isfile(path), script
            src = open(path, encoding='utf-8').read()
            for flag in re.findall(r'(?<!\S)(--[a-z][a-z0-9-]*)', expand(args, env)):
                assert f"'{flag}'" in src, f'{script} has no {flag}'
                seen += 1
    assert seen > 30, seen


def test_sets_exist_in_arch():
    env = variables()
    for name in ('LMSPS', 'MANUAL', 'RANDOM_SETS', 'HEADLINE', 'SMOKE_KEY'):
        for key in env[name].split():
            assert key in archs, key
    # every Fleet v3 set pasted into arch.py is trained, and nothing else under that name
    assert sorted(env['LMSPS'].split()) == sorted(k for k in archs if k.startswith('amazon_lp_v3_'))



def test_recommend_bats():
    """recommend_6path.bat / recommend_4path.bat: every label they call exists, recommend.py has
    every flag they pass, and they name one HAN and one metapath2vec result of each kind of path
    set, each a set of the right size in arch.py (the same automatic and manual sets for both
    models), plus GAT. recommend_api.py serves these results by default, without the random
    draws."""
    src = open(os.path.join(REPO, 'recommend.py'), encoding='utf-8').read()
    named = set()
    for name, size in (('recommend_6path.bat', 6), ('recommend_4path.bat', 4)):
        bat = open(os.path.join(REPO, name), encoding='utf-8').read()
        defined = set(re.findall(r'^:(\w+)', bat, flags=re.M))
        used = set(re.findall(r'call :(\w+)', bat)) | set(re.findall(r'goto (\w+)', bat))
        assert used <= defined, (name, used - defined)
        flags = {f for line in bat.splitlines() if 'recommend.py --' in line
                 for f in re.findall(r'(?<!\S)(--[a-z][a-z0-9-]*)', line)}
        assert flags and all(f"'{f}'" in src for f in flags), (name, flags)
        files = re.search(r'^set FILES=(.*)$', bat, flags=re.M).group(1).split()
        named |= set(files)
        assert len(files) == len(set(files)) == 7 and 'gat_union_s1' in files, (name, files)
        kinds = {'han': {}, 'm2v': {}}
        for f in files:
            if f == 'gat_union_s1':
                continue
            model, key = f.split('_', 1)
            key = key.rsplit('_s', 1)[0]
            assert model in kinds and key in archs and len(archs[key][0]) == size, (name, f)
            kind = ('automatic' if '_v3_' in key else 'manual' if '_manual_' in key
                    else 'random' if '_rand' in key else f)
            kinds[model][kind] = key
        for model, by_kind in kinds.items():
            assert sorted(by_kind) == ['automatic', 'manual', 'random'], (name, model, by_kind)
        for kind in ('automatic', 'manual'):
            assert kinds['han'][kind] == kinds['m2v'][kind], (name, kind, kinds)
    api = open(os.path.join(REPO, 'recommend_api.py'), encoding='utf-8').read()
    served = re.search(r'^DEFAULT_EMB = .*?\)\]$', api, flags=re.M | re.S).group(0)
    # the random draws are left out: the report and the papers no longer use them
    expected = sorted(f for f in named if '_rand' not in f)
    assert sorted(re.findall(r"'(\w+_s\d+)'", served)) == expected, served



def test_recommend_api_bat():
    """recommend_api.bat passes only flags recommend_api.py defines."""
    bat = open(os.path.join(REPO, 'recommend_api.bat'), encoding='utf-8').read()
    src = open(os.path.join(REPO, 'recommend_api.py'), encoding='utf-8').read()
    flags = {f for line in bat.splitlines() if 'recommend_api.py --' in line
             for f in re.findall(r'(?<!\S)(--[a-z][a-z0-9-]*)', line)}
    assert flags and all(f"'{f}'" in src for f in flags), flags


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
