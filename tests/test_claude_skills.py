"""Claude Code skills checked into `.claude/skills/<name>/SKILL.md` (#1348).

Checks that each skill has front matter Claude Code reads (`name` = folder
name, a `description`), that git tracks the skills while the rest of
`.claude/` (personal settings) stays ignored, and that the files and the
sections of the CLAUDE.md files (root or per folder, e.g. `tests/CLAUDE.md`)
and CODEMAP.md a skill names exist, so the checklist of acdc-review does not
go stale when they are renamed or moved.
"""
import os
import re
import subprocess

import pytest

pytestmark = pytest.mark.infra

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKILLS = os.path.join(ROOT, '.claude', 'skills')
SKILL_FILES = sorted(
    os.path.join(SKILLS, name, 'SKILL.md') for name in os.listdir(SKILLS)
) if os.path.isdir(SKILLS) else []
SKILL_IDS = [os.path.basename(os.path.dirname(path)) for path in SKILL_FILES]
PATH_RE = re.compile(r'`([\w./-]+/[\w.-]+\.(?:py|md|rst))`')
# `CLAUDE.md "Name", "Other name"` or `tests/CLAUDE.md "Name"`
SECTIONS_RE = re.compile(
    r'((?:[\w.-]+/)*(?:CLAUDE|CODEMAP)\.md)`?((?:\s*"[^"]+",?)+)'
)


def _front_matter(text):
    lines = text.splitlines()
    assert lines[0] == '---', 'SKILL.md must start with front matter'
    end = lines.index('---', 1)
    # One `key: value` per line: keep it that simple (no YAML dependency)
    return dict(line.split(': ', 1) for line in lines[1:end])


def _words(text):
    return ' '.join(text.split())


def test_acdc_review_skill_exists():
    assert os.path.join(SKILLS, 'acdc-review', 'SKILL.md') in SKILL_FILES


@pytest.mark.parametrize('path', SKILL_FILES, ids=SKILL_IDS)
def test_skill_front_matter(path):
    with open(path, encoding='utf-8') as file:
        meta = _front_matter(file.read())
    folder = os.path.basename(os.path.dirname(path))
    assert meta.get('name') == folder
    assert re.fullmatch(r'[a-z0-9]+(-[a-z0-9]+)*', folder)
    assert meta.get('description', '').strip()


@pytest.mark.parametrize('path', SKILL_FILES, ids=SKILL_IDS)
def test_skill_references_exist(path):
    folder = os.path.dirname(path)
    with open(path, encoding='utf-8') as file:
        text = file.read()
    for rel_path in PATH_RE.findall(text):
        assert os.path.exists(os.path.join(ROOT, rel_path)), rel_path
    for license_name in re.findall(r'`(LICENSE[\w.-]*)`', text):
        assert os.path.isfile(os.path.join(folder, license_name))
    for doc, names in SECTIONS_RE.findall(text):
        with open(os.path.join(ROOT, doc), encoding='utf-8') as file:
            doc_text = _words(file.read())
        for name in re.findall(r'"([^"]+)"', names):
            assert _words(name) in doc_text, f'{doc}.md "{name}"'


def test_git_tracks_skills_but_not_local_settings():
    paths = [
        os.path.relpath(path, ROOT).replace(os.sep, '/')
        for path in SKILL_FILES
    ]
    local = '.claude/settings.local.json'
    try:
        result = subprocess.run(
            ['git', 'check-ignore', '--no-index', '-z', '--stdin'],
            cwd=ROOT, input='\0'.join([local, *paths]),
            capture_output=True, text=True, timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        pytest.skip('git is not available')
    if result.returncode not in (0, 1):
        pytest.skip(f'not a git checkout: {result.stderr.strip()}')
    assert set(filter(None, result.stdout.split('\0'))) == {local}
