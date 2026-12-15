import pandas as pd
import pytest

import os
from cellacdc.myutils import filesystem

pytestmark = pytest.mark.core


@pytest.mark.parametrize(
    'rows, expected_paths, expected_dates',
    [
        (
            [
                (r'C:\data\first', '2026-10-01'),
                ('C:/data/second', '2026-10-03'),
                ('C:/data/missing', '2026-10-05'),
                ('C:/data/first', '2026-10-04'),
                ('C:/data/second', '2026-10-02'),
            ],
            ['C:/data/first', 'C:/data/second'],
            ['2026-10-04', '2026-10-03'],
        ),
        (
            [(r'C:\data\first', '2026-10-01')],
            ['C:/data/first'],
            ['2026-10-01'],
        ),
        ([('C:/data/missing', '2026-10-01')], [], []),
        ([], [], []),
    ],
)
def test_recent_paths_dates_stay_aligned(
    tmp_path, monkeypatch, rows, expected_paths, expected_dates
):
    csv_path = tmp_path / 'recentPaths.csv'
    df = pd.DataFrame(rows, columns=['path', 'opened_last_on'])
    df.to_csv(csv_path, index_label='index')
    monkeypatch.setattr(filesystem, 'recentPaths_path', str(csv_path))
    monkeypatch.setattr(
        os.path,
        'isdir',
        lambda path: path.replace('\\', '/') in {
            'C:/data/first', 'C:/data/second'
        },
    )

    recent_paths = filesystem.get_recent_paths(None, only_existing=False)
    assert recent_paths == (expected_paths, expected_dates)


def test_recent_paths_without_dates(tmp_path, monkeypatch):
    csv_path = tmp_path / 'recentPaths.csv'
    existing_path = str(tmp_path)
    df = pd.DataFrame(
        {'path': [existing_path, str(tmp_path / 'missing'), existing_path]}
    )
    df.to_csv(csv_path, index_label='index')
    monkeypatch.setattr(filesystem, 'recentPaths_path', str(csv_path))

    recent_paths = filesystem.get_recent_paths(None, only_existing=False)

    assert recent_paths == ([existing_path.replace('\\', '/')], None)


def test_recent_paths_without_file(tmp_path, monkeypatch):
    monkeypatch.setattr(
        filesystem, 'recentPaths_path', str(tmp_path / 'missing.csv')
    )

    assert filesystem.get_recent_paths(None, only_existing=False) == ([], None)


@pytest.mark.parametrize('content', [
    'index,opened_last_on\n0,2026-01-01\n',  # No 'path' column
    'path\nC:/data/first\n',  # No 'index' column
])
def test_recent_paths_of_another_malformed_file(tmp_path, content):
    """`csv_path` reads and writes another file (e.g. the workflow GUI's
    recent workflows); a malformed one counts as empty (KeyError/ValueError
    when the Open Recent menu opened) and is replaced."""
    csv_path = str(tmp_path / 'recentWorkflowsPaths.csv')
    with open(csv_path, 'w') as file:
        file.write(content)
    assert filesystem.get_recent_paths(csv_path=csv_path) == ([], None)

    filesystem.addToRecentPaths(str(tmp_path), csv_path=csv_path)
    paths, dates = filesystem.get_recent_paths(csv_path=csv_path)
    assert paths == [str(tmp_path).replace('\\', '/')]
    assert len(dates) == 1
    # The default file is untouched
    assert filesystem.get_recent_paths() == ([], None)
