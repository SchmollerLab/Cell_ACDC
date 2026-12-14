"""C14: mentions of the second round's old modules outside cellacdc/
(C14/01 covers cellacdc/, C14/02 tests/conftest.py).

- tests/test_measurement_viewer_review_feedback.py: the docstring of
  `record_load_threads` names `table_utils.count_objects_and_init_rps`
  (the test wraps that function; it was `core.count_objects_and_init_rps`);
- pyproject.toml and MANIFEST.in: the comments on docs/source/tooltips.rst
  name `html_utils.get_tooltips_from_docs` (rst_utils.py merged into
  html_utils.py in C3).

Comments and a docstring only: no behaviour change.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _fixuplib import replace, run  # noqa: E402

REVIEW_TEST = 'tests/test_measurement_viewer_review_feedback.py'
TOOLTIPS_COMMENT = (
    '# Read at runtime by rst_utils.get_tooltips_from_docs (GUI tooltips)',
    '# Read at runtime by html_utils.get_tooltips_from_docs (GUI tooltips)',
)


def main(repo):
    replace(repo, REVIEW_TEST,
            '    """Wrap `load_position` and '
            '`core.count_objects_and_init_rps` to record',
            '    """Wrap `load_position` and '
            '`table_utils.count_objects_and_init_rps` to record',
            items=[REVIEW_TEST + '::record_load_threads'])
    for relpath in ('pyproject.toml', 'MANIFEST.in'):
        replace(repo, relpath, *TOOLTIPS_COMMENT, items=[relpath])


if __name__ == '__main__':
    run(main)
