"""Loading the tables of a Position: the acdc_output table
(`load._load_acdc_df_file`, also used for the recovery snapshots)."""
import pandas as pd
import pytest

from cellacdc import cca_functions
from cellacdc import load

pytestmark = pytest.mark.core

CCA_HEADER = (
    'frame_i,Cell_ID,cell_cycle_stage,generation_num,relative_ID,'
    'relationship,emerg_frame_i,division_frame_i,is_history_known'
)
# Mother 1 and bud 2 in frame 0, divided in frame 1
CCA_ROWS = [
    '0,1,S,1,2,mother,-1,-1,1',
    '0,2,S,0,1,bud,0,-1,1',
    '1,1,G1,2,2,mother,-1,1,1',
    '1,2,G1,1,1,mother,0,1,1',
]


def _load_cca_table(tmp_path, rows, with_will_divide):
    csv = CCA_HEADER + (',will_divide' if with_will_divide else '') + '\n'
    for row in rows:
        csv += row + (',0' if with_will_divide else '') + '\n'
    csv_path = tmp_path / 'acdc_output.csv'
    csv_path.write_text(csv)
    return load._load_acdc_df_file(str(csv_path))


@pytest.mark.parametrize('with_will_divide', [False, True])
def test_will_divide_of_mother_and_bud(tmp_path, with_will_divide):
    acdc_df = _load_cca_table(tmp_path, CCA_ROWS, with_will_divide)
    assert acdc_df['will_divide'].tolist() == [1, 1, 0, 0]


@pytest.mark.parametrize('with_will_divide', [False, True])
@pytest.mark.parametrize('mother_row', ['missing', 'not annotated'])
def test_table_with_bud_without_mother_row_loads(
        tmp_path, with_will_divide, mother_row
    ):
    rows = CCA_ROWS[1:]
    if mother_row == 'not annotated':
        rows = ['0,1,,,,,,,'] + rows
    with pytest.warns(UserWarning, match='mother ID 1 of bud ID 2'):
        acdc_df = _load_cca_table(tmp_path, rows, with_will_divide)
    # The bud still divides
    assert acdc_df.at[(0, 2), 'will_divide'] == 1


def test_will_divide_skips_only_the_mother_without_row():
    cca_df = pd.DataFrame({
        'frame_i': [0, 1, 1],
        'Cell_ID': [2, 1, 2],
        'generation_num': [0, 2, 1],
        'relative_ID': [1, 2, 1],
        'relationship': ['bud', 'mother', 'mother'],
    })
    with pytest.warns(UserWarning):
        IDs = cca_functions.get_IDs_gen_num_will_divide(cca_df)
    assert IDs == [(2, 0)]
