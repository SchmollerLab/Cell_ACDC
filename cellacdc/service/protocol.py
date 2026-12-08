"""Version of the HTTP protocol between Cell-ACDC and its model workers.

The client (the Cell-ACDC GUI or CLI) and the worker
(`cellacdc.service.worker`, running in the model's environment) must use the
same `PROTOCOL_VERSION`. Increase it whenever a change to the endpoints or to
the request/response format makes older clients or workers incompatible.

How the versions are checked:
- The client reads the worker's version with `GET /version` before using it
  (`client.check_worker_version`). Workers with protocol 1 have no such
  endpoint (HTTP 404). A local worker with another version is repaired by
  reinstalling Cell-ACDC in its environment
  (`environment.repair_cellacdc_runtime`) and restarted.
- The client sends its version in the `PROTOCOL_HEADER` header of every
  request, and the worker rejects requests with another version (HTTP 426),
  e.g. from an older Cell-ACDC that does not check the worker's version.
- Before starting a worker, Cell-ACDC checks that the model environment has
  the same Cell-ACDC build as the client, and reinstalls it otherwise
  (`environment.ensure_cellacdc_cli`).

History:
    1: arguments as JSON text in form fields.
    2: every argument in a binary attachment (see `payload.py`), files on the
       client's disk are uploaded automatically, `GET /version`.
    3: tracker workers (`--model-kind tracker`): `POST /track`,
       `POST /validate_input`, `requires_image` in `GET /spec`.
"""

PROTOCOL_VERSION = 3

PROTOCOL_HEADER = 'X-Cell-ACDC-Protocol'

# Set to "1" by `LocalBackend` for the workers it starts: they exit when their
# standard input reaches end of file, i.e. when the client exits, also when it
# crashes or is killed (`worker._exit_when_stdin_closes`). Not an argument:
# a worker of an older Cell-ACDC must start (and be repaired after
# `GET /version`) instead of failing on an unknown argument.
EXIT_WITH_PARENT_ENV = 'CELLACDC_EXIT_WITH_PARENT'


def headers():
    """HTTP headers that the client sends with every request."""
    return {PROTOCOL_HEADER: str(PROTOCOL_VERSION)}

# Attributes set by a tracker's `track` that the client reads
# (`loadData.fromTrackerToAcdcDf` uses `hasattr`), sent back by `POST /track`
# when the worker's tracker has them: lists of cell cycle tables, and
# {frame_i: list of centroid tuples}
TRACKER_TABLE_OUTPUTS = ('cca_dfs', 'cca_dfs_auto')
TRACKER_CENTROIDS_OUTPUT = 'tracked_lost_centroids'
