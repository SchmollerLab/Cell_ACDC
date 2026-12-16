"""Engine of the workflow execution: read a saved workflow (`Workflow`),
evaluate its cards on the Positions (`WorkflowExecution`: whole runs and
regions of outputs, with a `cache.ResultCache`) and keep the cards
prepared for previews (`PreviewSession`)."""
import dataclasses
import functools
import hashlib
import json
import os
import time

from cellacdc import config
from cellacdc.myutils import filesystem
from . import data as execution_data

# Extensions of the card settings files (also searched by the window)
CARD_FILE_EXTENSIONS = ('.json', '.txt', '.ini')
# Written next to main.json by the window: `acdc -p <its path>` runs the
# workflow (`_run.run_cli`, which tells it from the other modules' files by
# its `[workflow] type`)
INI_FILENAME = 'workflow.ini'
INI_TYPE = 'workflow GUI'

WorkflowError = execution_data.WorkflowError
Region = execution_data.Region

# The files that each Save card writes into a Position, after the basename
# (`<basename>_`), as `saving.py` names them
SAVE_CARD_FILENAMES = {
    'save_image': ('{}.tif',),
    'save_segmentation': (
        'segm_{}.npz', 'acdc_output_{}.csv', 'tracked_lost_centroids_{}.json'
    ),
}


def duplicateSaveNames(cards):
    """Groups of Save cards that would write the same files (same card type
    and end name, ignoring the case as the Windows and macOS disks do).

    Args:
        cards (list): [(card_id, card_key, end_name)] of the workflow's
            cards (other card types are ignored).

    Returns:
        list: [[card_id, ...]] of each group of more than one card.
    """
    groups = {}
    for card_id, card_key, end_name in cards:
        if card_key in SAVE_CARD_FILENAMES:
            key = (card_key, end_name.casefold())
            groups.setdefault(key, []).append(card_id)
    return [card_ids for card_ids in groups.values() if len(card_ids) > 1]


def measuredOtherSegm(card_keys, lines):
    """Save segmentation and Post-process cards whose measurements (input
    2, from a Set measurements card) were not computed on their
    segmentation (input 1): `Workflow` refuses them, before any card
    runs (the runners trust it).

    shortcut: a card that passes its input on unchanged (e.g. Crop with
    "Do not crop") counts as another segmentation; follow pass-throughs if
    users need such wiring.

    Args:
        card_keys (dict): {card_id: card_key} of the workflow's cards.
        lines (iterable): ((from_card_id, from_port), (to_card_id,
            to_port)) of the connections (0-based ports).

    Returns:
        list: [(card_id, Set measurements card_id)].
    """
    sources = {end: start for start, end in lines}
    issues = []
    for card_id, card_key in card_keys.items():
        if card_key not in ('save_segmentation', 'postprocess_segmentation'):
            continue
        metrics = sources.get((card_id, 1))
        if metrics is None or card_keys[metrics[0]] != 'set_measurements':
            continue
        measured = sources.get((metrics[0], 0))
        if measured is not None and measured != sources.get((card_id, 0)):
            issues.append((card_id, metrics[0]))
    return issues


# Files up to this size are recorded in signatures by their content
SMALL_FILE_BYTES = 2**20


def file_stat(path):
    """What a card signature records of a file: (path, None) if it is
    missing, (path, content hash) for small files (loading a Position
    rewrites its metadata.csv and segmInfo.csv with the same content,
    `load.parse_metadata_csv_file`, `loadData.loadOtherFiles`), else
    (path, mtime in ns, size)."""
    try:
        stat = os.stat(path)
    except FileNotFoundError:
        return (path, None)
    if stat.st_size <= SMALL_FILE_BYTES:
        with open(path, 'rb') as file:
            return (path, hashlib.sha1(file.read()).hexdigest())
    return (path, stat.st_mtime_ns, stat.st_size)


def _sha1(obj):
    text = json.dumps(obj, sort_keys=True, default=repr)
    return hashlib.sha1(text.encode('utf-8')).hexdigest()


def own_signature(card):
    """Hash of what a card is by itself (type, choice, content, connected
    input ports), without its inputs: what its `prepare` depends on."""
    return _sha1(
        [card.card_key, card.choice, card.content, sorted(card.inputs)]
    )


def card_file_candidates(save_dir, save_path):
    """Paths the settings file of a card saved as `save_path` (main.json,
    relative to `save_dir`, usually without extension) can have."""
    # An absolute `save_path` is kept by os.path.join
    base_path = os.path.join(save_dir, save_path)
    if base_path.lower().endswith(CARD_FILE_EXTENSIONS):
        return [base_path]
    return [base_path] + [f'{base_path}{ext}' for ext in CARD_FILE_EXTENSIONS]


def find_card_file(save_dir, save_path):
    """The existing settings file of a card (`card_file_candidates`), else
    None."""
    return next((
        candidate for candidate in card_file_candidates(save_dir, save_path)
        if os.path.isfile(candidate)
    ), None)


def write_ini(save_dir):
    """Write `INI_FILENAME` into the workflow folder `save_dir` (with
    main.json) and return its path."""
    cp = config.ConfigParser()
    cp['workflow'] = {'type': INI_TYPE}
    ini_path = os.path.join(save_dir, INI_FILENAME)
    with open(ini_path, 'w') as file:
        cp.write(file)
    return ini_path


def read_ini(ini_path):
    """The workflow folder of a `write_ini` file, None for the workflow
    files of the other modules (another `[workflow] type`)."""
    cp = config.ConfigParser()
    # The locale's encoding, as `load.read_segm_workflow_from_config` reads
    # (and the other modules write) their files
    cp.read(ini_path)
    if cp.get('workflow', 'type', fallback=None) != INI_TYPE:
        return None
    return os.path.dirname(os.path.abspath(ini_path))


class CardSpec:
    """A card of a saved workflow.

    Attributes:
        card_id (str): ID of the card in main.json.
        card_key (str): Type of the card (`cards.py`).
        title (str): Title shown on the card (main.json `kind`).
        content: The card's settings, read by its runner's `read_content`.
        choice (str): Choice made when the card was dropped (main.json
            `preInitWorkflow_res`: model or tracker name), else None.
        inputs (dict): {input port: (card_id, output port)} of the
            connections into the card.
    """
    def __init__(self, card_id, card_key, title, content, choice, inputs):
        self.card_id = card_id
        self.card_key = card_key
        self.title = title
        self.content = content
        self.choice = choice
        self.inputs = inputs

    @property
    def label(self):
        return f'card {self.card_id} ("{self.title}")'

    def __repr__(self):
        return f'CardSpec({self.card_id!r}, {self.card_key!r})'


class CardRunner:
    """Execution of one card type. Subclasses (one per `card_key`, in the
    modules of `runner_modules`) implement `run` and `output_meta` and, if
    needed, `read_content`, `prepare`, `release`, `input_regions` and
    `file_dependencies`."""
    card_key = None

    def read_content(self, path):
        """Return the content of the settings file `path` (default: JSON,
        the `getContent()` of the card's dialog)."""
        with open(path, encoding='utf-8') as file:
            return json.load(file)

    def prepare(self, card, context):
        """Called once per run, before the Positions (e.g. start a model).
        Return False if the user cancelled.

        Args:
            card (CardSpec): The card.
            context (RunContext): Logger and the factories of the run.
        """
        return True

    def preparePosition(self, card, position):
        """Called for every card on each Position before its cards run
        (e.g. the input cards set the sizes the Position is read with).

        Args:
            card (CardSpec): The card.
            position (data.Position): The Position.
        """

    def output_meta(self, card, input_metas, position):
        """{output port: data.Meta} of the card's outputs on `position`
        (prepared), without computing them (input cards read file headers
        only); {} for cards without outputs.

        Args:
            card (CardSpec): The card.
            input_metas (dict): {input port: data.Meta} of the connected
                inputs.
            position (data.Position): The Position.
        """
        raise NotImplementedError

    def input_regions(self, card, region, input_metas, position):
        """{input port: Region} that the connected inputs must hold for
        `run` to compute `region` of the outputs. Default: all of every
        input, always right; narrower only where the result for `region`
        equals that part of the whole result.

        Args:
            card (CardSpec): The card.
            region (Region): Part of the outputs asked (not `Region.ALL`).
            input_metas (dict): {input port: data.Meta}.
            position (data.Position): The Position.
        """
        return dict.fromkeys(card.inputs, Region.ALL)

    def file_dependencies(self, card, position):
        """Paths of the files (also missing ones) whose content the card's
        outputs depend on besides its inputs and content (for the cache
        signatures)."""
        return []

    def run(self, card, inputs, position, context, region=Region.ALL):
        """Run the card on one Position.

        Args:
            card (CardSpec): The card.
            inputs (dict): {input port: WorkflowData} of the connected
                inputs, holding the regions that `input_regions` asked.
            position (data.Position): The Position.
            context (RunContext): Logger and the factories of the run.
            region (Region): Part of the outputs needed: they must hold at
                least it (more is fine) and keep the whole output's sizes
                (`WorkflowData.full_tz`).

        Returns:
            dict: {output port: WorkflowData}.
        """
        raise NotImplementedError

    def release(self, card, context):
        """Called once at the end of the run, also after errors (e.g. stop
        a model)."""

    @staticmethod
    def input(card, inputs, port, kind):
        """The data connected to input `port` of `card` (0-based), checked
        to be of `kind` ('img', 'segm' or 'metrics')."""
        label = f'Input {port + 1} of {card.label}'
        if port not in inputs:
            raise WorkflowError(f'{label} is not connected.')
        execution_data.validate_kind(inputs[port], kind, label)
        return inputs[port]

    @staticmethod
    def inputMeta(card, input_metas, port, kind=None):
        """The `data.Meta` of input `port` of `card` (0-based), checked to
        be of `kind` if given."""
        label = f'Input {port + 1} of {card.label}'
        if port not in input_metas:
            raise WorkflowError(f'{label} is not connected.')
        if kind is not None:
            execution_data.validate_kind(input_metas[port], kind, label)
        return input_metas[port]


def runner_modules():
    """The modules with the `CardRunner` subclasses (imported here: they
    import the image analysis code)."""
    from . import inputs, images, segmentation, measurements, saving
    return (inputs, images, segmentation, measurements, saving)


def card_runners():
    """{card_key: CardRunner instance} of every card type that runs."""
    runners = {}
    for module in runner_modules():
        for obj in vars(module).values():
            is_runner = (
                isinstance(obj, type) and issubclass(obj, CardRunner)
                and obj.card_key is not None
            )
            if is_runner:
                runners[obj.card_key] = obj()
    return runners


class Workflow:
    """A saved workflow folder (main.json and the card settings files).

    Attributes:
        save_dir (str): The folder.
        cards (dict): {card_id: CardSpec}.
        selectedExpPaths (dict): {experiment folder: [Position folders]}.
        runners (dict): {card_key: CardRunner}.
    """
    def __init__(self, save_dir, runners=None):
        self.save_dir = save_dir
        self.runners = card_runners() if runners is None else runners
        with open(os.path.join(save_dir, 'main.json'), encoding='utf-8') as file:
            main_data = json.load(file)

        inputs = {str(card_id): {} for card_id in main_data['cards']}
        for line in main_data['lines']:
            start, end = line['from'], line['to']
            inputs[str(end['card_id'])][int(end['port'])] = (
                str(start['card_id']), int(start['port'])
            )

        self.cards = {}
        for card_id, card_info in main_data['cards'].items():
            card_key = card_info['card_key']
            title = card_info['kind']
            if card_key not in self.runners:
                raise WorkflowError(
                    f'Card {card_id} ("{title}") cannot run: card type '
                    f'"{card_key}" is unknown.'
                )
            path = find_card_file(save_dir, card_info['save_path'])
            if path is None:
                raise WorkflowError(
                    f'The settings file of card {card_id} ("{title}") is '
                    f'missing in "{save_dir}".'
                )
            content = self.runners[card_key].read_content(path)
            self.cards[str(card_id)] = CardSpec(
                str(card_id), card_key, title, content,
                card_info.get('preInitWorkflow_res'), inputs[str(card_id)]
            )
        self.selectedExpPaths = main_data.get('selectedExpPaths') or {}
        self.order = self._upstreamFirst()
        self._checkSaveNames()
        lines = [
            (source, (card_id, port))
            for card_id, card in self.cards.items()
            for port, source in card.inputs.items()
        ]
        card_keys = {
            card_id: card.card_key for card_id, card in self.cards.items()
        }
        for card_id, measure_id in measuredOtherSegm(card_keys, lines):
            raise WorkflowError(
                f'The measurements connected to input 2 of '
                f'{self.cards[card_id].label} are computed by '
                f'{self.cards[measure_id].label} on another segmentation '
                'than the one connected to input 1: connect input 1 of both '
                'cards to the same output.'
            )

    def _checkSaveNames(self):
        """Raise `WorkflowError` if two save cards of the same type write
        the same files (`duplicateSaveNames`)."""
        groups = duplicateSaveNames([
            (card_id, card.card_key, card.content['end_name'])
            for card_id, card in self.cards.items()
            if card.card_key in SAVE_CARD_FILENAMES
        ])
        for card_ids in groups:
            cards = [
                f'{self.cards[card_id].label} '
                f'("{self.cards[card_id].content["end_name"]}")'
                for card_id in card_ids
            ]
            raise WorkflowError(
                f'{" and ".join(cards)} save their files with the same '
                'name (the later card would overwrite the files of the '
                'earlier one): give each card its own name.'
            )

    def _upstreamFirst(self):
        """Card IDs with every card after the cards connected to its
        inputs."""
        order, done = [], set()
        pending = sorted(self.cards, key=_cardIdSortKey)
        while pending:
            ready = [
                card_id for card_id in pending
                if all(
                    source_id in done
                    for source_id, _ in self.cards[card_id].inputs.values()
                )
            ]
            if not ready:
                labels = ', '.join(self.cards[card_id].label for card_id in pending)
                raise WorkflowError(
                    f'The connections of these cards form a cycle: {labels}.'
                )
            order.extend(ready)
            done.update(ready)
            pending = [card_id for card_id in pending if card_id not in done]
        return order

    def signatures(self, position):
        """{card_id: signature} on `position` (prepared): a hash of the
        card (`own_signature`), the signatures of the outputs connected to
        its inputs, its `file_dependencies` (`file_stat`) and the Position
        (Images folder, SizeT, SizeZ, metadata.csv). A changed card changes
        its signature and those of every card downstream: their cached
        results are never used again."""
        posData = position.posData
        position_key = [
            position.images_path, posData.SizeT, posData.SizeZ,
            file_stat(posData.metadata_csv_path),
        ]
        signatures = {}
        for card_id in self.order:
            card = self.cards[card_id]
            runner = self.runners[card.card_key]
            signatures[card_id] = _sha1([
                own_signature(card),
                sorted(
                    (port, signatures[source_id], source_port)
                    for port, (source_id, source_port) in card.inputs.items()
                ),
                [
                    file_stat(path)
                    for path in runner.file_dependencies(card, position)
                ],
                position_key,
            ])
        return signatures

    def downstream(self, card_id):
        """IDs of the cards that read the outputs of `card_id`, directly
        or through other cards."""
        found = set()
        for other_id in self.order:
            sources = {source_id for source_id, _ in self.cards[other_id].inputs.values()}
            if sources & (found | {card_id}):
                found.add(other_id)
        return found

    def imagesPaths(self):
        """The Images folders of the workflow's Positions."""
        return [
            os.path.join(exp_path, pos_foldername, 'Images')
            for exp_path, pos_foldernames in self.selectedExpPaths.items()
            for pos_foldername in pos_foldernames
        ]

    def existingSaveFiles(self, images_paths=None):
        """Paths of the files that the Save cards write (`SAVE_CARD_FILENAMES`)
        and that already exist in the Positions (default: the workflow's),
        to ask (GUI) or log (`acdc -p`) before overwriting them."""
        if images_paths is None:
            images_paths = self.imagesPaths()
        existing = []
        for images_path in images_paths:
            basename, _ = filesystem.getBasenameAndChNames(images_path)
            if not basename.endswith('_'):
                basename = f'{basename}_'
            for card_id in self.order:
                card = self.cards[card_id]
                for filename in SAVE_CARD_FILENAMES.get(card.card_key, ()):
                    path = os.path.join(
                        images_path,
                        f'{basename}{filename.format(card.content["end_name"])}'
                    )
                    if os.path.exists(path):
                        existing.append(path)
        return existing


def _cardIdSortKey(card_id):
    try:
        return (0, int(card_id), '')
    except ValueError:
        return (1, 0, card_id)


class RunContext:
    """What runners get besides their card and data.

    Attributes:
        logger_func (callable): Logs a line (str).
        model_execution_factory (callable): `factory(model_name)` returns a
            `service.model_execution.ModelExecution` (the GUI passes one
            that asks its questions in Qt, headless runs one without
            prompts).
        resources (dict): {card_id: object} that `prepare` creates and
            `run` uses (models, trackers).
        is_aborted (callable): True once the user stopped the run.
    """
    def __init__(
            self, logger_func=print, model_execution_factory=None,
            is_aborted=lambda: False
        ):
        self.logger_func = logger_func
        self.model_execution_factory = model_execution_factory
        self.resources = {}
        self.is_aborted = is_aborted


class WorkflowAborted(Exception):
    """The user stopped the run."""


@dataclasses.dataclass
class NodeInfo:
    """What an evaluation did with a card on a Position.

    Attributes:
        card_id (str): The card.
        status (str): 'computed', 'cached' (outputs taken from the cache),
            'error' or 'aborted'.
        region (Region): Part of the outputs asked (union over its outputs
            and their readers; `Region.ALL` for the cards of a run).
        outputs (dict): {output port: (kind, shape, dtype, Region held)};
            for 'metrics' shape is the table's and dtype None.
        duration (float): Seconds the card ran (0 if cached).
        error (str): The error of a card that failed.
    """
    card_id: str
    status: str
    region: Region
    outputs: dict = dataclasses.field(default_factory=dict)
    duration: float = 0.0
    error: str = None


def _outputsSummary(outputs):
    return {
        port: (
            data.kind, tuple(data.data.shape),
            None if data.kind == 'metrics' else str(data.data.dtype),
            data.region,
        )
        for port, data in outputs.items()
    }


@dataclasses.dataclass
class Plan:
    """Which cards an evaluation computes (`WorkflowExecution.plan`).

    Attributes:
        requests (dict): {(card_id, port or None): Region} asked.
        asked (dict): {(card_id, port or None): Region}: the requests and
            the union of what the readers of each output ask.
        input_regions (dict): {(card_id, input port): Region} that each
            computed card reads.
        computed (list): Card IDs to compute, upstream first.
        cached (dict): {(card_id, port): WorkflowData} taken from the cache
            (holding `asked`).
        signatures (dict): {card_id: signature}, None without cache.
    """
    requests: dict
    asked: dict
    input_regions: dict
    computed: list
    cached: dict
    signatures: dict


class CardsNotPrepared(WorkflowError):
    """A preview would compute cards that are not prepared (`card_ids`)."""
    def __init__(self, card_ids):
        super().__init__(f'Cards {card_ids} are not prepared.')
        self.card_ids = card_ids


class WorkflowExecution:
    """Evaluate a `Workflow` on its Positions: whole runs (`run`) and
    regions of outputs (`evaluate`, previews), with an optional
    `cache.ResultCache`.

    Call `prepare()` (on the GUI thread in the GUI: models may ask
    questions), then `run()` (in a worker thread in the GUI), and
    `release()` at the end, also after errors.

    Args:
        workflow (Workflow): The workflow.
        context (RunContext): Logger, model factory, abort check.
        progress_func (callable): `progress_func(done, total)` after each
            card of each Position.

    Attributes:
        nodeInfo (dict): {(images_path, card_id): NodeInfo} of the latest
            evaluation of each card on each Position.
    """
    def __init__(self, workflow, context=None, progress_func=None):
        self.workflow = workflow
        self.context = RunContext() if context is None else context
        self.progress_func = progress_func
        self.nodeInfo = {}
        self._prepared = []

    def _runner(self, card):
        return self.workflow.runners[card.card_key]

    def prepare(self):
        """Prepare every card (e.g. start models). Return False if the user
        cancelled."""
        for card_id in self.workflow.order:
            card = self.workflow.cards[card_id]
            self._prepared.append(card)
            if not self._runner(card).prepare(card, self.context):
                return False
        return True

    def release(self):
        """Release what `prepare` created (e.g. stop models)."""
        while self._prepared:
            card = self._prepared.pop()
            self._runner(card).release(card, self.context)

    def run(self, images_paths=None, caches=None):
        """Run every card on every Position (default: the workflow's).

        Args:
            images_paths (list): Images folders of the Positions.
            caches (dict): {images_path: cache.ResultCache} of the
                Positions whose results to cache (cards whose whole
                outputs are cached do not run again).

        Raises:
            WorkflowError: The first problem met (the run stops there).
            WorkflowAborted: If the user stopped the run.
        """
        if images_paths is None:
            images_paths = self.workflow.imagesPaths()
        if not images_paths:
            raise WorkflowError('The workflow has no Positions to run on.')
        caches = caches or {}

        total = len(images_paths) * len(self.workflow.order)
        done = 0

        def cardDone(card):
            nonlocal done
            done += 1
            if self.progress_func is not None:
                self.progress_func(done, total)

        for pos_i, images_path in enumerate(images_paths):
            self.context.logger_func(
                f'Running the workflow on Position {pos_i + 1} of '
                f'{len(images_paths)} ({images_path})...'
            )
            position = execution_data.Position(images_path)
            self.runPosition(
                position, cache=caches.get(images_path), on_card=cardDone
            )
        self.context.logger_func('Workflow run completed.')

    def runPosition(self, position, cache=None, on_card=None):
        """Run every card on `position` (`evaluate` with every card asked
        whole); return the `NodeInfo`s. `on_card(card)` after each card."""
        requests = dict.fromkeys(
            ((card_id, None) for card_id in self.workflow.order), Region.ALL
        )
        return self.evaluate(position, requests, cache, on_card)[1]

    def preparePosition(self, position):
        """`preparePosition` of every card, upstream first."""
        for card_id in self.workflow.order:
            card = self.workflow.cards[card_id]
            self._runner(card).preparePosition(card, position)

    def evaluate(self, position, requests, cache=None, on_card=None):
        """Compute the `requests` on `position`: `plan`, then `execute`.

        Returns:
            tuple: ({(card_id, port): WorkflowData holding the region
                asked} of the requests with a port, [NodeInfo]).
        """
        self.preparePosition(position)
        plan = self.plan(position, requests, cache)
        return self.execute(position, plan, cache, on_card)

    def _metasFunc(self, position, signatures, cache):
        """`metas(card_id)` -> {port: Meta} of the card's outputs,
        computed once (also stored in the cache by signature)."""
        @functools.cache
        def metas(card_id):
            if cache is not None:
                stored = cache.get_meta(signatures[card_id])
                if stored is not None:
                    return stored
            card = self.workflow.cards[card_id]
            card_metas = self._runner(card).output_meta(
                card, self._inputMetas(card, metas), position
            )
            if cache is not None:
                cache.put_meta(signatures[card_id], card_metas)
            return card_metas
        return metas

    def _inputMetas(self, card, metas):
        input_metas = {}
        for port, (source_id, source_port) in card.inputs.items():
            source_metas = metas(source_id)
            if source_port not in source_metas:
                raise WorkflowError(
                    f'Input {port + 1} of {card.label} is connected to an '
                    f'output that {self.workflow.cards[source_id].label} '
                    'does not have.'
                )
            input_metas[port] = source_metas[source_port]
        return input_metas

    def outputMetas(self, position, card_id, cache=None):
        """{port: data.Meta} of the outputs of `card_id` on `position`."""
        self.preparePosition(position)
        signatures = None if cache is None else self.workflow.signatures(position)
        return self._metasFunc(position, signatures, cache)(card_id)

    def plan(self, position, requests, cache=None):
        """Which cards compute what for `requests` on `position` (prepared).

        Downstream first, each card is asked the union of what its readers
        and the requests ask of each output. A card whose asked outputs the
        cache holds is not computed and asks nothing of its inputs; the
        other cards ask their inputs `CardRunner.input_regions` (all of
        them for `Region.ALL`), so an output read by several cards is
        computed once, for all of them.

        Args:
            requests (dict): {(card_id, output port): Region} to compute;
                (card_id, None) asks the card to run whole (a run): it is
                taken from the cache only if it has readers and the cache
                holds all they ask.

        Returns:
            Plan: The plan.
        """
        signatures = None if cache is None else self.workflow.signatures(position)
        metas = self._metasFunc(position, signatures, cache)
        asked = dict(requests)
        input_regions, computed, cached = {}, [], {}
        for card_id in reversed(self.workflow.order):
            card = self.workflow.cards[card_id]
            ports = {
                port: region for (asked_id, port), region in asked.items()
                if asked_id == card_id
            }
            if not ports:
                continue
            output_ports = {
                port: region for port, region in ports.items() if port is not None
            }
            if cache is not None and output_ports:
                hits = {
                    port: cache.get(signatures[card_id], port, region)
                    for port, region in output_ports.items()
                }
                if None not in hits.values():
                    cached.update({
                        (card_id, port): hit for port, hit in hits.items()
                    })
                    continue
            computed.insert(0, card_id)
            region = functools.reduce(Region.union, ports.values())
            if region == Region.ALL:
                card_input_regions = dict.fromkeys(card.inputs, Region.ALL)
            else:
                card_input_regions = self._runner(card).input_regions(
                    card, region, self._inputMetas(card, metas), position
                )
            for port, input_region in card_input_regions.items():
                input_regions[(card_id, port)] = input_region
                source = card.inputs[port]
                asked[source] = (
                    asked[source].union(input_region) if source in asked
                    else input_region
                )
        return Plan(requests, asked, input_regions, computed, cached, signatures)

    def _cardRegion(self, plan, card_id):
        return functools.reduce(Region.union, [
            region for (asked_id, _), region in plan.asked.items()
            if asked_id == card_id
        ])

    def _record(self, position, infos, info):
        infos.append(info)
        self.nodeInfo[(position.images_path, info.card_id)] = info

    def execute(self, position, plan, cache=None, on_card=None):
        """Run the computed cards of `plan` on `position`, upstream first,
        each once, with their inputs (from this evaluation or the cache)
        cut to the regions they asked; store their outputs in the cache
        (if given). Outputs are kept only until their last reader ran,
        except the requested ones. Records a `NodeInfo` per card of the
        plan (`nodeInfo`); `on_card(card)` after each.

        Returns:
            tuple: As `evaluate`.

        Raises:
            WorkflowError, WorkflowAborted: As `run`; the runner's errors.
        """
        computed = set(plan.computed)
        cached_ids = {card_id for card_id, _ in plan.cached}
        results = dict(plan.cached)
        lastReader = {}
        for card_id in plan.computed:
            for port, source in self.workflow.cards[card_id].inputs.items():
                if (card_id, port) in plan.input_regions:
                    lastReader[source] = card_id
        infos = []
        for card_id in self.workflow.order:
            if card_id not in computed and card_id not in cached_ids:
                continue
            card = self.workflow.cards[card_id]
            region = self._cardRegion(plan, card_id)
            if card_id not in computed:
                self.context.logger_func(f'  {card.label}: cached result.')
                self._record(position, infos, NodeInfo(
                    card_id, 'cached', region, _outputsSummary({
                        port: data for (cached_id, port), data in plan.cached.items()
                        if cached_id == card_id
                    })
                ))
                if on_card is not None:
                    on_card(card)
                continue
            if self.context.is_aborted():
                self._record(position, infos, NodeInfo(card_id, 'aborted', region))
                raise WorkflowAborted('The workflow run was stopped.')
            ports = [
                port for port in card.inputs if (card_id, port) in plan.input_regions
            ]
            missing = [
                port + 1 for port in ports if card.inputs[port] not in results
            ]
            if missing:
                raise WorkflowError(
                    f'Input(s) {missing} of {card.label} are connected to '
                    'outputs that the cards upstream do not have.'
                )
            inputs = {
                port: results[card.inputs[port]].subset(
                    plan.input_regions[(card_id, port)]
                )
                for port in ports
            }
            self.context.logger_func(f'  {card.label}...')
            start = time.perf_counter()
            try:
                outputs = self._runner(card).run(
                    card, inputs, position, self.context, region
                )
                for port, output in outputs.items():
                    asked = plan.asked.get((card_id, port))
                    if asked is not None and not output.region.covers(asked):
                        raise WorkflowError(
                            f'{card.label} computed {output.region} of '
                            f'output {port + 1}, but {asked} was asked.'
                        )
            except Exception as err:
                status = 'aborted' if isinstance(err, WorkflowAborted) else 'error'
                self._record(position, infos, NodeInfo(
                    card_id, status, region, duration=time.perf_counter() - start,
                    error=str(err)
                ))
                raise
            self._record(position, infos, NodeInfo(
                card_id, 'computed', region, _outputsSummary(outputs),
                time.perf_counter() - start
            ))
            for port, output in outputs.items():
                if cache is not None:
                    cache.put(plan.signatures[card_id], port, output)
                if (card_id, port) in lastReader or (card_id, port) in plan.requests:
                    results[(card_id, port)] = output
            # Only what later cards or the requests read (peak memory: a
            # few arrays of the Position, not every step's)
            inputs = outputs = output = None
            for source in card.inputs.values():
                if lastReader.get(source) == card_id and source not in plan.requests:
                    results.pop(source, None)
            if on_card is not None:
                on_card(card)
        requested = {
            key: results[key].subset(region)
            for key, region in plan.requests.items() if key[1] is not None
        }
        return requested, infos


class PreviewSession:
    """Cards prepared for previews of a workflow, and their evaluation
    with a cache (Qt-free part of the GUI's preview).

    On the GUI thread: `cardsToPrepare` then `prepare` (models may ask
    questions), `update` at each new snapshot of the workflow and
    `release` at the end; in a worker thread: `evaluate` (never at the
    same time as the others).

    Args:
        workflow (Workflow): Snapshot of the workflow.
        cache (cache.ResultCache): The results kept between previews.
        context (RunContext): Logger, model factory, abort check.
    """
    def __init__(self, workflow, cache, context=None):
        self.cache = cache
        self.execution = WorkflowExecution(workflow, context)
        # {card_id: (own_signature, CardSpec)}
        self._prepared = {}

    @property
    def workflow(self):
        return self.execution.workflow

    @property
    def context(self):
        return self.execution.context

    def _plan(self, position, card_id, port, region):
        self.execution.preparePosition(position)
        return self.execution.plan(
            position, {(card_id, port): region}, self.cache
        )

    def cardsToPrepare(self, position, card_id, port, region):
        """IDs of the cards that previewing `region` of output `port` of
        `card_id` computes and that are not prepared yet."""
        plan = self._plan(position, card_id, port, region)
        return [
            computed_id for computed_id in plan.computed
            if computed_id not in self._prepared
        ]

    def prepare(self, card_ids):
        """Prepare the cards (`CardRunner.prepare`). Return False if the
        user cancelled."""
        for card_id in card_ids:
            card = self.workflow.cards[card_id]
            self._prepared[card_id] = (own_signature(card), card)
            if not self.workflow.runners[card.card_key].prepare(card, self.context):
                return False
        return True

    def evaluate(self, position, card_id, port, region):
        """`region` of output `port` of `card_id` on `position`.

        Returns:
            tuple: (WorkflowData holding `region`, [NodeInfo]).

        Raises:
            CardsNotPrepared: The evaluation needs cards not prepared
                (e.g. the cache dropped results since `cardsToPrepare`).
        """
        plan = self._plan(position, card_id, port, region)
        missing = [
            computed_id for computed_id in plan.computed
            if computed_id not in self._prepared
        ]
        if missing:
            raise CardsNotPrepared(missing)
        outputs, infos = self.execution.execute(position, plan, self.cache)
        return outputs[(card_id, port)], infos

    def _releaseCard(self, card_id):
        _, card = self._prepared.pop(card_id)
        self.workflow.runners[card.card_key].release(card, self.context)

    def update(self, workflow, positions=()):
        """Use the new snapshot `workflow`: release the prepared cards that
        are gone or whose own content changed (`own_signature`) and drop
        the cached results that no card of `positions` has anymore
        (`ResultCache.retain`)."""
        for card_id, (signature, _) in list(self._prepared.items()):
            card = workflow.cards.get(card_id)
            if card is None or own_signature(card) != signature:
                self._releaseCard(card_id)
        nodeInfo = self.execution.nodeInfo
        self.execution = WorkflowExecution(workflow, self.context)
        self.execution.nodeInfo = nodeInfo
        signatures = set()
        for position in positions:
            self.execution.preparePosition(position)
            signatures.update(workflow.signatures(position).values())
        self.cache.retain(signatures)

    def release(self):
        """Release every prepared card."""
        for card_id in list(self._prepared):
            self._releaseCard(card_id)
