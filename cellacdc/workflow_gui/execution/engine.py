"""Engine of the workflow execution: read a saved workflow (`Workflow`) and
run its cards on every Position (`WorkflowExecution`)."""
import json
import os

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
    segmentation (input 1): their runners refuse them (`metrics.measured
    is not segm`), after every card upstream ran.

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
    modules of `runner_modules`) implement `run` and, if needed,
    `read_content`, `prepare` and `release`."""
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

    def run(self, card, inputs, position, context):
        """Run the card on one Position.

        Args:
            card (CardSpec): The card.
            inputs (dict): {input port: WorkflowData} of the connected
                inputs.
            position (data.Position): The Position.
            context (RunContext): Logger and the factories of the run.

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


class WorkflowExecution:
    """Run a `Workflow` on its Positions.

    Call `prepare()` (on the GUI thread in the GUI: models may ask
    questions), then `run()` (in a worker thread in the GUI), and
    `release()` at the end, also after errors.

    Args:
        workflow (Workflow): The workflow.
        context (RunContext): Logger, model factory, abort check.
        progress_func (callable): `progress_func(done, total)` after each
            card of each Position.
    """
    def __init__(self, workflow, context=None, progress_func=None):
        self.workflow = workflow
        self.context = RunContext() if context is None else context
        self.progress_func = progress_func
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

    def run(self, images_paths=None):
        """Run every card on every Position (default: the workflow's).

        Raises:
            WorkflowError: The first problem met (the run stops there).
            WorkflowAborted: If the user stopped the run.
        """
        if images_paths is None:
            images_paths = self.workflow.imagesPaths()
        if not images_paths:
            raise WorkflowError('The workflow has no Positions to run on.')

        total = len(images_paths) * len(self.workflow.order)
        done = 0
        for pos_i, images_path in enumerate(images_paths):
            self.context.logger_func(
                f'Running the workflow on Position {pos_i + 1} of '
                f'{len(images_paths)} ({images_path})...'
            )
            position = execution_data.Position(images_path)
            for _ in self.runPosition(position):
                done += 1
                if self.progress_func is not None:
                    self.progress_func(done, total)
        self.context.logger_func('Workflow run completed.')

    def runPosition(self, position):
        """Run the cards on `position`, upstream cards first; yield after
        each card."""
        lastReader = {}
        for card_id in self.workflow.order:
            card = self.workflow.cards[card_id]
            self._runner(card).preparePosition(card, position)
            for source in card.inputs.values():
                lastReader[source] = card_id
        # Only outputs that a later card reads, until its last reader ran
        # (peak memory: a few arrays of the Position, not every step's)
        outputs = {}
        for card_id in self.workflow.order:
            if self.context.is_aborted():
                raise WorkflowAborted('The workflow run was stopped.')
            card = self.workflow.cards[card_id]
            inputs = {
                port: outputs[source]
                for port, source in card.inputs.items()
                if source in outputs
            }
            missing = [
                port + 1 for port, source in card.inputs.items()
                if source not in outputs
            ]
            if missing:
                raise WorkflowError(
                    f'Input(s) {missing} of {card.label} are connected to '
                    'outputs that the cards upstream do not have.'
                )
            self.context.logger_func(f'  {card.label}...')
            card_outputs = self._runner(card).run(
                card, inputs, position, self.context
            )
            outputs.update({
                (card_id, port): data for port, data in card_outputs.items()
                if (card_id, port) in lastReader
            })
            del inputs, card_outputs
            for source in card.inputs.values():
                if lastReader[source] == card_id:
                    outputs.pop(source, None)
            yield card
