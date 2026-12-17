"""Runner of the Preview card: it only shows the output connected to its
input in the GUI's preview window, so whole runs skip it
(`CardRunner.runs`) and it is never evaluated.
"""
from . import engine


class PreviewRunner(engine.CardRunner):
    """Preview card (content: {}): no outputs, never run."""
    card_key = 'preview'
    runs = False

    def output_meta(self, card, input_metas, position):
        return {}
