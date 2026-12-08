"""Reporting API.

The path a person follows when a number looks wrong::

    scores   one line per checkpoint, one column per benchmark
    trace    one benchmark: the score per tag value, then the worst samples
    sample   one sample: the raw prompt, the expected answer, the model's
             reply, and where each of them is stored
    diff     two checkpoints on the same samples: what got better or worse

Every number shown is an average of per-sample scores read from the records
of a run, and every record names its sample, its unit and, through the unit,
the model, the dataset version and the stored reply. The reports only read
the store.
"""

from tslm_eval.core.reporting.comparison import diff
from tslm_eval.core.reporting.overview import models, status
from tslm_eval.core.reporting.sample_view import sample
from tslm_eval.core.reporting.score_table import scores
from tslm_eval.core.reporting.tracing import trace

__all__ = ["diff", "models", "sample", "scores", "status", "trace"]
