"""Tests of describing an object and building it again."""

import pytest

from tslm_eval.core.models import BaseModel
from tslm_eval.core.utils import factory
from tslm_eval.timeseries import Baseline, ToyTSLM


def test_describe_names_the_class_and_the_arguments() -> None:
    """Tests that a description uses the notation of the configuration files."""
    assert factory.describe(ToyTSLM(), {"lags": 48}) == {
        "class_path": "tslm_eval.timeseries.models.networks.toy.ToyTSLM",
        "init_args": {"lags": 48},
    }
    assert factory.describe(Baseline())["init_args"] == {}


def test_instantiate_builds_the_object_that_was_described() -> None:
    """Tests the round trip of an object through its description."""
    model = ToyTSLM(lags=24)
    rebuilt = factory.instantiate(factory.describe(model, model.init_args), BaseModel)
    assert isinstance(rebuilt, ToyTSLM)
    assert rebuilt.init_args == model.init_args


def test_instantiate_without_arguments_calls_the_class_with_none() -> None:
    """Tests that the arguments of a description can be left out."""
    path = "tslm_eval.timeseries.models.networks.baseline.Baseline"
    assert isinstance(factory.instantiate({"class_path": path}, BaseModel), Baseline)


@pytest.mark.parametrize(
    ("class_path", "error"),
    [
        ("Baseline", ValueError),
        ("tslm_eval.no_such_module.Baseline", ImportError),
        ("tslm_eval.timeseries.models.networks.baseline.NoSuchClass", AttributeError),
    ],
    ids=["no module", "unknown module", "unknown class"],
)
def test_instantiate_with_a_class_path_that_leads_nowhere_raises(
    class_path: str, error: type[Exception]
) -> None:
    """Tests that a description is refused before anything it names is called."""
    with pytest.raises(error):
        factory.instantiate({"class_path": class_path}, BaseModel)
