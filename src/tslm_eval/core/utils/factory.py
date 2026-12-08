"""Describing an object by its class and arguments, and building it again.

The description is the one the configuration files use::

    class_path: some_package.models.SomeModel
    init_args:
      hidden_size: 128

A checkpoint stores such a description next to its weights. Any process can
then build the model again, and it imports the class only when it needs it.
"""

import importlib
from typing import Any, Mapping, TypeVar

CLASS_PATH = "class_path"
"""The key of the import path of the class."""

INIT_ARGS = "init_args"
"""The key of the arguments the class is called with."""

ObjectType = TypeVar("ObjectType")
"""The type of the object that a description is expected to name."""


def describe(obj: object, init_args: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Describes an object by the import path of its class and its arguments.

    Args:
        obj: The object to describe.
        init_args: The arguments that build an equal object. Defaults to none.

    Returns:
        The description, with the keys `class_path` and `init_args`.
    """
    cls = type(obj)
    return {CLASS_PATH: f"{cls.__module__}.{cls.__qualname__}", INIT_ARGS: dict(init_args or {})}


def instantiate(description: Mapping[str, Any], expected_type: type[ObjectType]) -> ObjectType:
    """Builds the object that a description names.

    The class is imported and checked before it is called, so a description
    can only build what its reader expects.

    Args:
        description: The description, with the key `class_path` and
            optionally the key `init_args`.
        expected_type: The class that the described class has to be, or to
            be a subclass of.

    Returns:
        The object.

    Raises:
        ValueError: If the class path is not written as `package.module.Class`.
        ImportError: If the module of the class cannot be imported.
        AttributeError: If the module has no such class.
        TypeError: If the described class is not a subclass of the expected one.
    """
    class_path = str(description[CLASS_PATH])
    module_name, _, class_name = class_path.rpartition(".")
    if not module_name:
        raise ValueError(f"a class path is written as package.module.Class, got {class_path!r}")

    cls = getattr(importlib.import_module(module_name), class_name)
    if not (isinstance(cls, type) and issubclass(cls, expected_type)):
        raise TypeError(f"{class_path} is not a subclass of {expected_type.__name__}")
    return cls(**description.get(INIT_ARGS, {}))
