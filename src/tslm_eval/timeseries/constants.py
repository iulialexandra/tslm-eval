"""The vocabulary that the generated datasets and the stand-in models share."""

CONTEXT = 96
"""The number of values of a series that a forecasting prompt shows."""

HORIZON = 24
"""The number of values that a forecasting prompt asks for."""

LENGTH = 128
"""The number of values of a series in the classification and anomaly prompts."""

SHAPES = ["sine", "square", "sawtooth", "random walk", "noise"]
"""The answers of the shape classification task."""

TRENDS = ["rising", "falling", "flat"]
"""The one-word answers of the forecasting task."""

FORECASTING = "forecasting"
"""The task type of a forecast with a one-word answer."""

CLASSIFICATION = "classification"
"""The task type of a classification with a short answer."""

ANOMALY_DETECTION = "anomaly_detection"
"""The task type of a yes/no anomaly question."""

LOCALIZATION = "localization"
"""The task type of finding a stretch of a series."""

QUESTION_ANSWERING = "question_answering"
"""The task type of a question about one or more series."""
