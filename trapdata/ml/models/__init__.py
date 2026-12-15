from enum import Enum, EnumMeta

from .classification import BinaryClassifier, SpeciesClassifier
from .localization import ObjectDetector
from .tracking import FeatureExtractor


class ModelChoiceEnum(str, Enum):
    pass


def get_default_model(choices: EnumMeta) -> str:
    """
    Return the first model from the dictionary of choices.
    Order is not guaranteed, different models may be returned.

    Raises an exception if no models are available.
    """
    choice_list = list(choices)
    if not choice_list:
        raise Exception("Not choices available for model type")
    return choice_list[0].value  # type: ignore


def desktop_object_detectors() -> list[type[ObjectDetector]]:
    """Return the detectors the desktop app and CLI offer, in definition order.

    Every descendant of ObjectDetector is a candidate, not only its direct
    subclasses, so a detector cannot become selectable just by sharing a base
    class. Detectors marked api_only, which include every API wrapper, run only
    behind the API and the Antenna worker and are left out.
    """
    detectors = []
    pending = list(ObjectDetector.__subclasses__())
    while pending:
        Model = pending.pop(0)
        pending[:0] = Model.__subclasses__()
        if not Model.api_only:
            detectors.append(Model)
    return detectors


_desktop_object_detectors = desktop_object_detectors()
object_detectors = {Model.name: Model for Model in _desktop_object_detectors}
ObjectDetectorChoice = ModelChoiceEnum(
    "ObjectDetectorChoice",
    {Model.get_key(): Model.name for Model in _desktop_object_detectors},
)
DEFAULT_OBJECT_DETECTOR = get_default_model(ObjectDetectorChoice)


binary_classifiers = {Model.name: Model for Model in BinaryClassifier.__subclasses__()}
BinaryClassifierChoice = ModelChoiceEnum(
    "BinaryClassifierChoice",
    {Model.get_key(): Model.name for Model in BinaryClassifier.__subclasses__()},
)
DEFAULT_BINARY_CLASSIFIER = get_default_model(BinaryClassifierChoice)


species_classifiers = {
    Model.name: Model for Model in SpeciesClassifier.__subclasses__()
}
SpeciesClassifierChoice = ModelChoiceEnum(
    "SpeciesClassifierChoice",
    {Model.get_key(): Model.name for Model in SpeciesClassifier.__subclasses__()},
)
DEFAULT_SPECIES_CLASSIFIER = get_default_model(SpeciesClassifierChoice)


feature_extractors = {Model.name: Model for Model in FeatureExtractor.__subclasses__()}
FeatureExtractorChoice = ModelChoiceEnum(
    "TrackingAlgorithm",
    {Model.get_key(): Model.name for Model in FeatureExtractor.__subclasses__()},
)
DEFAULT_FEATURE_EXTRACTOR = get_default_model(FeatureExtractorChoice)
