from __future__ import annotations

from .plugin_finder import PLUGIN_DICT
from .devices_core import DeviceBase, DeviceLocal


def device_class_arg_mapper(
    device_class: DeviceBase,
    hub: str = None,
    group: str = None,
    project: str = None,
    as_emulator: bool = None,
    as_qvm: bool = None,
    noisy: bool = None,
    compiler_timeout: float = None,
    execution_timeout: float = None,
    client_configuration: QCSClient = None,
    endpoint_id: str = None,
    # engagement_manager: EngagementManager = None,
    folder_name: str = None,
    s3_bucket_name: str = None,
    aws_region: str = None,
    resource_id: str = None,
    az_location: str = None,
) -> dict:
    pass


def create_device(location: str, name: str, **kwargs):
    """
    This function returns an instance of the appropriate device class.

    Parameters
    ----------
    device_name: str
        The name of the device to be accessed.
    device_location: str
        The location of the device to be accessed.
    kwargs: dict
        A dictionary of keyword arguments to be passed to the device class.
        These will be used to initialise the device.

    Returns
    -------
    device: DeviceBase
        An instance of the appropriate device class.
    """

    location = location.lower()

    location_device_mapper = dict()
    location_device_mapper.update({"local": DeviceLocal})
    location_device_mapper.update(
        zip(
            [each_value.device_location for each_value in PLUGIN_DICT.values()],
            [each_value.device_plugin for each_value in PLUGIN_DICT.values()],
        )
    )

    if location in location_device_mapper.keys():
        device_class = location_device_mapper[location]
    else:
        raise ValueError(
            f"Invalid device location, Choose from: {location_device_mapper.keys()}"
        )

    return device_class(device_name=name, **kwargs)
