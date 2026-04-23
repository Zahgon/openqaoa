"""
Conversion functions for the different QAOA Parametrizations. So far we only
only support going from less to more specialiced parametrizations. The type
tree looks as follows:
   Extended   <--------- FourierExtended
       ^                      ^
       |                      |
StandardWithBias <------ FourierWithBias
       ^                      ^
       |                      |
    Standard  <----------- Fourier
       ^
       |
    Annealing
"""
from __future__ import annotations
from copy import deepcopy
import numpy as np
from scipy.fftpack import dct, dst

from . import annealingparams, standardparams, fourierparams, extendedparams

QAOAVariationalAnnealingParams = annealingparams.QAOAVariationalAnnealingParams
QAOAVariationalStandardParams = standardparams.QAOAVariationalStandardParams
QAOAVariationalExtendedParams = extendedparams.QAOAVariationalExtendedParams
QAOAVariationalStandardWithBiasParams = (
    standardparams.QAOAVariationalStandardWithBiasParams
)
QAOAVariationalFourierParams = fourierparams.QAOAVariationalFourierParams
QAOAVariationalFourierWithBiasParams = (
    fourierparams.QAOAVariationalFourierWithBiasParams
)
QAOAVariationalFourierExtendedParams = (
    fourierparams.QAOAVariationalFourierExtendedParams
)


def annealing_to_standard(
    params: QAOAVariationalAnnealingParams,
) -> QAOAVariationalStandardParams:
    pass


def standard_to_standard_w_bias(
    params: QAOAVariationalStandardParams,
) -> QAOAVariationalStandardWithBiasParams:
    pass


def standard_w_bias_to_extended(
    params: QAOAVariationalStandardWithBiasParams,
) -> QAOAVariationalExtendedParams:
    pass


def fourier_to_standard(
    params: QAOAVariationalFourierParams,
) -> QAOAVariationalStandardParams:
    pass


def fourier_w_bias_to_standard_w_bias(
    params: QAOAVariationalFourierWithBiasParams,
) -> QAOAVariationalStandardWithBiasParams:
    pass


def fourier_to_fourier_w_bias(
    params: QAOAVariationalFourierParams,
) -> QAOAVariationalFourierWithBiasParams:
    pass


def fourier_w_bias_to_fourier_extended(
    params: QAOAVariationalFourierWithBiasParams,
) -> QAOAVariationalFourierExtendedParams:
    pass


def fourier_extended_to_extended(
    params: QAOAVariationalFourierExtendedParams,
) -> QAOAVariationalExtendedParams:
    pass


# #############################################################################
# And now all the possible compositions as well:
# Todo: Create this code automatically by traversing the tree?
# #############################################################################


def annealing_to_standard_w_bias(
    params: QAOAVariationalAnnealingParams,
) -> QAOAVariationalStandardWithBiasParams:
    pass


def annealing_to_extended(
    params: QAOAVariationalAnnealingParams,
) -> QAOAVariationalExtendedParams:
    pass


def standard_to_extended(
    params: QAOAVariationalStandardParams,
) -> QAOAVariationalExtendedParams:
    pass


def fourier_to_fourier_extended(
    params: QAOAVariationalFourierParams,
) -> QAOAVariationalFourierExtendedParams:
    pass


def fourier_to_standard_w_bias(
    params: QAOAVariationalFourierParams,
) -> QAOAVariationalStandardWithBiasParams:
    pass


def fourier_to_extended(
    params: QAOAVariationalFourierParams,
) -> QAOAVariationalExtendedParams:
    pass


def fourier_w_bias_to_extended(
    params: QAOAVariationalFourierWithBiasParams,
) -> QAOAVariationalExtendedParams:
    pass


# A dict with all the conversion functions accessible by
# (input_type, output_type)
conversion_functions = {
    (
        QAOAVariationalFourierExtendedParams,
        QAOAVariationalExtendedParams,
    ): fourier_extended_to_extended,
    (
        QAOAVariationalFourierWithBiasParams,
        QAOAVariationalStandardWithBiasParams,
    ): fourier_w_bias_to_standard_w_bias,
    (QAOAVariationalFourierParams, QAOAVariationalStandardParams): fourier_to_standard,
    (
        QAOAVariationalAnnealingParams,
        QAOAVariationalStandardParams,
    ): annealing_to_standard,
    (
        QAOAVariationalStandardParams,
        QAOAVariationalStandardWithBiasParams,
    ): standard_to_standard_w_bias,
    (
        QAOAVariationalStandardWithBiasParams,
        QAOAVariationalExtendedParams,
    ): standard_w_bias_to_extended,
    (
        QAOAVariationalFourierParams,
        QAOAVariationalFourierWithBiasParams,
    ): fourier_to_fourier_w_bias,
    (
        QAOAVariationalFourierWithBiasParams,
        QAOAVariationalFourierExtendedParams,
    ): fourier_w_bias_to_fourier_extended,
    (
        QAOAVariationalAnnealingParams,
        QAOAVariationalStandardWithBiasParams,
    ): annealing_to_standard_w_bias,
    (
        QAOAVariationalAnnealingParams,
        QAOAVariationalExtendedParams,
    ): annealing_to_extended,
    (
        QAOAVariationalStandardParams,
        QAOAVariationalExtendedParams,
    ): standard_to_extended,
    (
        QAOAVariationalFourierParams,
        QAOAVariationalFourierExtendedParams,
    ): fourier_to_fourier_extended,
    (
        QAOAVariationalFourierParams,
        QAOAVariationalStandardWithBiasParams,
    ): fourier_to_standard_w_bias,
    (QAOAVariationalFourierParams, QAOAVariationalExtendedParams): fourier_to_extended,
    (
        QAOAVariationalFourierWithBiasParams,
        QAOAVariationalExtendedParams,
    ): fourier_w_bias_to_extended,
}


def converter(params, target_type: type):
    """
    Convert ``params`` to type ``target_type``
    Parameters
    ----------
    params:
        The input parameters
    target_type:
        The target type
    Returns
    -------
    target_type:
        The converted parameters
    Raises
    ------
    TypeError:
        If conversion from type(params) to target_type is not supported.
    """
    try:
        out = conversion_functions[(type(params), target_type)](params)
        return out
    except KeyError:
        raise TypeError(
            f"Conversion from {type(params)} to {target_type} " "not supported."
        )
