import os
import numpy as np
import pickle
from copy import deepcopy
from abc import ABC, abstractmethod
from typing import Type, Callable, List
from datetime import datetime

from scipy.optimize._minimize import minimize, MINIMIZE_METHODS
from scipy.optimize import LinearConstraint, NonlinearConstraint, Bounds

from ..backends.basebackend import VQABaseBackend
from ..backends.qaoa_vectorized import QAOAvectorizedBackendSimulator
from ..qaoa_components.variational_parameters.variational_baseparams import (
    QAOAVariationalBaseParams,
)
from . import optimization_methods as om
from .pennylane import optimization_methods_pennylane as ompl

from .logger_vqa import Logger
from ..algorithms.qaoa.qaoa_result import QAOAResult

from ..derivatives.derivative_functions import derivative
from ..derivatives.qfim import qfim

###
# TODO: Find better place for this

import pandas as pd
from typing import Any


def save_parameter(parameter_name: str, parameter_value: Any):
    pass


###


class OptimizeVQA(ABC):
    """
    Training Class for optimizing VQA algorithm that wraps around VQABaseBackend and QAOAVariationalBaseParams objects.
    This function utilizes the `update_from_raw` of the QAOAVariationalBaseParams class and `expectation` method of
    the VQABaseBackend class to create a wrapper callable which is passed into scipy.optimize.minimize for minimization.
    Only the trainable parameters should be passed instead of the complete
    AbstractParams object. The construction is completely backend and type
    of VQA agnostic.

    This class is an AbstractBaseClass on top of which other specific Optimizer
    classes are built.

    .. Tip::
        Optimizer that usually work the best for quantum optimization problems

        * Gradient free optimizer - Cobyla

    Parameters
    ----------
    vqa_object:
        Backend object of class VQABaseBackend which contains information on the
        backend used to perform computations, and the VQA circuit.
    variational_params:
        Object of class QAOAVariationalBaseParams, which contains information on the circuit to be executed,
        the type of parametrisation, and the angles of the VQA circuit.
    method:
        which method to use for optimization. Choose a method from the list
        of supported methods by scipy optimize, or from the list of custom gradient optimisers.
    optimizer_dict:
        All extra parameters needed for customising the optimising, as a dictionary.
    Optimizers that usually work the best for quantum optimization problems:
        #. Gradient free optimizer: BOBYQA, ImFil, Cobyla
        #. Gradient based optimizer: L-BFGS, ADAM (With parameter shift gradients)

        Note: Adam is not a part of scipy, it will added in a future version
    """

    def __init__(
        self,
        vqa_object: Type[VQABaseBackend],
        variational_params: Type[QAOAVariationalBaseParams],
        optimizer_dict: dict,
    ):
        if not isinstance(vqa_object, VQABaseBackend):
            raise TypeError(f"The specified cost object must be of type VQABaseBackend")

        self.vqa = vqa_object
        # extract initial parameters from the params of vqa_object
        self.variational_params = variational_params
        self.initial_params = variational_params.raw()
        self.method = optimizer_dict["method"].lower()
        self.save_to_csv = optimizer_dict.get("save_intermediate", False)

        self.log = Logger(
            {
                "cost": {
                    "history_update_bool": optimizer_dict.get("cost_progress", True),
                    "best_update_string": "LowestOnly",
                },
                "measurement_outcomes": {
                    "history_update_bool": optimizer_dict.get(
                        "optimization_progress", False
                    ),
                    "best_update_string": "Replace",
                },
                "param_log": {
                    "history_update_bool": optimizer_dict.get("parameter_log", True),
                    "best_update_string": "Replace",
                },
                "eval_number": {
                    "history_update_bool": False,
                    "best_update_string": "Replace",
                },
                "func_evals": {
                    "history_update_bool": False,
                    "best_update_string": "HighestOnly",
                },
                "jac_func_evals": {
                    "history_update_bool": False,
                    "best_update_string": "HighestOnly",
                },
                "qfim_func_evals": {
                    "history_update_bool": False,
                    "best_update_string": "HighestOnly",
                },
                "job_ids": {
                    "history_update_bool": True,
                    "best_update_string": "Replace",
                },
                "n_shots": {
                    "history_update_bool": True,
                    "best_update_string": "Replace",
                },
            },
            {
                "root_nodes": [
                    "cost",
                    "func_evals",
                    "jac_func_evals",
                    "qfim_func_evals",
                    "n_shots",
                ],
                "best_update_structure": (
                    ["cost", "param_log"],
                    ["cost", "measurement_outcomes"],
                    ["cost", "job_ids"],
                    ["cost", "eval_number"],
                ),
            },
        )

        self.log.log_variables(
            {"func_evals": 0, "jac_func_evals": 0, "qfim_func_evals": 0}
        )

    @abstractmethod
    def __repr__(self):
        """
        Overview of the instantiated optimier/trainer.
        """
        string = f"Optimizer for VQA of type: {type(self.vqa).__base__.__name__} \n"
        string += f"Backend: {type(self.vqa).__name__} \n"
        string += f"Method: {str(self.method).upper()}\n"

        return string

    def __call__(self):
        """
        Call the class instance to initiate the training process.
        """
        self.optimize()
        return self

    # def evaluate_jac(self, x):

    def optimize_this(self, x, n_shots=None):
        """
        A function wrapper to execute the circuit in the backend. This function
        will be passed as argument to be optimized by scipy optimize.

        Parameters
        ----------
        x:
            Parameters (a list of floats) over which optimization is performed.
        n_shots:
            Number of shots to be used for the backend when computing the expectation.
            If None, nothing is passed to the backend.

        Returns
        -------
        cost value:
            Cost value which is evaluated on the declared backend.

        Returns
        -------
        :
            Cost Value evaluated on the declared backed or on the Wavefunction Simulator if specified so
        """
        pass

    @abstractmethod
    def optimize(self):
        """
        Main method which implements the optimization process.
        Child classes must implement this method according to their respective
        optimization process.

        Returns
        -------
        :
            The optimized return object from the ``scipy.optimize`` package the result
            is assigned to the attribute ``opt_result``
        """
        pass

    def results_dictionary(self, file_path: str = None, file_name: str = None):
        """
        This method formats a dictionary that consists of all the results from
        the optimization process. The dictionary is returned by this method.
        The results can also be saved by providing the path to save the pickled file

        .. Important::
            Child classes must implement this method so that the returned object,
            a ``Dictionary`` is consistent across all Optimizers.

        TODO:
            Decide results datatype: dictionary or namedtuple?

        Parameters
        ----------
        file_path:
            To save the results locally on the machine in pickle format, specify
            the entire file path to save the result_dictionary.

        file_name:
            Custom name for to save the data; a generic name with the time of
            optimization is used if not specified
        """
        pass


class ScipyOptimizer(OptimizeVQA):
    """
    Python vanilla scipy based optimizer for the VQA class.

    .. Tip::
        Using bounds may result in lower optimization performance

    Parameters
    ----------
    vqa_object:
        Backend object of class VQABaseBackend which contains information on the
        backend used to perform computations, and the VQA circuit.

    variational_params:
        Object of class QAOAVariationalBaseParams, which contains information on
        the circuit to be executed,  the type of parametrisation,
        and the angles of the VQA circuit.

    optimizer_dict:
        * 'jac': gradient as ``Callable``, if defined else ``None``
        * 'hess': hessian as ``Callable``, if defined else ``None``
        * 'bounds': parameter bounds while training, defaults to ``None``
        * 'constraints': Linear/Non-Linear constraints (only for COBYLA, SLSQP and trust-constr)
        * 'tol': Tolerance for termination
        * 'maxiter': sets ``maxiters = 100`` by default if not specified.
        * 'maxfev': sets ``maxfev = 100`` by default if not specified.
        * 'optimizer_options': dictionary of optimiser-specific arguments, defaults to ``None``
    """

    GRADIENT_FREE = ["cobyla", "nelder-mead", "powell", "slsqp"]
    SCIPY_METHODS = MINIMIZE_METHODS

    def __init__(
        self,
        vqa_object: Type[VQABaseBackend],
        variational_params: Type[QAOAVariationalBaseParams],
        optimizer_dict: dict,
    ):
        super().__init__(vqa_object, variational_params, optimizer_dict)

        self.vqa_object = vqa_object
        self._validate_and_set_params(optimizer_dict)

    def _validate_and_set_params(self, optimizer_dict):
        """
        Verify that the specified arguments are valid for the particular optimizer.
        """
        pass

    def __repr__(self):
        """
        Overview of the instantiated optimier/trainer.
        """
        maxiter = self.options["maxiter"]
        string = f"Optimizer for VQA of type: {type(self.vqa).__base__.__name__} \n"
        string += f"Backend: {type(self.vqa).__name__} \n"
        string += f"Method: {str(self.method).upper()} with Max Iterations: {maxiter}\n"

        return string

    def optimize(self):
        """
        Main method which implements the optimization process using ``scipy.minimize``.

        Returns
        -------
        :
            Returns self after the optimization process is completed.
        """
        pass


class CustomScipyGradientOptimizer(OptimizeVQA):
    """
    Python custom scipy gradient based optimizer for the VQA class.

    .. Tip::
        Using bounds may result in lower optimization performance

    Parameters
    ----------
    vqa_object:
        Backend object of class VQABaseBackend which contains information on
        the backend used to perform computations, and the VQA circuit.

    variational_params:
        Object of class QAOAVariationalBaseParams, which contains information on
        the circuit to be executed,  the type of parametrisation,
        and the angles of the VQA circuit.

    optimizer_dict:
        * 'jac': gradient as ``Callable``, if defined else ``None``
        * 'hess': hessian as ``Callable``, if defined else ``None``
        * 'bounds': parameter bounds while training, defaults to ``None``
        * 'constraints': Linear/Non-Linear constraints (only for COBYLA, SLSQP and trust-constr)
        * 'tol': Tolerance for termination
        * 'maxiter': sets ``maxiters = 100`` by default if not specified.
        * 'maxfev': sets ``maxfev = 100`` by default if not specified.
        * 'optimizer_options': dictionary of optimiser-specific arguments, defaults to ``None``

    """

    CUSTOM_GRADIENT_OPTIMIZERS_MAPPER = {
        "vgd": om.grad_descent,
        "newton": om.newton_descent,
        "rmsprop": om.rmsprop,
        "natural_grad_descent": om.natural_grad_descent,
        "spsa": om.SPSA,
        "cans": om.CANS,
        "icans": om.iCANS,
    }
    CUSTOM_GRADIENT_OPTIMIZERS = list(CUSTOM_GRADIENT_OPTIMIZERS_MAPPER.keys())

    def __init__(
        self,
        vqa_object: Type[VQABaseBackend],
        variational_params: Type[QAOAVariationalBaseParams],
        optimizer_dict: dict,
    ):
        super().__init__(vqa_object, variational_params, optimizer_dict)

        self.vqa_object = vqa_object
        self._validate_and_set_params(optimizer_dict)

    def _validate_and_set_params(self, optimizer_dict):
        """
        Verify that the specified arguments are valid for the particular optimizer.
        """
        pass

    def __repr__(self):
        """
        Overview of the instantiated optimier/trainer.
        """
        maxiter = self.options["maxiter"]
        string = f"Optimizer for VQA of type: {type(self.vqa).__base__.__name__} \n"
        string += f"Backend: {type(self.vqa).__name__} \n"
        string += f"Method: {str(self.method).upper()} with Max Iterations: {maxiter}\n"

        return string

    def optimize(self):
        """
        Main method which implements the optimization process using ``scipy.minimize``.

        Returns
        -------
        :
            Returns self after the optimization process is completed.
            The optimized result is assigned to the attribute ``opt_result``
        """
        pass


class PennyLaneOptimizer(OptimizeVQA):
    """
    Python custom scipy optimization with pennylane optimizers for the VQA class.

    .. Tip::
        Using bounds may result in lower optimization performance

    Parameters
    ----------
    vqa_object:
        Backend object of class VQABaseBackend which contains information on
        the backend used to perform computations, and the VQA circuit.

    variational_params:
        Object of class QAOAVariationalBaseParams, which contains information on
        the circuit to be executed,  the type of parametrisation,
        and the angles of the VQA circuit.

    optimizer_dict:
        * 'jac': gradient as ``Callable``, if defined else ``None``
        * 'hess': hessian as ``Callable``, if defined else ``None``
        * 'bounds': parameter bounds while training, defaults to ``None``
        * 'constraints': Linear/Non-Linear constraints (only for COBYLA, SLSQP and trust-constr)
        * 'tol': Tolerance for termination
        * 'maxiter': sets ``maxiters = 100`` by default if not specified.
        * 'maxfev': sets ``maxfev = 100`` by default if not specified.
        * 'optimizer_options': dictionary of optimiser-specific arguments, defaults to ``None``. Used also for the pennylande optimizers (and step function) arguments.

    """

    PENNYLANE_OPTIMIZERS = list(ompl.AVAILABLE_OPTIMIZERS.keys())

    def __init__(
        self,
        vqa_object: Type[VQABaseBackend],
        variational_params: Type[QAOAVariationalBaseParams],
        optimizer_dict: dict,
    ):
        super().__init__(vqa_object, variational_params, optimizer_dict)

        self.vqa_object = vqa_object
        self._validate_and_set_params(optimizer_dict)

    def _validate_and_set_params(self, optimizer_dict):
        """
        Verify that the specified arguments are valid for the particular optimizer.
        """
        pass

    def __repr__(self):
        """
        Overview of the instantiated optimier/trainer.
        """
        maxiter = self.options["maxiter"]
        string = f"Optimizer for VQA of type: {type(self.vqa).__base__.__name__} \n"
        string += f"Backend: {type(self.vqa).__name__} \n"
        string += f"Method: {str(self.method).upper()} with Max Iterations: {maxiter}\n"

        return string

    def optimize(self):
        """
        Main method which implements the optimization process using ``scipy.minimize``.

        Returns
        -------
        :
            Returns self after the optimization process is completed. The optimized result is assigned to the attribute ``opt_result``
        """
        pass
