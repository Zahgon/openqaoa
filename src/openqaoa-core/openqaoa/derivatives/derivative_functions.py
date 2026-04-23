from __future__ import annotations
from copy import deepcopy
import numpy as np

from ..qaoa_components import QAOAVariationalExtendedParams
from openqaoa.qaoa_components.variational_parameters.variational_baseparams import (
    QAOAVariationalBaseParams,
)
from ..backends.basebackend import QAOABaseBackend
from ..optimizers.logger_vqa import Logger
from ..backends.cost_function import cost_function


def update_and_compute_expectation(
    backend_obj: QAOABaseBackend, params: QAOAVariationalBaseParams, logger: Logger
):
    """
    Helper function that returns a callable that takes in a list/nparray of raw parameters.
    This function will handle:

        #. Updating logger object with `logger.log_variables`
        #. Updating variational parameters with `update_from_raw`
        #. Computing expectation with `backend_obj.expectation`

    Parameters
    ----------
    backend_obj: QAOABaseBackend
        `QAOABaseBackend` object that contains information about the
        backend that is being used to perform the QAOA circuit
    params : QAOAVariationalBaseParams
        `QAOAVariationalBaseParams` object containing variational angles.
    logger: Logger
        Logger Class required to log information from the evaluations
        required for the jacobian/hessian computation.
    Returns
    -------
    out:
        A callable that accepts a list/array of parameters, and returns the
        computed expectation value.
    """

    def fun(args, n_shots=None):
        current_total_eval = logger.func_evals.best[0]
        current_total_eval += 1
        current_jac_eval = logger.jac_func_evals.best[0]
        current_jac_eval += 1
        logger.log_variables(
            {"func_evals": current_total_eval, "jac_func_evals": current_jac_eval}
        )
        params.update_from_raw(args)

        n_shots_dict = {"n_shots": n_shots} if n_shots else {}
        return backend_obj.expectation(params, **n_shots_dict)

    return fun


def update_and_get_counts(
    backend_obj: QAOABaseBackend, params: QAOAVariationalBaseParams, logger: Logger
):
    """
    Helper function that returns a callable that takes in a list/nparray of
    raw parameters.
    This function will handle:

        #. Updating logger object with `logger.log_variables`
        #. Updating variational parameters with `update_from_raw`
        #. Getting the counts dictonary with `backend_obj.get_counts`

    PARAMETERS
    ----------
    backend_obj: QAOABaseBackend
        `QAOABaseBackend` object that contains information about the backend
        that is being used to perform the QAOA circuit
    params : QAOAVariationalBaseParams
        `QAOAVariationalBaseParams` object containing variational angles.
    logger: Logger
        Logger Class required to log information from the evaluations
        required for the jacobian/hessian computation.

    Returns
    -------
    out:
        A callable that accepts a list/array of parameters,
        and returns the counts dictonary.
    """

    def fun(args, n_shots=None):
        current_total_eval = logger.func_evals.best[0]
        current_total_eval += 1
        current_jac_eval = logger.jac_func_evals.best[0]
        current_jac_eval += 1
        logger.log_variables(
            {"func_evals": current_total_eval, "jac_func_evals": current_jac_eval}
        )
        params.update_from_raw(args)

        n_shots_dict = {"n_shots": n_shots} if n_shots else {}
        return backend_obj.get_counts(params, **n_shots_dict)

    return fun


def derivative(
    backend_obj: QAOABaseBackend,
    params: QAOAVariationalBaseParams,
    logger: Logger,
    derivative_type: str = None,
    derivative_method: str = None,
    derivative_options: dict = None,
):
    """
    Returns a callable function that calculates the gradient according
    to the specified `gradient_method`.

    Parameters
    ----------
    backend_obj: QAOABaseBackend
        `QAOABaseBackend` object that contains information about the
        backend that is being used to perform the QAOA circuit
    params : QAOAVariationalBaseParams
        `QAOAVariationalBaseParams` object containing variational angles.
    logger: Logger
        Logger Class required to log information from the evaluations
        required for the jacobian/hessian computation.
    derivative_type : str
        Type of derivative to compute. Either `gradient` or `hessian`.
    derivative_method : str
        Computational method of the derivative.
        Either `finite_difference`, `param_shift`, `stoch_param_shift`, or `grad_spsa`.
    derivative_options : dict
        Dictionary containing options specific to each `derivative_method`.
    cost_std :
        object that computes expectation values when executed. Standard parametrisation.
    cost_ext :
        object that computes expectation values when executed. Extended parametrisation.
        Mainly used to compute parameter shifts at each individual gate,
        which is summed to recover the parameter shift for a parametrised layer.
    Returns
    -------
    out:
        The callable derivative function of the cost function,
        generated based on the `derivative_type`, `derivative_method`,
        and `derivative_options` specified.
    """
    # Default derivative_options used if none are specified.
    default_derivative_options = {
        "stepsize": 0.00001,
        "n_beta_single": -1,
        "n_beta_pair": -1,
        "n_gamma_single": -1,
        "n_gamma_pair": -1,
    }

    derivative_options = (
        {**default_derivative_options, **derivative_options}
        if derivative_options is not None
        else default_derivative_options
    )

    # cost_std = derivative_dict['cost_std']
    # cost_ext = derivative_dict['cost_ext']
    params_ext = QAOAVariationalExtendedParams.empty(backend_obj.qaoa_descriptor)

    derivative_types = ["gradient", "gradient_w_variance", "hessian"]
    assert (
        derivative_type in derivative_types
    ), "Unknown derivative type specified - please choose between " + str(
        derivative_types
    )

    derivative_methods = [
        "finite_difference",
        "param_shift",
        "stoch_param_shift",
        "grad_spsa",
    ]
    assert derivative_method in derivative_methods, (
        "Unknown derivative computation method specified - please choose between "
        + str(derivative_methods)
    )

    params = deepcopy(params)

    if derivative_type == "gradient":
        if derivative_method == "finite_difference":
            out = grad_fd(backend_obj, params, derivative_options, logger)
        elif derivative_method == "param_shift":
            assert (
                params.__class__.__name__ == "QAOAVariationalStandardParams"
            ), f"{params.__class__.__name__} not supported - only Standard Parametrisation is supported for parameter shift/stochastic parameter shift for now."
            out = grad_ps(backend_obj, params, params_ext, derivative_options, logger)
        elif derivative_method == "stoch_param_shift":
            assert (
                params.__class__.__name__ == "QAOAVariationalStandardParams"
            ), f"{params.__class__.__name__} not supported - only Standard Parametrisation is supported for parameter shift/stochastic parameter shift for now."
            out = grad_ps(
                backend_obj,
                params,
                params_ext,
                derivative_options,
                logger,
                stochastic=True,
            )
        elif derivative_method == "grad_spsa":
            out = grad_spsa(backend_obj, params, derivative_options, logger)

    elif derivative_type == "gradient_w_variance":
        if derivative_method == "finite_difference":
            out = grad_fd(
                backend_obj, params, derivative_options, logger, variance=True
            )
        elif derivative_method == "param_shift":
            assert (
                params.__class__.__name__ == "QAOAVariationalStandardParams"
            ), f"{params.__class__.__name__} not supported - only Standard Parametrisation is supported for parameter shift/stochastic parameter shift for now."
            out = grad_ps(
                backend_obj,
                params,
                params_ext,
                derivative_options,
                logger,
                variance=True,
            )
        elif derivative_method == "stoch_param_shift":
            assert (
                params.__class__.__name__ == "QAOAVariationalStandardParams"
            ), f"{params.__class__.__name__} not supported - only Standard Parametrisation is supported for parameter shift/stochastic parameter shift for now."
            out = grad_ps(
                backend_obj,
                params,
                params_ext,
                derivative_options,
                logger,
                stochastic=True,
                variance=True,
            )
        elif derivative_method == "grad_spsa":
            out = grad_spsa(
                backend_obj, params, derivative_options, logger, variance=True
            )

    elif derivative_type == "hessian":
        if derivative_method == "finite_difference":
            out = hessian_fd(backend_obj, params, derivative_options, logger)
        else:
            raise ValueError(
                "Only support hessian derivative method is finite_difference. Your choice: {}".format(
                    derivative_method
                )
            )

    return out


def __create_n_shots_list(n_params, n_shots):
    """
    Creates a list of `n_shots` for each parameter in the variational circuit.

    Parameters
    ----------
    n_params : int
        Number of parameters in the variational circuit.
    n_shots : int or list
        Number of shots to use for each parameter in the variational circuit.
        If `n_shots` is an integer, then the same number of shots is used for each parameter.
        If `n_shots` is a list, then the length of the list must be equal to `n_params`
        and we return the list.

    Returns
    -------
    out:
        List of `n_shots` for each parameter in the variational circuit.
    """

    # If n_shots is a list, then it must be of length n_params,
    # else create a list of length n_params with all elements equal to n_shots
    if isinstance(n_shots, list):
        assert (
            len(n_shots) == n_params
        ), "n_shots must be a list of length equal to the number of parameters."
        n_shots_list = n_shots
    elif isinstance(n_shots, int) or n_shots is None:
        n_shots_list = [n_shots] * n_params
    else:
        raise ValueError("n_shots must be either an integer or a list of integers.")

    return n_shots_list


def __create_n_shots_ext_list(n_params, n_associated_params, n_shots):
    """
    Creates a list of number of shots for each parameter in the extended parametrisation.
    If n_shots is a integer, then it is used for all extended parameters. So, we create a list of length sum(n_associated_params)
    with all elements equal to n_shots. (sum(n_associated_params) = number of extended params)
    If n_shots is a list, then this list tell us the number of shots for each standard parameter. We convert this list to a list of
    number of shots for each extended parameter. Each standard parameter has a different number of associated extended parameters,
    `n_associated_params` helps us with this. Each element of `n_associated_params` is the number of associated extended parameters to each coefficient.
    And we know that each standard parameter has 2 associated coefficients (mixer_1q, mixer_2q, cost_1q, cost_2q).

    Parameters
    ----------
    n_associated_params : list
        List of integers, where each integer is the number of associated parameters in the extended parametrisation for each coefficient.
        The sum of all elements in this list is equal to the number of parameters in the extended parametrisation.
    n_params : int
        Number of parameters in the standard parametrisation.
    n_shots : int or list
        Number of shots to use for each parameter in the standard parametrisation.
        If an integer, then it is used for all the extended parameters.
        If a list, then it must be of length sum(n_associated_params).

    Returns
    -------
    n_shots_ext_list : list
        List of integers, where each integer is the number of shots to use for each parameter in the extended parametrisation.
    """

    # If n_shots is a list, then it must be of length n_params, else create a list of length n_params with all elements equal to n_shots
    if isinstance(n_shots, list):
        assert (
            len(n_shots) == n_params
        ), "n_shots must be a list of length equal to the number of parameters."

        # transform n_shots list (which has length n_params) into a list of the same length of n_associated_params
        n_shots = np.array(n_shots)
        n_shots = (
            n_shots.reshape(2, len(n_shots) // 2)
            .repeat(2, axis=0)
            .reshape(n_shots.size * 2)
        )  # repeat each element twice in the following way: if we have [1,2,3,4] we get [1,2,1,2,3,4,3,4]

        # create the list of n_shots for each parameter in the extended parametrisation.
        # For each parameter of each coefficient we have a number of shots (`n_shots` list),
        # we need to repeat this number of shots the number of associated extended parameters
        # that each coefficient has (`n_associated_params` list).
        n_shots_list = [
            shots for r, shots in zip(n_associated_params, n_shots) for _ in range(r)
        ]
    elif isinstance(n_shots, int) or n_shots is None:
        n_shots_list = [n_shots] * np.sum(n_associated_params)
    else:
        raise ValueError("n_shots must be either an integer or a list of integers.")

    return n_shots_list


def __gradient(args, backend_obj, params, logger, variance):
    """
    Returns a callable function that computes the gradient as `constant*(fun(args + vect_eta) - fun(args - vect_eta))`
    and its variance (if variance=True).
    Where fun is the function that we want to differentiate,
    vect_eta is a vector of length n_params, and constant is a
    constant that depends on the derivative method.

    Parameters
    ----------
    args : np.array
        List of arguments to pass to the function that we want to differentiate.
    backend_obj : QAOABaseBackend
        `QAOABaseBackend` object that contains information about the backend that
        is being used to perform the QAOA circuit
    params : QAOAVariationalBaseParams
        `QAOAVariationalBaseParams` object containing variational angles.
    logger: Logger
        Logger Class required to log information from the evaluations
        required for the jacobian/hessian computation.
    variance : bool
        If True, then the variance of the gradient is also computed.

    Returns
    -------
    out:
        Callable function that computes the gradient and its variance (if variance=True).
    """

    def fun_w_variance(vect_eta, constant, n_shots=None):
        """
        Computes the gradient and its variance as `constant*(fun(args + vect_eta) - fun(args - vect_eta))`.

        Parameters
        ----------
        vect_eta : np.array
            Vector of length n_params.
        constant : float
            Constant that depends on the derivative method.
        n_shots : int
            Number of shots to use when calling fun().

        Returns
        -------
        out:
            Gradient and its variance.
        """
        pass

    def fun(vect_eta, constant, n_shots=None):
        """
        Computes the gradient as `constant*(fun(args + vect_eta) - fun(args - vect_eta))`.

        Parameters
        ----------
        vect_eta : np.array
            Vector of length n_params.
        constant : float
            Constant that depends on the derivative method.
        n_shots : int
            Number of shots to use when calling fun().

        Returns
        -------
        out:
            Gradient.
        """
        fun = update_and_compute_expectation(backend_obj, params, logger)
        return (
            constant
            * (
                fun(args + vect_eta, n_shots=n_shots)
                - fun(args - vect_eta, n_shots=n_shots)
            ),
            0,
        )

    if variance:
        return fun_w_variance
    else:
        return fun


def grad_fd(backend_obj, params, gradient_options, logger, variance: bool = False):
    """
    Returns a callable function that calculates the gradient (and its variance if `variance=True`)
    with the finite difference method.

    PARAMETERS
    ----------
    backend_obj : `QAOABaseBackend`
        backend object that computes expectation values when executed.
    params : `QAOAVariationalBaseParams`
        parameters of the variational circuit.
    gradient_options : `dict`
        stepsize :
            Stepsize of finite difference.
    logger : `Logger`
        logger object to log the number of function evaluations.
    variance : `bool`
        If True, the variance of the gradient is also computed.
        If False, only the gradient is computed.

    RETURNS
    -------
    grad_fd_func: `Callable`
        Callable derivative function.
    """

    # Set default value of eta
    eta = gradient_options["stepsize"]

    def grad_fd_func(args, n_shots=None):
        # get the function to compute the gradient and its variance
        pass

    return grad_fd_func


def grad_ps(
    backend_obj,
    params,
    params_ext,
    gradient_options,
    logger,
    stochastic: bool = False,
    variance: bool = False,
):
    """
    If `stochastic=False` returns a callable function that calculates the gradient
    (and its variance if `variance=True`) with the parameter shift method.
    If `stochastic=True` returns a callable function that approximates the gradient
    (and its variance if `variance=True`) with the stochastic parameter shift method,
    which samples (n_beta_single, n_beta_pair, n_gamma_single, n_gamma_pair) gates at
    each layer instead of all gates. See "Algorithm 4" of https://arxiv.org/pdf/1910.01155.pdf.
    By convention, (n_beta_single, n_beta_pair, n_gamma_single, n_gamma_pair) = (-1, -1, -1, -1)
    will sample all gates (which is then equivalent to the full parameter shift rule).

    PARAMETERS
    ----------
    backend_obj : `QAOABaseBackend`
        backend object that computes expectation values when executed.
    params : `QAOAVariationalStandardParams`
        variational parameters object, standard parametrisation.
    params_ext : `QAOAVariationalExtendedParams`
        variational parameters object, extended parametrisation.
    gradient_options :
        * 'n_beta_single': Number of single-qubit mixer gates to sample for the stochastic parameter shift.
        * 'n_beta_pair': Number of two-qubit mixer gates to sample for the stochastic parameter shift.
        * 'n_gamma_single': Number of single-qubit cost gates to sample for the stochastic parameter shift.
        * 'n_gamma_pair': Number of two-qubit cost gates to sample for the stochastic parameter shift.
    logger : `Logger`
        logger object to log the number of function evaluations.
    variance : `bool`
        If True, the variance of the gradient is also computed.
        If False, only the gradient is computed.

    RETURNS
    -------
    grad_ps_func:
        Callable derivative function.
    """
    # TODO : handle Fourier parametrisation

    # list of list of the coefficients (mixer_1q, mixer_2q, cost_1q, cost_2q)
    params_coeffs = [
        params.mixer_1q_coeffs,
        params.mixer_2q_coeffs,
        params.cost_1q_coeffs,
        params.cost_2q_coeffs,
    ]
    # list of coefficients for all the extended parameters
    coeffs_list = [
        x for coeffs in params_coeffs for x in coeffs for _ in range(params.p)
    ]

    # create a list of how many extended parameters are associated with each coefficient
    n_associated_params = np.repeat([len(x) for x in params_coeffs], params.p)
    # with the `n_associated_params` list, add a 0 in the first position and
    # sum the list cumulatively (so that this list indicate which gate is associated with which coefficient)
    l = np.insert(
        np.cumsum(n_associated_params), 0, 0
    )  # the i-th coefficient is associated with extended parameters with indices in range [l[i], l[i+1]]

    def grad_ps_func(args, n_shots=None):
        # Convert standard to extended parameters before applying parameter shift
        pass

    def __sample_params():
        """
        Generator that returns a list with True or False for each extended parameter,
        if False the parameter is not sampled, meaning that the gradient is not computed for that parameter.
        For parameter shift method (not stochastic), all parameters are sampled.
        For stochastic parameter shift method, the parameters are sampled according
        to the number given by the user for each parameter.
        """

        if stochastic:
            # if stochastic is True, we sample the parameters according to the number given by the
            # user for each parameter, this information is in the `gradient_options` dictionary.
            # list of the names of the parameters and list of the number of gates for each parameter
            names_params = [
                "n_beta_single",
                "n_beta_pair",
                "n_gamma_single",
                "n_gamma_pair",
            ]
            n_sample = [gradient_options[x] for x in names_params]

            # check if the number of gates to sample is valid and if it is -1
            # then set it to the number of gates in the full parameter shift rule
            for i, x in enumerate(n_sample):
                y = len(params_coeffs[i])
                assert (
                    -1 <= x <= y
                ), f"Invalid jac_options['{names_params[i]}'], it must be between -1 and {y}, but {x} is passed."
                if x == -1:
                    n_sample[i] = y

            # create a list of how many gates are associated with each coefficient
            n_sample = np.repeat(n_sample, params.p)

            # sample the parameters according to the number of gates to sample (this information is in n_sample)
            sampled_list = np.array([])
            for i, n in enumerate(n_sample):
                # randomly choose n parameters to sample in the i-th group of standard parameters
                sampled_indices = np.random.choice(range(l[i], l[i + 1]), n, False)
                # create a list of booleans, where True means that the parameter is sampled
                sampled_list = np.append(
                    sampled_list,
                    np.array([i in sampled_indices for i in range(l[i], l[i + 1])]),
                )
        else:
            # if stochastic is False, sample all the parameters (there is one parameter for each coefficient)
            sampled_list = np.ones(len(coeffs_list), dtype=bool)

        return sampled_list

    return grad_ps_func


def grad_spsa(backend_obj, params, gradient_options, logger, variance: bool = False):
    """
    Returns a callable function that calculates the gradient approxmiation with the
    Simultaneous Perturbation Stochastic Approximation (SPSA) method.

    PARAMETERS
    ----------
    backend_obj : `QAOABaseBackend`
        backend object that computes expectation values when executed.
    params : `QAOAVariationalBaseParams`
        variational parameters object.
    gradient_options : `dict`
        gradient_stepsize :
            stepsize of stochastic shift.
    logger : `Logger`
        logger object to log the number of function evaluations.

    RETURNS
    -------
    grad_spsa_func: `Callable`
        Callable derivative function.

    """
    eta = gradient_options["stepsize"]

    def grad_spsa_func(args, n_shots=None):
        # if variance is True, add the number of shots per argument to the logger
        pass

    return grad_spsa_func


def hessian_fd(backend_obj, params, hessian_options, logger):
    """
    Returns a callable function that calculates the hessian with the finite difference method.

    PARAMETERS
    ----------
    backend_obj : `QAOABaseBackend`
        backend object that computes expectation values when executed.
    params : `QAOAVariationalBaseParams`
        variational parameters object.
    hessian_options :
        hessian_stepsize :
            stepsize of finite difference.
    logger : `Logger`
        logger object to log the number of function evaluations.

    RETURNS
    -------
    hessian_fd_func:
        Callable derivative function.

    """

    eta = hessian_options["stepsize"]
    fun = update_and_compute_expectation(backend_obj, params, logger)

    def hessian_fd_func(args):
        pass

    return hessian_fd_func
