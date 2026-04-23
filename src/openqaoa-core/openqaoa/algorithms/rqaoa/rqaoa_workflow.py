import time
import numpy as np
from typing import Optional, Callable

from .rqaoa_workflow_properties import RqaoaParameters
from ..baseworkflow import Workflow, check_compiled
from ..qaoa import QAOA
from ..workflow_properties import CircuitProperties
from ...backends.devices_core import DeviceLocal, DeviceBase
from ...problems import QUBO
from ...utilities import (
    ground_state_hamiltonian,
    exp_val_hamiltonian_termwise,
    generate_timestamp,
    get_mixer_hamiltonian,
)
from ...qaoa_components import (
    Hamiltonian,
    QAOADescriptor,
    create_qaoa_variational_params,
)
from ...backends.qaoa_analytical_sim import QAOABackendAnalyticalSimulator
from . import rqaoa_utils
from .rqaoa_result import RQAOAResult
from ...backends.wrapper import SPAMTwirlingWrapper
from ...optimizers.qaoa_optimizer import get_optimizer
from ...backends.qaoa_backend import get_qaoa_backend


class RQAOA(Workflow):
    """
    A class implementing a RQAOA workflow end to end.

    It's basic usage consists of
    1. Initialization
    2. Compilation
    3. Optimization

    .. note::
        The attributes of the RQAOA class should be initialized using the set methods of QAOA.
        For example, to set the qaoa circuit's depth to 10 you should run `set_circuit_properties(p=10)`

    Attributes
    ----------
    device: `DeviceBase`
        Device to be used by the optimizer
    backend_properties: `BackendProperties`
        The backend properties of the RQAOA workflow. These properties will be used to
        run QAOA at each RQAOA step. Use to set the backend properties such as the
        number of shots and the cvar values. For a complete list of its parameters and
        usage please see the method set_backend_properties
    classical_optimizer: `ClassicalOptimizer`
        The classical optimiser properties of the RQAOA workflow.
        Use to set the classical optimiser needed for the classical optimisation part of the QAOA routine.
        For a complete list of its parameters and usage please see the method set_classical_optimizer
    local_simulators: `list[str]`
        A list containing the available local simulators
    cloud_provider: `list[str]`
        A list containing the available cloud providers
    compiled: `Bool`
        A boolean flag to check whether the optimizer object has been correctly compiled at least once
    circuit_properties: `CircuitProperties`
        The circuit properties of the RQAOA workflow. These properties will be used to run QAOA at each RQAOA step.
        Use to set depth `p`, choice of parametrisation, parameter initialisation strategies, mixer hamiltonians.
        For a complete list of its parameters and usage please see the method set_circuit_properties
    rqaoa_parameters: `RqaoaParameters`
        Set of parameters containing all the relevant information for the recursive procedure of RQAOA.
    results: `RQAOAResult`
        The results of the RQAOA optimization.
        Dictionary containing all the information about the RQAOA run: the
        solution states and energies (key: 'solution'), the output of the classical
        solver (key: 'classical_output'), the elimination rules for each step
        (key: 'elimination_rules'), the number of eliminations at each step (key: 'schedule'),
        total number of steps (key: 'number_steps'), the intermediate QUBO problems and the
        intermediate QAOA objects that have been optimized in each RQAOA step (key: 'intermediate_problems').
        This object (`RQAOAResult`) is a dictionary with some custom methods as
        RQAOAResult.get_hamiltonian_step(i) which get the hamiltonian of reduced problem of the i-th step.
        To see the full list of methods please see the RQAOAResult class.

    Examples
    --------
    Examples should be written in doctest format, and should illustrate how
    to use the function.

    >>> r = RQAOA()
    >>> r.compile(QUBO)
    >>> r.optimize()

    Where `QUBO` is a an instance of `openqaoa.problems.problem.QUBO`

    If you want to use non-default parameters:

    Standard/custom (default) type:

    >>> r = RQAOA()
    >>> r.set_circuit_properties(
            p=10,
            param_type='extended',
            init_type='ramp',
            mixer_hamiltonian='x'
        )
    >>> r.set_device_properties(
            device_location='qcs',
            device_name='Aspen-11',
            cloud_credentials={
                'name' : "Aspen11",
                'as_qvm':True,
                'execution_timeout' : 10,
                'compiler_timeout':10
            }
        )
    >>> r.set_backend_properties(n_shots=200, cvar_alpha=1)
    >>> r.set_classical_optimizer(method='nelder-mead', maxiter=2)
    >>> r.set_rqaoa_parameters(n_cutoff = 5, steps=[1,2,3,4,5])
    >>> r.compile(qubo_problem)
    >>> r.optimize()

    Ada-RQAOA:

    >>> r_adaptive = RQAOA()
    >>> r.set_circuit_properties(
            p=10,
            param_type='extended',
            init_type='ramp',
            mixer_hamiltonian='x'
        )
    >>> r.set_device_properties(
            device_location='qcs',
            device_name='Aspen-11',
            cloud_credentials={
                'name' : "Aspen11",
                'as_qvm':True,
                'execution_timeout' : 10,
                'compiler_timeout':10
            }
        )
    >>> r_adaptive.set_backend_properties(n_shots=200, cvar_alpha=1)
    >>> r_adaptive.set_classical_optimizer(method='nelder-mead', maxiter=2)
    >>> r_adaptive.set_rqaoa_parameters(rqaoa_type = 'adaptive', n_cutoff = 5, n_max=5)
    >>> r_adaptive.compile(qubo_problem)
    >>> r_adaptive.optimize()
    """

    results_class = RQAOAResult

    def __init__(self, device: DeviceBase = DeviceLocal("vectorized")):
        """
        Initialize the RQAOA class.

        Parameters
        ----------
            device: `DeviceBase`
                Device to be used by the optimizer. Default is using the local 'vectorized' simulator.
        """
        super().__init__(device)  # use the parent class to initialize
        self.circuit_properties = CircuitProperties()
        self.rqaoa_parameters = RqaoaParameters()

        # change algorithm name to rqaoa
        self.header["algorithm"] = "rqaoa"

    @check_compiled
    def set_circuit_properties(self, **kwargs):
        """
        Specify the circuit properties to construct the QAOA circuits

        Parameters
        ----------
            qubit_register: `list`
                Select the desired qubits to run the QAOA program. Meant to be used as a qubit
                selector for qubits on a QPU. Defaults to a list from 0 to n-1 (n = number of qubits)
            p: `int`
                Depth `p` of the QAOA circuit
            q: `int`
                Analogue of `p` of the QAOA circuit in the Fourier parameterisation
            param_type: `str`
                Choose the QAOA circuit parameterisation. Currently supported parameterisations include:
                `'standard'`: Standard QAOA parameterisation
                `'standard_w_bias'`: Standard QAOA parameterisation with a separate parameter
                for single-qubit terms.
                `'extended'`: Individual parameter for each qubit and each term in the Hamiltonian.
                `'fourier'`: Fourier circuit parameterisation
                `'fourier_extended'`: Fourier circuit parameterisation with individual parameter
                for each qubit and term in Hamiltonian.
                `'fourier_w_bias'`: Fourier circuit parameterisation with a separate parameter
                for single-qubit terms
            init_type: `str`
                Initialisation strategy for the QAOA circuit parameters. Allowed init_types:
                `'rand'`: Randomly initialise circuit parameters
                `'ramp'`: Linear ramp from Hamiltonian initialisation of circuit parameters
                (inspired from Quantum Annealing)
                `'custom'`: User specified initial circuit parameters
            mixer_hamiltonian: `str`
                Parameterisation of the mixer hamiltonian:
                `'x'`: Randomly initialise circuit parameters
                `'xy'`: Linear ramp from Hamiltonian initialisation of circuit
            mixer_qubit_connectivity: `[Union[List[list],List[tuple], str]]`
                The connectivity of the qubits in the mixer Hamiltonian. Use only if `mixer_hamiltonian = xy`.
                The user can specify the connectivity as a list of lists, a list of tuples,
                or a string chosen from ['full', 'chain', 'star'].
            mixer_coeffs: `list`
                The coefficients of the mixer Hamiltonian. By default all set to -1
            annealing_time: `float`
                Total time to run the QAOA program in the Annealing parameterisation (digitised annealing)
            linear_ramp_time: `float`
                The slope(rate) of linear ramp initialisation of QAOA parameters.
            variational_params_dict: `dict`
                Dictionary object specifying the initial value of each circuit parameter for
                the chosen parameterisation, if the `init_type` is selected as `'custom'`.
                For example, for standard params set {'betas': [0.1, 0.2, 0.3], 'gammas': [0.1, 0.2, 0.3]}
        """
        pass

    @check_compiled
    def set_rqaoa_parameters(self, **kwargs):
        """
        Specify the parameters to run a desired RQAOA program.

        Parameters
        ----------
        rqaoa_type: `int`
            String specifying the RQAOA scheme under which eliminations are computed. The two methods are 'custom' and
            'adaptive'. Defaults to 'custom'.
        n_max: `int`
            Maximum number of eliminations allowed at each step when using the adaptive method.
        steps: `Union[list,int]`
            Elimination schedule for the RQAOA algorithm. If an integer is passed, it sets the number of spins eliminated
            at each step. If a list is passed, the algorithm will follow the list to select how many spins to eliminate
            at each step. Note that the list needs enough elements to specify eliminations from the initial number of qubits
            up to the cutoff value. If the list contains more, the algorithm will follow instructions until the cutoff value
            is reached.
        n_cutoff: `int`
            Cutoff value at which the RQAOA algorithm obtains the solution classically.
        original_hamiltonian: `Hamiltonian`
            Hamiltonian encoding the original problem fed into the RQAOA algorithm.
        counter: `int`
            Variable to count the step in the schedule. If counter = 3 the next step is schedule[3].
            Default is 0, but can be changed to start in the position of the schedule that one wants.
        """
        pass

    def compile(self, problem: QUBO = None, verbose: bool = False):
        """
        Create a QAOA object and initialize it with the circuit properties, device, classical optimizer and
        backend properties specified by the user.
        This QAOA object will be used to run QAOA changing the problem to sove at each RQAOA step.
        Here, the QAOA is compiled passing the problem statement, so to check that the compliation of
        QAOA is correct. See the QAOA class.

        .. note::
            Compilation is necessary because it is the moment where the problem statement and
            the QAOA instructions are used to build the actual QAOA circuit.

        Parameters
        ----------
        problem: `Problem`
            QUBO problem to be solved by RQAOA
        verbose: bool
            !NotYetImplemented! Set true to have a summary of QAOA first step to displayed after compilation
        """
        pass

    def optimize(
        self, dump: bool = False, dump_options: dict = {}, verbose: bool = False
    ):
        """
        Performs optimization using RQAOA with the `custom` method or the `adaptive` method.
        The elimination RQAOA loop will occur until the number of qubits is equal to the number of qubits specified in `n_cutoff`.
        In each loop, the QAOA will be run, then the eliminations will be computed, a new problem will be redefined
        and the QAOA will be recompiled with the new problem.
        Once the loop is complete, the final problem will be solved classically and the final solution will be reconstructed.
        Results will be stored in the `results` attribute.

        Parameters
        ----------
        dump: `bool`
            If true, the object will be dumped to a file. And at the end of each step,
            the qaoa object will be dumped to a file.
            Default is False.
        dump_options: `dict`
            Dictionary containing the options for the dump. To see the options,
            see the `dump` method of the `QAOA` or `RQAOA` class.
            Default is empty.
        verbose: `bool`
            TODO
        """
        pass

    def __exp_val_hamiltonian_termwise(self, q: QAOA):
        """
        Private method to call the exp_val_hamiltonian_termwise function taking the data from
        the QAOA object _q.
        It eturns what the exp_val_hamiltonian_termwise function returns.
        """
        pass

    def __n_step(self, n_qubits, n_cutoff, counter):
        """
        Private method that returns the n_max value in case of adaptive or the number of eliminations according
        to the schedule and the counter in case of custom method.
        """
        pass

    def _serializable_dict(
        self, complex_to_string: bool = False, intermediate_measurements: bool = True
    ):
        """
        Returns all values and attributes of the object that we want to
        return in `asdict` and `dump(s)` methods in a dictionary.

        Parameters
        ----------
        complex_to_string: bool
            If True, complex numbers are converted to strings.
            If False, complex numbers are converted to lists of real and imaginary parts.

        Returns
        -------
        serializable_dict: dict
            Dictionary containing all the values and attributes of the object
            that we want to return in `asdict` and `dump(s)` methods.
        intermediate_measurements: bool
            If True, intermediate measurements are included in the dump. If False,
            intermediate measurements are not included in the dump.
            Default is True.
        """
        pass


class WrappedQAOA(QAOA):
    """
    A class implementing the QAOA object to use in RQAOA, here check_connection() is used outside of the QAOA
    compilation to make sure it's only used once.

    Args:
        QAOA (_type_): _description_
    """

    def __init__(self, device=DeviceLocal("vectorized")):
        super().__init__(device)

    def compile(
        self,
        problem: QUBO = None,
        verbose: bool = False,
        routing_function: Optional[Callable] = None,
    ):
        """
        Override of QAOA.compile(). Initialise the trainable parameters for QAOA according to the specified
        strategies and by passing the problem statement. The device.compile() is called in RQAOA.compile() only.

        .. note::
            Compilation is necessary because it is the moment where the problem statement and
            the QAOA instructions are used to build the actual QAOA circuit.

        .. tip::
            Set Verbose to false if you are running batch computations!

        Parameters
        ----------
        problem: `Problem`
            QUBO problem to be solved by QAOA
        verbose: bool
            Set True to have a summary of QAOA to displayed after compilation
        """
        pass
