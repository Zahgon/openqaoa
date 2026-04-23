from abc import ABC, abstractmethod
import numpy as np
from typing import List, Tuple, Union
from copy import deepcopy

from .operators import Hamiltonian
from .gates import *
from .rotationangle import RotationAngle
from .gatemaplabel import GateMapLabel, GateMapType


class GateMap(ABC):
    def __init__(self, qubit_1: int):
        self.qubit_1 = qubit_1
        self.gate_label = None

    def decomposition(self, decomposition_type: str) -> List[Tuple]:
        try:
            return getattr(self, "_decomposition_" + decomposition_type)
        except Exception as e:
            print(e, "\nReturning default decomposition.")
            return getattr(self, "_decomposition_standard")

    @property
    @abstractmethod
    def _decomposition_standard(self) -> List[Tuple]:
        pass


class SWAPGateMap(GateMap):
    def __init__(self, qubit_1: int, qubit_2: int):
        super().__init__(qubit_1)
        self.qubit_2 = qubit_2
        self.gate_label = GateMapLabel(n_qubits=2, gatemap_type=GateMapType.FIXED)

    @property
    def _decomposition_standard(self) -> List[Tuple]:
        pass

    @property
    def _decomposition_standard2(self) -> List[Tuple]:
        pass


class RotationGateMap(GateMap):
    def __init__(self, qubit_1: int):
        super().__init__(qubit_1)
        self.angle_value = None
        self.gate_label = GateMapLabel(n_qubits=1)

    @property
    def _decomposition_trivial(self) -> List[Tuple]:
        pass


class RYGateMap(RotationGateMap):
    @property
    def _decomposition_standard(self) -> List[Tuple]:
        pass


class RXGateMap(RotationGateMap):
    @property
    def _decomposition_standard(self) -> List[Tuple]:
        pass


class RZGateMap(RotationGateMap):
    @property
    def _decomposition_standard(self) -> List[Tuple]:
        pass


class TwoQubitRotationGateMap(RotationGateMap):
    def __init__(self, qubit_1: int, qubit_2: int):
        super().__init__(qubit_1)
        self.qubit_2 = qubit_2
        self.gate_label = GateMapLabel(n_qubits=2)

    @property
    def _decomposition_trivial(self) -> List[Tuple]:
        pass


class RXXGateMap(TwoQubitRotationGateMap):
    @property
    def _decomposition_standard(self) -> List[Tuple]:
        pass


class RXYGateMap(TwoQubitRotationGateMap):
    @property
    def _decomposition_standard(self) -> List[Tuple]:
        raise NotImplementedError()


class RYYGateMap(TwoQubitRotationGateMap):
    @property
    def _decomposition_standard(self) -> List[Tuple]:
        pass


class RZXGateMap(TwoQubitRotationGateMap):
    @property
    def _decomposition_standard(self) -> List[Tuple]:
        pass


class RZZGateMap(TwoQubitRotationGateMap):
    @property
    def _decomposition_standard(self) -> List[Tuple]:
        pass

    @property
    def _decomposition_standard2(self) -> List[Tuple]:
        pass


class RYZGateMap(TwoQubitRotationGateMap):
    @property
    def _decomposition_standard(self) -> List[Tuple]:
        raise NotImplementedError()


class RiSWAPGateMap(TwoQubitRotationGateMap):
    """
    Parameterised-iSWAP gate
    """

    @property
    def _decomposition_standard(self) -> List[Tuple]:
        pass

    @property
    def _decomposition_standard2(self) -> List[Tuple]:
        pass


class RotationGateMapFactory(object):
    PAULI_OPERATORS = ["X", "Y", "Z", "XX", "ZX", "ZZ", "XY", "YY", "YZ"]
    GATE_GENERATOR_GATEMAP_MAPPER = {
        term: eval(f"R{term}GateMap") for term in PAULI_OPERATORS
    }

    def rotationgatemap_list_from_hamiltonian(
        hamil_obj: Hamiltonian, gatemap_type: GateMapType = None
    ) -> List[RotationGateMap]:
        """
        Constructs a list of Rotation GateMaps from the input Hamiltonian Object.

        Parameters
        ----------
        hamil_obj: Hamiltonian
            Hamiltonian object to construct the circuit from
        gatemap_type: GateMapType
            Gatemap type constructed
        """
        pass

    def gatemaps_layer_relabel(
        gatemap_list: List[GateMap], new_layer_number: int
    ) -> List[RotationGateMap]:
        """
        Reconstruct a new gatemap list from a list of RotationGateMap Objects with the input
        layer number in the gate_label attribute.

        Parameters
        ----------
        gatemap_list: `List[RotationGateMap]
            The list of GateMap objects whose labels need to be udpated
        """
        pass
