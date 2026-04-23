from typing import List
from copy import deepcopy

from .gatemap import RotationGateMapFactory, GateMap
from .gatemaplabel import GateMapType
from .operators import Hamiltonian


class HamiltonianMapper(object):
    def generate_gate_maps(
        hamil_obj: Hamiltonian, gatemap_type: GateMapType
    ) -> List[GateMap]:
        """
        This method gets the rotation gates based on the input Hamiltonian into the Mapper

        Parameters
        ----------
        hamil_obj : `Hamiltonian`
            The Hamiltonian object to construct the gates from
        input_label : `GateMapType`
            Input label defining the type of gate

        Returns
        -------
        `list[GateMap]`
            List of RotationGateMap objects defining part of the circuit
        """
        pass

    def repeat_gate_maps(
        gatemap_list: List[GateMap], n_layers: int
    ) -> List[List[GateMap]]:
        """
        Repeat the gates for n_layers based on the input gatelist

        Parameters
        ----------
        gatemap_list : `List[GateMap]`
            Repeat the gates from the gatemap_list
        n_layers: `int`
            The number of times the layer of gates have to be repeated.
        """
        pass
