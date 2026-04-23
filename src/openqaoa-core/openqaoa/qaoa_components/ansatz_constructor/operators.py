"""
Construct Pauli operators and Hamiltonians.
"""
from collections import Counter
from typing import List, Union, Tuple
from sympy import Symbol
import numpy as np
from scipy.sparse import kron as sparse_kron
from functools import reduce
from scipy.sparse import csr_matrix

Identity = np.array(([1, 0], [0, 1]), dtype=complex)
PauliX = np.array(([0, 1], [1, 0]), dtype=complex)
PauliY = np.array(([0, -1j], [1j, 0]), dtype=complex)
PauliZ = np.array(([1, 0], [0, -1]), dtype=complex)

PAULIS_SET = set("XYZI")

PAULI_MULT_RULES = {
    "XX": "I",
    "YY": "I",
    "ZZ": "I",
    "XY": "Z",
    "YX": "Z",
    "XZ": "Y",
    "ZX": "Y",
    "YZ": "X",
    "ZY": "X",
}
PAULI_MULT_RULES.update({f"I{op}": op for op in PAULIS_SET})
PAULI_MULT_RULES.update({f"{op}I": op for op in PAULIS_SET})

PAULI_MAPPERS = {
    "X": PauliX,
    "Y": PauliY,
    "Z": PauliZ,
    "I": Identity,
    "iX": 1j * PauliX,
    "iY": 1j * PauliY,
    "iZ": 1j * PauliZ,
    "-iX": -1j * PauliX,
    "-iY": -1j * PauliY,
    "-iZ": -1j * PauliZ,
}

PAULI_PHASE_MAPPERS = {
    "XX": 1,
    "YY": 1,
    "ZZ": 1,
    "XY": 1j,
    "ZX": 1j,
    "YZ": 1j,
    "ZY": -1j,
    "XZ": -1j,
    "YX": -1j,
    "X": 1,
    "Y": 1,
    "Z": 1,
    "I": 1,
}
PAULI_PHASE_MAPPERS.update({f"I{op}": 1 for op in PAULIS_SET})
PAULI_PHASE_MAPPERS.update({f"{op}I": 1 for op in PAULIS_SET})


class PauliOp:
    """
    Pauli operator class to handle Pauli operators.

    Attributes
    ----------
    qubit_indices: `Tuple[int]`
        Indices of each spin in the Pauli operators.

    pauli_str: `str`
        Names of each Pauli opeator acting on each spin.

    phase: `complex`
        Overall complex phase of the Pauli operators.

    is_trivial

    matrix
    """

    def __init__(self, pauli_str: str, qubit_indices: Tuple[int]):
        """
        Initialize the Pauli Operator object.

        Parameters
        ----------
        pauli_str: `str`
                The Pauli operator basis string.
        qubit_indices: `Tuple[int]`
                The qubits on which the Pauli operates.

        Attributes
        ----------
        pauli_str: `str`
                The Pauli operator basis string.
        qubit_indices: `Tuple[int]`
                The qubits on which the Pauli operates.
        phase: `complex`
                The phase of the Pauli operator.
        """
        # Ensure number of indices matches number of declared operator names
        assert len(pauli_str) == len(
            qubit_indices
        ), "Each Pauli operator must have a unique qubit index"

        # Simplify Pauli string if multiple operators act on the same qubit
        pauli_str, qubit_indices, phase = self._simplify(pauli_str, qubit_indices)

        # Sort indices and strings
        self.qubit_indices, self.pauli_str = self._sort_pauli_op(
            qubit_indices, pauli_str
        )

        # Store phase accumulated from simplification
        self.phase = phase

    def __hash__(self) -> int:
        return hash((self.qubit_indices, self.pauli_str, self.phase))

    @staticmethod
    def _sort_pauli_op(qubit_indices: Tuple[int], pauli_str: str):
        """
        Sort the Pauli Operator in increasing order of qubit indices.

        Parameters
        ----------
        qubit_indices: `Tuple[int]`
                The qubit indices of the Pauli Operator.
        pauli_str: `str`
                The Pauli Operator basis string.

        Returns
        -------
        sorted_qubit_indices: `Tuple[int]`
                The sorted qubit indices in increasing order.
        sorted_pauli_str: `str`
                The sorted Pauli Operator basis string.

        Examples
        --------
        >>> PauliOp('YZX',(3,1,2)) -> PauliOp('ZXY',(1,2,3)) with appropriate phase.
        """
        pass

    @staticmethod
    def _simplify(pauli_str: str, qubit_indices: Tuple[int]):
        """
        Simplify the definition of Pauli Operator.

        Parameters
        ----------
        qubit_indices: `Tuple[int]`
                The qubit indices of the Pauli Operator.
        pauli_str: `str`
                The Pauli Operator basis string.

        Returns
        -------
        new_pauli_str: `str`
                The updated Pauli Operator basis string.
        new_qubit_indices: `Tuple[int]`
                The updated qubit indices in increasing order.

        Examples
        --------
        PauliOp('XZX',(3,2,2)) -> PauliOp('XY',(3,2)) with appropriate phase.
        """
        pass

    @property
    def _is_trivial(self) -> bool:
        """
        Returns `True` if the PauliOp only contains identity terms `'I'`.
        """
        pass

    @property
    def matrix(self):
        """
        Matrix representation of the Pauli Operator.
        """
        pass

    def __len__(self):
        """
        Length of the Pauli term.
        """
        return len(self.qubit_indices)

    def __eq__(self, other_pauli_op):
        """
        Check whether two pauli_operators are equivalent, by comparing qubit indices and pauli strings.
        """
        tuple_1 = (self.qubit_indices, self.pauli_str, self.phase)
        tuple_2 = (
            other_pauli_op.qubit_indices,
            other_pauli_op.pauli_str,
            other_pauli_op.phase,
        )
        return tuple_1 == tuple_2

    def __copy__(self):
        """
        Create a new `PauliOp` by copying the current one.
        """
        copied_pauli_op = self.__class__.__new__(self.__class__)
        for attribute, value in vars(self).items():
            setattr(copied_pauli_op, attribute, value)
        return copied_pauli_op

    def __str__(self):
        """
        String representation of the Pauli Operator.
        """
        term_str = "".join(
            pauli_base + "_" + str({index})
            for pauli_base, index in zip(self.pauli_str, self.qubit_indices)
        )
        return term_str

    def __repr__(self):
        """
        String representation of the Pauli Operator object.
        """
        term_repr = f"PauliOp({self.pauli_str},{self.qubit_indices})"
        return term_repr

    def __mul__(self, other_pauli_op):
        """
        Multiply two Pauli Operators.

        Parameters
        ----------
        other_pauli_op: `PauliOp`
                The other Pauli Operator to be multiplied.

        Return
        ------
        new_pauli_op: `PauliOp`
                The resulting Pauli Operator after the multiplication.
        """
        assert isinstance(other_pauli_op, PauliOp), "Please specify a Pauli Operator"

        copied_current_pauli_op = self.__copy__()
        copied_current_pauli_op.__matmul__(other_pauli_op)

        return copied_current_pauli_op

    def __matmul__(self, other_pauli_op):
        """
        In-place Multiplication of Pauli Operators. Contract `other_pauli_op` into `self`.

        Parameters
        ----------
        other_pauli_op: `PauliOp`
                The Pauli Operator object to be multiplied.
        """
        assert isinstance(other_pauli_op, PauliOp), "Please specify a Pauli Operator"

        # Combined number of qubits
        n_qubits = max(max(self.qubit_indices), max(other_pauli_op.qubit_indices)) + 1

        self_pauli_str_list = list(self.pauli_str)
        other_pauli_str_list = list(other_pauli_op.pauli_str)

        # Fill pauli strings with identity operators for Pauli objects
        # for the number of strings to match the combined number of qubits
        for i in range(n_qubits):
            if i not in self.qubit_indices:
                self_pauli_str_list.insert(i, "I")
            if i not in other_pauli_op.qubit_indices:
                other_pauli_str_list.insert(i, "I")

        new_full_operator = ""
        new_phase = 1

        # Perform multiplication
        for idx in range(n_qubits):
            pauli_composition = self_pauli_str_list[idx] + other_pauli_str_list[idx]
            mult_phase = PAULI_PHASE_MAPPERS[pauli_composition]
            mult_pauli = PAULI_MULT_RULES[pauli_composition]

            new_full_operator += mult_pauli
            new_phase *= mult_phase

        self.qubit_indices = tuple(
            [idx for idx in range(n_qubits) if new_full_operator[idx] != "I"]
        )
        self.pauli_str = new_full_operator.replace("I", "")
        self.phase = new_phase

        return self

    @classmethod
    def X(cls, qubit_idx):
        """
        Pauli X operator.
        """
        return cls("X", (qubit_idx,))

    @classmethod
    def Y(cls, qubit_idx):
        """
        Pauli Y operator.
        """
        return cls("Y", (qubit_idx,))

    @classmethod
    def Z(cls, qubit_idx):
        """
        Pauli Z operator.
        """
        pass

    @classmethod
    def I(cls, qubit_idx):
        """
        Pauli identity operator.
        """
        pass


class Hamiltonian:
    """
    General Hamiltonian class.

    Attributes
    ----------
    n_qubits: `int`
    terms: `List[PauliOp]`
    coeffs: `List[complex,float,int]`
    constant: `float`
    qubits_pairs: `List[PauliOp]`
    qubits_singles: `List[PauliOp]`
    single_qubit_coeffs: `List[float]`
    pair_qubit_coeffs: `List[float]`
    qureg
    expression
    hamiltonian_squared
    """

    def __init__(
        self,
        pauli_terms: List[PauliOp],
        coeffs: List[Union[complex, int, float]],
        constant: float,
        divide_into_singles_and_pairs: bool = True,
    ):
        """
        Parameters
        ----------
        pauli_terms: `List[PauliOp]`
            Set of terms in the Hamiltonian as PauliOp objects.
        coeffs: `List[Union[complex,float,int]]`
            Multiplicative coefficients for each Pauli term in the Hamiltonian.
        constant: `float`
            Constant term in the Hamiltonian.
        divide_into_singles_and_pairs: `bool`, optional
                Whether to divide the Hamiltonian into singles and pairs
        """
        assert len(pauli_terms) == len(
            coeffs
        ), "Number of Pauli terms in Hamiltonian should be same as number of coefficients"

        physical_qureg = []

        # Extract physical regiser from qubit indices
        for pauli_term in pauli_terms:
            if isinstance(pauli_term, PauliOp):
                physical_qureg.extend(pauli_term.qubit_indices)
            else:
                raise TypeError(
                    f"Pauli terms should be of type PauliOp and not {type(pauli_term)}"
                )
        physical_qureg = list(set(physical_qureg))

        # Number of qubits
        self.n_qubits = len(physical_qureg)

        # Extract qubit map if necessary
        need_remapping = False
        if physical_qureg != self.qureg:
            print(
                f"Qubits in the specified Hamiltonian are remapped to {self.qureg}."
                "Please specify the physical quantum register as a qubit layout argument in the backend"
            )
            need_remapping = True
            qubit_mapper = dict(zip(physical_qureg, self.qureg))

        self.terms = []
        self.coeffs = []
        self.constant = constant

        for term, coeff in zip(pauli_terms, coeffs):
            # Identity terms are added to the constant
            if term._is_trivial:
                self.constant += coeff

            # Remap terms if required
            else:
                if need_remapping:
                    new_indices = tuple(qubit_mapper[i] for i in term.qubit_indices)
                    pauli_str = term.pauli_str
                    self.terms.append(PauliOp(pauli_str, new_indices))
                else:
                    self.terms.append(term)

                # Update the coefficients with phase from Pauli Operators
                self.coeffs.append(coeff * term.phase)
                # after absorbing the phase in coeff, set the phase in term to 1
                term.phase = 1

        if divide_into_singles_and_pairs:
            self._divide_into_singles_pairs()

    @property
    def qureg(self):
        """
        List of qubits from 0 to n-1 in Hamiltonian.
        """
        pass

    def _divide_into_singles_pairs(self):
        """
        Extract terms and coefficients for linear and quadratic terms in the Hamiltonian.
        """
        pass

    def __str__(self):
        """
        Return a string representation of the Hamiltonian.
        """
        hamil_str = ""
        for coeff, term in zip(self.coeffs, self.terms):
            hamil_str += str(np.round(coeff, 3)) + "*" + term.__str__() + " + "
        hamil_str += str(self.constant)
        return hamil_str

    def __len__(self):
        """
        Return the number of terms in the Hamiltonian.
        """
        return len(self.terms)

    @property
    def expression(self):
        """
        Generates a symbolic expression for the Hamiltonian.

        Returns
        -------
        hamiltonian_expression: `sympy.Symbol`
            Symbolic expression for the Hamiltonian.
        """
        pass

    # A function that outputs a dictionary of the Hamiltonian terms and coefficients
    def hamiltonian_dict(self, classical: bool = True):
        """
        Generates a dictionary of the Hamiltonian terms and coefficients.

        Parameters
        ----------
        classical: `bool`, optional
            If true, returns a dictionary containing only qubit indices as terms
            else returns a dictionary containing PauliOp objects as terms.

        Returns
        -------
        `dict`
            Dictionary of the Hamiltonian terms and coefficients.
        """
        hamiltonian_dict = {}
        for term, coeff in zip(self.terms, self.coeffs):
            if classical:
                hamiltonian_dict[tuple(term.qubit_indices)] = coeff
            else:
                hamiltonian_dict[term] = coeff
            # add the constant term
            hamiltonian_dict[()] = self.constant
        return hamiltonian_dict

    def __add__(self, other_hamiltonian):
        """
        Add two Hamiltonians in place updating `self`

        Parameters
        ----------
        other_hamiltonian: `Hamiltonian`
                The other Hamiltonian to be added
        """
        assert isinstance(other_hamiltonian, Hamiltonian)

        for other_term, other_coeff in zip(
            other_hamiltonian.terms, other_hamiltonian.coeffs
        ):
            if other_term in self.terms:
                self.coeffs[self.terms.index(other_term)] += other_coeff
            else:
                self.terms.append(other_term)
                self.coeffs.append(other_coeff)

    @property
    def hamiltonian_squared(self):
        """
        Compute the squared of the Hamiltonian, necessary for computing
        the error in expectation values.

        Returns
        -------
        hamil_squared: `Hamiltonian`
            Hamiltonian squared.
        """
        pass

    @classmethod
    def classical_hamiltonian(
        cls,
        terms: List[Union[Tuple, List]],
        coeffs: List[Union[float, int]],
        constant: float,
    ):
        """
        Generates a classical Hamiltonian from a list of terms, coefficients and constant.

        Parameters
        ----------
        terms: `List[tuple]` or `List[list]`
            Set of qubit indices for each term in the Hamiltonian.
        coeffs: `List[float]` or `List[int]`
            Coefficients associated with each term in the Hamiltonian
        constant: `float`
            Constant term in the Hamiltonian.

        Returns
        -------
        Hamiltonian:
            Classical Hamiltonian.
        """
        pass

    @property
    def as_matrix(self):
        """
        Build sparse matrix of Hamiltonian. Note this includes self.constant value.

        Returns
        -------
        H_mat:
            sparse matrix of Hamiltonian.
        """
        pass
