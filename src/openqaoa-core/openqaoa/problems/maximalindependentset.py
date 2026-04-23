import networkx as nx
from docplex.mp.model import Model
from typing import Union
import matplotlib.pyplot as plt
import numpy as np

from ..utilities import check_kwargs
from .problem import Problem
from .converters import FromDocplex2IsingModel
from .qubo import QUBO


class MIS(Problem):
    """
    Creates an instance of the maximal independent set (MIS) problem.
    https://en.wikipedia.org/wiki/Maximal_independent_set

    Parameters
    ----------
    G: networkx.Graph
        Networkx graph of the problem
    penalty: float
        Penalty for the edge constraints.

    Returns
    -------
        An instance of the MIS problem.
    """

    __name__ = "maximal_independent_set"

    def __init__(self, G, penalty: Union[int, float] = 2):
        self.G = G
        self.penalty = penalty
        # self.cplex_model = self.docplex_model()

    @property
    def G(self):
        pass

    @G.setter
    def G(self, input_networkx_graph):
        pass

    @staticmethod
    def random_instance(**kwargs):
        """
        Creates a random instance of the maximal independent set problem, whose graph is
        random following the Erdos-Renyi model.

        Parameters
        ----------
        **kwargs:
            Required keyword arguments are:

            n_nodes: int
                The number of nodes (vertices) in the graph.
            edge_probability: float
                The probability with which an edge is added to the graph.

        Returns
        -------
            A random instance of the maximal independent set problem.
        """
        pass

    @property
    def docplex_model(self):
        pass

    @property
    def qubo(self):
        """
        Returns the QUBO encoding of this problem.

        Returns
        -------
            The QUBO encoding of this problem.
        """
        pass

    def classical_solution(self, string: bool = False):
        """
        Return the classical solution of the maximal independent set problem
        Parameters
        ----------
        string : bool, optional
            If the solution is returned as a string. The default is False.
        Raises
        ------
        ValueError
            A flag if docplex does not find a valid solution.
        Returns
        -------
        solution : Union[str, dict]
            The classical solution of the specific problem as a string or a dict.
        """
        pass

    def plot_solution(self, solution: Union[dict, str], ax=None):
        """
        A visualization method for the maximal independet set solution.
        Parameters
        ----------
        solution : Union[dict, str]
            The solution of the specific bin packing problem as a string or dictionary.
        ax : matplotlib axes, optional
            The default is None.
        Returns
        -------
        fig : matplotlib.pyplot.Figure()
            The graph visualization of the solution.
        ax : matplotlib.pyplot.Axes()
            The graph visualization of the solution.
        """
        pass
