import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from typing import Union
from docplex.mp.model import Model

from .problem import Problem
from .converters import FromDocplex2IsingModel
from .qubo import QUBO


class SK(Problem):
    """
    Creates an instance of the Sherrington Kirkpatrick.
    https://en.wikipedia.org/wiki/Spin_glass

    Parameters
    ----------
    G: networkx.Graph
        Networkx graph of the problem


    Returns
    -------
        An instance of the Sherrington Kirkpatrick Problem.
    """

    __name__ = "sherrington_kirkpatrick"

    def __init__(self, G):
        self.G = G

    @property
    def G(self):
        pass

    @G.setter
    def G(self, input_networkx_graph):
        pass

    @staticmethod
    def random_instance(**kwargs):
        """
        Creates a random instance of the SK problem, whose graph is random following the Erdos-Renyi model.

        Parameters
        ----------
        **kwargs:

            n_nodes: int
                The number of nodes (spins) in the graph.
            mu: float
                Mean value of the distribution for the J_{ij} values.
            sigma: float
                Standard deviation of the distribution for the J_{ij} values.
            seed: int
                Seed to be used for the random case.

        Returns
        -------
            A random instance of the SK problem.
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
        Solves the SK problem and returns the CPLEX solution.

        Returns
        -------
        solution : dict
            A dictionary containing the solution found with spin values.
        """
        pass

    def plot_solution(self, solution: Union[str, dict], ax=None):
        """
        Plots the solution of the SK problem.

        Parameters
        ----------
        solution : dict
            A dictionary containing the solution with spin values.
        ax : matplotlib.pyplot.Axes(), optional
            The axis of the graph visualization. If None, a new figure is created.

        Returns
        -------
        fig : matplotlib.pyplot.Figure()
            The graph visualization of the solution.
        ax : matplotlib.pyplot.Axes()
            The axis of the graph visualization.
        """
        pass
