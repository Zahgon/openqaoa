import networkx as nx
from docplex.mp.model import Model
from typing import Union
import matplotlib.pyplot as plt
from matplotlib import colormaps

from .problem import Problem
from .converters import FromDocplex2IsingModel
from .qubo import QUBO


class KColor(Problem):
    """
    Creates an instance of the k-color problem. It determines if given a set of
    colors, a graph can be colored such that no nodes connected by an edge share
    the same color.
    https://en.wikipedia.org/wiki/Graph_coloring
    Parameters
    ----------
    G: networkx.Graph
        Networkx graph of the problem
    k: int
        Maximum number of colors.
    penalty: float
        Penalty for the edge constraints.

    Returns
    -------
        An instance of the k-color problem.
    """

    __name__ = "k_color"

    def __init__(self, G, k, penalty: Union[int, float] = 2):
        self.G = G
        self.k = k
        self.penalty = penalty

    @property
    def G(self):
        pass

    @G.setter
    def G(self, input_networkx_graph):
        pass

    @staticmethod
    def random_instance(**kwargs):
        """
        Creates a random instance of the k-color problem, whose graph is
        random following the Erdos-Renyi model.

        Parameters
        ----------
        n_nodes: int
            The number of nodes (vertices) in the graph.
        edge_probability: float
            The probability with which an edge is added to the graph.
        k: int
            Maximum number of colors.
        seed: int, optional
            Random seed for reproducibility.
        penalty: Union(int, float) Optional
            Penalty for the edge constraints.


        Returns
        -------
            A random instance of the k-color problem.
        """
        pass

    @property
    def docplex_model(self):
        pass

    def classical_solution(self, string: bool = False):
        """
        Return the classical solution of the k-color problem

        Parameters
        ----------
        string : bool, optional
            If the solution is returned as a string. The default is False.

        Returns
        -------
        solution : Union[str, dict]
            The classical solution of the specific problem as a string or a dict.
        """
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

    def plot_solution(self, solution: Union[dict, str], ax=None, colors=None):
        """
        A visualization method for the k-color solution.

        Parameters
        ----------
        solution : Union[dict, str]
            The solution of the specific k-color problem as a string or dictionary.
        ax : matplotlib axes, optional
            The default is None.

        Returns
        -------
        fig : matplotlib.pyplot.Figure()
            The graph visualization of the solution.
        ax : matplotlib.pyplot.Axes()
            The axis of the graph visualization.
        """
        pass
