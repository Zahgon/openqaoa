import networkx as nx
from docplex.mp.model import Model
from typing import Union
import numpy as np
import itertools
import copy
import matplotlib.pyplot as plt
from matplotlib import colormaps
import warnings

from .problem import Problem
from .converters import FromDocplex2IsingModel
from .qubo import QUBO


class VRP(Problem):
    """
    Creates an instance of the vehicle routing problem (VRP).
    https://en.wikipedia.org/wiki/Vehicle_routing_problem

    Parameters
    ----------
    G: networkx.Graph
        Networkx graph of the problem
    n_vehicles: int
        the number of vehicles used in the solution
    pos: list[list]
            position x, y of each node
    depot: int
        the node where all the vehicles leave for and return after
    subtours: list[list]
        if -1 (Default value): All the possible subtours are added to the constraints. Avoid it for large instances.
        if there are subtours that want be avoided in the solution, e.g, a 8 nodes
        VRP with an optimal solution showing subtour between nodes 4, 5, and 8 can be
        avoided introducing the constraint subtours=[[4,5,8]]. To additional information
        about subtours refer to https://de.wikipedia.org/wiki/Datei:TSP_short_cycles.png
    all_subtours:
    penalty: float
        Penalty for the constraints. If the method is 'unbalanced' three values are needed,
        one for the equality constraints and two for the inequality constraints.
    method: str
        Two available methods for the inequality constraints ["slack", "unbalanced"]
        For 'unblanced' see https://arxiv.org/abs/2211.13914
    Returns
    -------
        An instance of the VRP problem.
    """

    __name__ = "vehicle_routing"

    def __init__(
        self,
        G,
        n_vehicles,
        pos: list = None,
        depot: int = 0,
        subtours: list = -1,
        method: str = "slack",
        penalty: Union[int, float, list] = 4,
    ):
        self.G = G
        if (len(pos) != 0) and (len(G.nodes) != len(pos)):
            raise ValueError(
                f"The number of nodes in G is {len(G.nodes)} while the x, y coordinates in pos is {len(pos)}"
            )
        self.n_vehicles = n_vehicles
        self.pos = [] if pos is None else pos
        self.depot = depot
        self.subtours = subtours
        self.method = method
        if method == "unbalanced" and len(penalty) != 3:
            raise ValueError(
                "The penalty must have 3 parameters [lambda_0, lambda_1, lambda_2]"
            )
        else:
            self.penalty = penalty

    @property
    def G(self):
        pass

    @G.setter
    def G(self, input_networkx_graph):
        pass

    @staticmethod
    def from_distance_matrix(**kwargs):
        """
        Creates a instance of the vehicle routing problem, from the distance
        matrix.

        Parameters
        ----------
        **kwargs:
            Required keyword arguments are:
            matrix: list, array
                The number of nodes (vertices) in the graph.
            n_vehicles: int
                Number of vehicles used in the problem
            method: str
                method for the inequality constraints ['slack', 'unbalanced'].
                For the unbalaced method refer to https://arxiv.org/abs/2211.13914
                For the slack method: https://en.wikipedia.org/wiki/Slack_variable
            subtours: list[list]
                Manually add the subtours to be avoided
            seed: int
                Seed for the random problems.

        Returns
        -------
            A instance of the vehicle routing problem.
        """
        pass

    @staticmethod
    def from_coordinates(**kwargs):
        """
        Creates a instance of the vehicle routing problem, from the cartesian
        coordinates.

        Parameters
        ----------
        **kwargs:
            Required keyword arguments are:
            pos: list, array
                The nodes x, y (vertices) in the graph.
            n_vehicles: int
                Number of vehicles used in the problem
            method: str
                method for the inequality constraints ['slack', 'unbalanced'].
                For the unbalaced method refer to https://arxiv.org/abs/2211.13914
                For the slack method: https://en.wikipedia.org/wiki/Slack_variable
            subtours: list[list]
                Manually add the subtours to be avoided
            seed: int
                Seed for the random problems.

        Returns
        -------
            A instance of the vehicle routing problem.
        """
        pass

    @staticmethod
    def random_instance(**kwargs):
        """
        Creates a random instance of the vehicle routing problem, whose graph is
        random.

        Parameters
        ----------
        **kwargs:
            Required keyword arguments are:
            n_nodes: int
                The number of nodes (vertices) in the graph.
            n_vehicles: int
                Number of vehicles used in the problem
            method: str
                method for the inequality constraints ['slack', 'unbalanced'].
                For the unbalaced method refer to https://arxiv.org/abs/2211.13914
                For the slack method: https://en.wikipedia.org/wiki/Slack_variable
            subtours: list[list]
                Manually add the subtours to be avoided
            seed: int
                Seed for the random problems.

        Returns
        -------
            A random instance of the vehicle routing problem.
        """
        pass

    @property
    def docplex_model(self):
        """
        Return a docplex model of the vehicle routing problem using the linear
        programming approach. In this approach, the edges between different nodes
        of the graph are the variables of the problem. Therefore, x_i_j will represent
        if the path between nodes i and j is selected. The idea is to minimize the distance
        traveled

        sum_{i, j > i} r_{ij} x_{ij}.

        where r_{ij} is the distance between nodes i and j (self.G.edges[i, j]["weight"]).

        Returns
        -------
        mdl : Model
            Docplex model of the Vehicle routing problem.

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

    def classical_solution(self, string: bool = False):
        """
        Return the classical solution of the vehicle routing problem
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

    def paths_subtours(self, sol):
        """
        Return the routes the different vehicles take and the subtours the solution
        has if any
        Parameters
        ----------
        sol : dict
            Solution to the vrp with x_i_j the edge between nodes i and j.

        Returns
        -------
        solution: dict
        Dictionary with two keys:
        - 'paths': solutions of the VRP,
        - 'subtours': subtours found in the solution
        """
        pass

    def plot_solution(
        self,
        solution: Union[dict, str],
        ax=None,
        edge_width: float = 4,
        colors: list = None,
    ):
        """
        A visualization method for the vehicle routing problem solution.
        Parameters
        ----------
        solution : Union[dict, str]
            The solution of the specific vehicle routing problem as a string or dictionary.
        ax : matplotlib axes, optional
            The default is None.
        edge_width: float, optional
            Edges width, default is 4
        colors: list
            List of colors of the different vehicles' route. The default is None
        Returns
        -------
        fig : matplotlib.pyplot.Figure()
            The graph visualization of the solution.
        ax : matplotlib.pyplot.Axes()
            The axis of the graph visualization.
        """
        pass
