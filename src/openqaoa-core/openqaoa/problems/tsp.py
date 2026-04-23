import networkx as nx
import numpy as np
import scipy

from ..utilities import check_kwargs
from .problem import Problem
from .vehiclerouting import VRP
from .qubo import QUBO


class TSP(Problem):
    """
    The Traveling Salesman Problem (TSP) requires to find, given a list of cities and
    the distances between each pair of cities (or the cities coordinates),
    the shortest possible path that visits each city exactly once and returns to the origin city.
    Additionally, one can also specify how cities are connected together.
    Our implementation accepts three different kind of inputs:

    #. A list of the cities' coordinates and, optionally, a (directed) graph specifiying the connectivity between cities
    #. A distance matrix encoding distances between each pair of cities and, optionally, a (directed) graph specifiying the connectivity between cities
    #. A weighted (directed) graph specifiying the connectivity and the distance between cities

    Initializes a TSP object via three different methods:

    #. Give a list of coordinates for the cities and optionally the connectivity between them via a (directed) graph.
    #. Give a distance matrix and optionally the connectivity between cities via a (directed) graph.
    #. Directly give a (directed) weighted graph, where edge weights are interpreted as distances between cities

    Whenever no graph connectivity is specified, it is assumed that all cities are connected.

    Parameters
    ----------
    city_coordinates : Optional[List[Tuple[float, float]]]
        List containing the coordinates of each city.
    distance_matrix : Optional[List[List[float]]]
        Distance between cities given as list of list representing a matrix
    G: Optional[nx.Graph]
        Graph encoding the connectivity between cities (can be directed)
    A: Optional[float]
        Quadratic penalty coefficient to enforce that a path is a Hamiltonian cycle.
    B: Optional[float]
        Penalty coefficient which accounts for the path cost.

    Returns
    -------
    None
    """

    __name__ = "tsp"

    def __init__(
        self,
        city_coordinates=None,
        distance_matrix=None,
        G=None,
        A=None,
        B=1,
    ):
        # Initialization when a weighted graph is given
        if G is not None and nx.is_weighted(G):
            TSP.validate_graph(G)
            n_cities = len(G)
        else:
            # Initialization when cities coordinates are given
            if city_coordinates is not None:
                TSP.validate_coordinates(city_coordinates)
                n_cities = len(city_coordinates)
                distance_matrix = scipy.spatial.distance_matrix(
                    city_coordinates, city_coordinates
                )
            # Initialization when a distance matrix is given
            elif distance_matrix is not None:
                TSP.validate_distance_matrix(distance_matrix)
                n_cities = len(distance_matrix)
                distance_matrix = np.array(distance_matrix)
            # Raise error if no input is given
            else:
                raise ValueError(
                    "Input missing: city coordinates, distance matrix or (weighted graph) required"
                )

            # Take into account graph connectivity if unweighted graph is given
            G = G if G else nx.complete_graph(n_cities)
            if n_cities != len(G):
                raise ValueError(
                    "Number of cities does not match the number of nodes in graph"
                )

            # Set edge weights to be the distances between corresponding cities
            for u, v in G.edges():
                G[u][v]["weight"] = distance_matrix[u, v]

        # Set number of cities
        self.n_cities = n_cities

        # Set the graph, making sure it is directed (useful when looping over edges during QUBO creation)
        self._G = nx.DiGraph(G)

        # Set penalty coefficients if given, otherwise give default value
        self.A = A if A else 2 * distance_matrix.max()
        self.B = B

    @property
    def graph(self):
        pass

    @staticmethod
    def validate_coordinates(city_coordinates):
        """
        Makes the necessary check given some city coordinates.

        Parameters
        ----------
        input_coordinates : List[Tuple[float, float]]
            List containing the coordinates of each city.

        Returns
        -------
            None
        """
        pass

    @staticmethod
    def validate_distance_matrix(distance_matrix):
        """
        Makes the necessary check given some distance matrix.

        Parameters
        ----------
        distance_matrix : List[List[float]]
            Distance between cities given as list of list representing a matrix

        Returns
        -------
            None
        """
        pass

    @staticmethod
    def validate_graph(G):
        """
        Makes the necessary check given some (weighted) graph.

        Parameters
        ----------
        G: nx.Graph
            Graph encoding the connectivity between cities (can be directed)

        Returns
        -------
            None
        """
        pass

    @staticmethod
    def random_instance(**kwargs):
        """
        Creates a random instance of the Traveling Salesman problem with
        fully connected cities.

        Parameters
        ----------
        n_cities: int
            The number of cities in the TSP instance. This is a required keyword argument.

        Returns
        -------
            A random instance of the Traveling Salesman problem.
        """
        pass

    def terms_and_weights(self):
        """
        Returns the terms and weights used in the QUBO formulation of this TSP instance.
        The QUBO formulation used is the one presented in Section 7.2 in
        https://arxiv.org/pdf/1302.5843.pdf, and sets the first city to be visited to be
        the first city in order to reduce the number of variables.

        Returns
        -------
        Tuple[List[List[int]], List[float]]
            Tuple containing a list with the terms and a list with the corresponding weights.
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


class TSP_LP(VRP):
    """
    Creates an instance of the traveling salesman problem (TSP) based on the
    linear programming (LP) formulation. Note that the LP formulation of the TSP
    can be seen as a particular case of the Vehicle routing problem (VRP) with one vehicle.
    https://en.wikipedia.org/wiki/Travelling_salesman_problem


    Parameters
    ----------
    G: networkx.Graph
        Networkx graph of the problem
    pos: list[list]
        position x, y of each node
    subtours: list[list]
        if -1 (Default value): All the possible subtours are added to the constraints. Avoid it for large instances.
        if there are subtours that want be avoided in the solution, e.g, a 8 cities
        TSP with an optimal solution showing subtour between nodes 4, 5, and 8. It can be
        avoided introducing the constraint subtours=[[4,5,8]]. Additional information
        about subtours refer to https://de.wikipedia.org/wiki/Datei:TSP_short_cycles.png
    penalty: float
        Constraints penalty factor. If the method is 'unbalanced' three values are needed,
        one for the equality constraints and two for the inequality constraints.
    method: str
        Two available methods for the inequality constraints ["slack", "unbalanced"]
        For 'unblanced' see https://arxiv.org/abs/2211.13914
    Returns
    -------
        An instance of the TSP problem for the linear programming formulation.
    """

    __name__ = "tsp_lp"

    def __init__(self, G, pos, subtours, penalty, method):
        super().__init__(
            G, pos=pos, n_vehicles=1, subtours=subtours, method=method, penalty=penalty
        )

    @staticmethod
    def random_instance(**kwargs):
        """
        Creates a random instance of the traveling salesman problem, whose graph is
        random.

        Parameters
        ----------
        **kwargs:
            Required keyword arguments are:
            n_nodes: int
                The number of nodes (vertices) in the graph.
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

    def get_distance(self, sol):
        """
        Get the TSP solution distance

        Parameters
        ----------
        sol : str, dict
            Solution of the TSP problem.

        Returns
        -------
        total_distance : float
            Total distance of the current solution.

        """
        pass
