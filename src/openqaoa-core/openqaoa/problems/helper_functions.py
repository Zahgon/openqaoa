import networkx as nx
import inspect

from .problem import Problem
from .knapsack import Knapsack, SlackFreeKnapsack
from .maximumcut import MaximumCut
from .minimumvertexcover import MinimumVertexCover
from .numberpartition import NumberPartition
from .shortestpath import ShortestPath
from .tsp import TSP, TSP_LP
from .vehiclerouting import VRP
from .maximalindependentset import MIS
from .kcolor import KColor
from .binpacking import BinPacking
from .portfoliooptimization import PortfolioOptimization
from .sherrington_kirkpatrick import SK
from .bpsp import BPSP
from .qubo import QUBO


def create_problem_from_dict(problem_instance: dict) -> Problem:
    """
    Creates an object of the class corresponding to the problem type
    in the input instance, with the same attributes as the input instance.

    Parameters
    ----------
    problem_instance: dict
        The input instance.

    Returns
    -------
        An object of the class corresponding to the problem type in the input instance.
    """
    pass
