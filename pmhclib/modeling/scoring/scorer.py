
import abc
import math
from typing import List, Tuple, Union

from scipy.spatial.distance import euclidean

from Bio.PDB import Structure as BioPDBStructure
from DockQ.DockQ import load_PDB, run_on_all_native_interfaces
from pymol import cmd

import pyrosetta
pyrosetta.init("-out:levels basic:error core:error")

from pyrosetta import pose_from_pdb, get_fa_scorefxn, Pose, ScoreFunction

from ...components.structure import Structure


class Scorer(abc.ABC):

    def __init__(self, return_terms: bool = False):

        self.return_terms = return_terms

        return

    def __call__(self, structure: Structure, **kwargs) -> float:

        return self.score(structure, **kwargs)

    @abc.abstractmethod
    def score(self, structure: Structure, **kwargs) -> float:

        raise NotImplementedError


class DockQScorer(Scorer):

    name = "dockq"

    def __init__(
        self, reference: Structure, chain_config: List[Union[str, Tuple[str]]],
        f_nat: bool = False, **kwargs
    ):

        super(DockQScorer, self).__init__(**kwargs)

        self.reference = reference
        self.chain_config = chain_config
        self.f_nat = f_nat

        return

    def score(self, structure: Structure) -> float:

        reference = load_PDB(self.reference.fp)
        model = load_PDB(structure.fp)

        chain_map = dict()
        chain_ids = list()
        for obj in self.chain_config:
            if isinstance(obj, Tuple):
                new_chain_id = "".join(obj)
                reference = self.__merge_chains(reference, obj, new_chain_id)
                model = self.__merge_chains(model, obj, new_chain_id)
                chain_id = new_chain_id
            elif isinstance(obj, str):
                chain_id = obj
            else:
                raise TypeError
            chain_map[chain_id] = chain_id
            chain_ids.append(chain_id)

        result = run_on_all_native_interfaces(
            model, reference, chain_map=chain_map
        )

        if self.f_nat:
            score = result[0]["".join(chain_ids)]["fnat"]
        else:
            score = result[0]["".join(chain_ids)]["DockQ"]

        return score

    @staticmethod
    def __merge_chains(
        structure: BioPDBStructure, chains: Tuple[str], new_chain_id: str
    ) -> BioPDBStructure:

        chain_1 = chains[0]
        for chain_2 in chains[1:]:
            for i, res in enumerate(structure[chain_2]):
                res.id = (chain_2, res.id[1], res.id[2])
                structure[chain_1].add(res)
            structure.detach_child(chain_2)
        structure[chain_1].id = new_chain_id

        return structure


class RMSDScorer(Scorer):

    name = "rmsd"

    def __init__(self, reference: Structure, selection: str = "all", **kwargs):

        super(RMSDScorer, self).__init__(**kwargs)

        self.reference = reference
        self.selection = selection

        return

    def score(self, structure: Structure) -> float:

        return structure.rmsd(self.reference.fp, selection=self.selection)


class RosettaScorer(Scorer):

    name = "rosetta"

    def __init__(self, **kwargs):

        super(RosettaScorer, self).__init__(**kwargs)

        self.weights = None

        return

    def set_weights(self, weights: List[float]):

        self.weights = weights

        return

    def reset_weights(self):

        self.weights = None

        return

    def score(self, structure: Structure) -> float:

        pose = pose_from_pdb(structure.fp)
        scoring_fxn = get_fa_scorefxn()
        terms = scoring_fxn.get_nonzero_weighted_scoretypes()

        if self.weights is not None:
            for term, weight in zip(terms, self.weights):
                scoring_fxn.set_weight(term, weight)

        result = scoring_fxn(pose)

        if self.return_terms:
            result = self.__get_energy_terms(pose, scoring_fxn)

        return result

    def __get_energy_terms(
        self, pose: Pose, scoring_fxn: ScoreFunction
    ) -> List:

        terms = scoring_fxn.get_nonzero_weighted_scoretypes()
        scoring_fxn(pose)

        return [(term, pose.energies().total_energies()[term]) for term in terms]
