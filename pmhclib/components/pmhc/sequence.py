
from abc import ABC
import os
import random as rd
from typing import List, Tuple

import pandas as pd

from anarci import anarci

from .. import Sequence


MHCAllotype = str
MHCIAllotype = str
MHCIIAllotype = Tuple[str, str]


IMGT_LOOPS = [[27, 38], [56, 66], [105, 117]]


class MHCSequence(ABC, Sequence):

    pass


class MHCISequence(MHCSequence):

    pass


class MHCIISequence(MHCSequence):

    pass


class MHCPeptideSequence(ABC, Sequence):

    def __init__(
        self, seq: str, anchors: List[int] = None
    ):

        super().__init__(seq)

        self.anchors = anchors

        return


class MHCIPeptideSequence(MHCPeptideSequence):

    def __init__(self, seq: str, anchors: List[int] = None):

        super().__init__(seq, anchors=anchors)

        return

    @property
    def binding_core(self) -> List[int]:

        return [self.anchors[0], self.anchors[1]]


class MHCIIPeptideSequence(MHCPeptideSequence):

    def __init__(self, seq: str, anchors: List[int] = None):

        super().__init__(seq, anchors=anchors)

        return

    @property
    def binding_core(self) -> List[int]:

        return [self.anchors[0], self.anchors[-1]]

    @property
    def flanking_regions(self) -> List[List[int]]:

        return [[1, self.anchors[0] - 1], [self.anchors[-1] + 1, len(self)]]


class TCRSequence(Sequence):

    def __init__(self, seq: str):

        super().__init__(seq)

        self._numbering = None

        return

    @property
    def numbering(self) -> List[int]:

        if self._numbering is None:
            self._numbering = get_anarci_numbering(self.sequence)

        return self._numbering

    @property
    def cdr_loops(self) -> List[List[int]]:

        return [
            [
                self.numbering.index(loop[0]) + 1,
                self.numbering.index(loop[1]) + 1
            ]
            for loop in IMGT_LOOPS
        ]


def get_anarci_numbering(tcr_seq: str):

    id = "".join([str(rd.randint(0, 9)) for _ in range(10)])
    anarci_fp = f"anarci_{id}.txt"
    anarci_stripped_fp = f"anarci_stripped_{id}.txt"
    anarci_stripped_clean_fp = f"anarci_stripped_clean_{id}.txt"

    TCR_seq = [("seq", tcr_seq)]
    anarci(TCR_seq, scheme="imgt", output=True, outfile=anarci_fp)
    os.system(f"tr -s '[:blank:]' ',' < {anarci_fp} > {anarci_stripped_fp}")

    with (
        open(anarci_stripped_fp, "r") as infile,
        open(anarci_stripped_clean_fp, "w") as outfile
    ):
        for line in infile:
            if line.count(",") > 2:
                line = line[:-4]+line[-2:]
            outfile.write(line)

    renumbered_TCR = pd.read_csv(
        anarci_stripped_clean_fp, names=["chain", "idx", "acid"], comment="#"
    )
    renumbered_TCR = renumbered_TCR[renumbered_TCR["acid"] != "-"].dropna()

    numbering = list()

    prefix = "".join(renumbered_TCR.acid.values[:5])
    offset = tcr_seq.index(prefix)

    for _ in range(0, offset):
        numbering.append(-1)

    numbering.extend([int(row.idx) for _, row in renumbered_TCR.iterrows()])

    for _ in range(len(numbering), len(tcr_seq)):
        numbering.append(-1)

    os.remove(anarci_fp)
    os.remove(anarci_stripped_fp)
    os.remove(anarci_stripped_clean_fp)

    return numbering
