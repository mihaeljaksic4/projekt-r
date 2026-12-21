"""Lazni izvor podataka UZIVO - glumi dio 3 dok pravi nije spojen.
"""
import time
from collections import deque

from .generator import generiraj_uzorke, generiraj_evente


class LazniIzvorUzivo:
    CIKLUS = 120   #generator radi scenarij od 120 s, poslije se ponavlja s drugim seedom

    def __init__(self, pocetak=None):
        self.pocetak = float(int(time.time() if pocetak is None else pocetak))
        self.blokova = 0
        self.uzorci = deque()
        self.eventi = deque()

    def _dodaj_blok(self):
        k = self.blokova
        poc = self.pocetak + k * self.CIKLUS
        self.uzorci.extend(sorted(generiraj_uzorke(trajanje=self.CIKLUS, pocetak=poc, seed=k + 1),
                                  key=lambda u: u["timestamp"]))
        self.eventi.extend(sorted(generiraj_evente(poc), key=lambda e: e["timestamp"]))
        self.blokova += 1

    def dohvati(self, do_vremena):
        """Svi uzorci i eventi s timestamp < do_vremena koji jos nisu predani."""
        while self.pocetak + self.blokova * self.CIKLUS <= do_vremena + 1:
            self._dodaj_blok()

        uzorci, eventi = [], []
        while self.uzorci and self.uzorci[0]["timestamp"] < do_vremena:
            uzorci.append(self.uzorci.popleft())
        while self.eventi and self.eventi[0]["timestamp"] < do_vremena:
            eventi.append(self.eventi.popleft())
        return uzorci, eventi

    def zatvori(self):
        pass