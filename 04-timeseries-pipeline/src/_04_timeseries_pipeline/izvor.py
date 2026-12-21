"""Lazni izvor podataka UZIVO - glumi dio 3 dok pravi nije spojen.
"""
import time

from .generator import FakeLaptop


class LazniIzvorUzivo:
    CIKLUS = 120   #generator radi scenarij od 120 s, poslije se ponavlja s drugim seedom

    SEED = None   #broj - isti podaci

    def __init__(self, pocetak=None):
        if pocetak is None:
            pocetak = time.time()
        self.laptop = FakeLaptop(pocetak, self.SEED)
        self.uzorci = []    # napravljeni nepredani uzorci
        self.eventi = []

    def dohvati(self, do_vremena):
        #napravi sekunde sve do trenutka do_vremena + 1
        while self.laptop.t <= do_vremena + 1:
            uzorci, eventi = self.laptop.next_second()
            self.uzorci.extend(uzorci)
            self.eventi.extend(eventi)

        gotovi_u = [u for u in self.uzorci if u["timestamp"] < do_vremena]
        self.uzorci = [u for u in self.uzorci if u["timestamp"] >= do_vremena]
        gotovi_e = [e for e in self.eventi if e["timestamp"] < do_vremena]
        self.eventi = [e for e in self.eventi if e["timestamp"] >= do_vremena]
        return gotovi_u, gotovi_e

    def zatvori(self):
        pass