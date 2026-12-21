import json

from websockets.sync.client import connect

ADRESA = "ws://127.0.0.1:8000/ws/stream"


def pretvori_uzorak(poruka):
    metrike = dict(poruka["metrics"])

    if "disk_read_mb_s" in metrike and "disk_write_mb_s" in metrike:
        metrike["disk_io"] = metrike["disk_read_mb_s"] + metrike["disk_write_mb_s"]

    return {"timestamp": poruka["timestamp"], "metrics": metrike}


class IzvorDio3:

    def __init__(self):
        self.veza = None
        self.od = None

    def dohvati(self, do_vremena):
        if self.od is None:
            self.od = do_vremena - 1

        #posalji upit i cek odgovor
        try:
            if self.veza is None:
                self.veza = connect(ADRESA, open_timeout=2)

            upit = {"action": "get_range", "start": self.od, "end": do_vremena}
            self.veza.send(json.dumps(upit))
            odgovor = json.loads(self.veza.recv(timeout=5))
        except Exception as greska:
            print(f"3. dio nije dostupan: {greska}")
            self.zatvori()
            return [], []

        if not isinstance(odgovor, list):
            print(f"3. dio javlja gresku: {odgovor}")
            return [], []

        uzorci = []
        eventi = []
        for poruka in odgovor:
            if poruka["timestamp"] < self.od or poruka["timestamp"] >= do_vremena:
                continue
            if poruka.get("message_type") == "event":
                eventi.append(poruka)
            else:
                uzorci.append(pretvori_uzorak(poruka))

        self.od = do_vremena
        return uzorci, eventi

    def zatvori(self):
        if self.veza is not None:
            self.veza.close()
            self.veza = None