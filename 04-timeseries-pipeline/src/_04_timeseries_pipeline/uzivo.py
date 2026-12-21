import math
import time
import traceback
from datetime import datetime
from pathlib import Path
import pandas
from . import state_model_interface
from .obrada import KANALI, IMENA, POCETNE_POSTAVKE, MAX_RUPA_SEK, ispravno_vrijednost, sto_event_mijenja
from .pipeline import PROZOR, HORIZONT, rolling_znacajke, poruka_za_dio5, feature_vector, poruka_za_dio6, redak_za_ucenje
from .lazni_dijelovi import lazni_prediction_control
from .pregled import spremi_pregled
from .izvor import LazniIzvorUzivo
from .izvor_dio3 import IzvorDio3

KASNJENJE = 0.5
BUFFER_SEK = PROZOR + HORIZONT + 5
SALJI_DIJELU6 = True
IZVOR = "dio3" #ili dio3 ili lazni
TRAJE_SEK = 240 #0 ide ako ctrl+c

def vrijeme_eventa(event):
    return event["timestamp"]

class Prikupljanje:
    def __init__(self):
        self.kante = {}
        self.eventi_cekaju = []
        self.postavke = dict(POCETNE_POSTAVKE)
        self.zadnje = {}
        self.sekundi_bez_podatka = {}
        self.sljedeca = None
        self.kasni_uzorci = 0
        self.kasni_eventi = 0
        

    def novi_uzorak(self, uzorak):
        sek = math.floor(uzorak["timestamp"])
        if self.sljedeca is None:
            self.sljedeca = sek

        if sek < self.sljedeca:
            self.kasni_uzorci += 1
            return

        if sek not in self.kante:
            self.kante[sek] = {}
        kanta = self.kante[sek]

        for kanal, vrijednost in uzorak["metrics"].items():
            if kanal in IMENA:
                kanal = IMENA[kanal]
            if not ispravno_vrijednost(kanal, vrijednost):
                continue
            if kanal not in kanta:
                kanta[kanal] = []
            kanta[kanal].append(float(vrijednost))

    def novi_event(self, event):
        sek = math.floor(event["timestamp"])

        if self.sljedeca is not None and sek < self.sljedeca:
            self.kasni_eventi += 1
            self.primijeni_event(event)
        else:
            self.eventi_cekaju.append(event)

    def primijeni_event(self, event):
        promjena = sto_event_mijenja(event)
        if promjena is not None:
            naziv, vrijednost = promjena
            self.postavke[naziv] = vrijednost

    def zatvori_do(self, granica):
        if self.sljedeca is None:
            return []

        redci = []
        while self.sljedeca < granica:
            redak = self.zatvori_sekundu(self.sljedeca)
            redci.append(redak)
            self.sljedeca += 1
        return redci

    def zatvori_sekundu(self, sek):
        kanta = self.kante.pop(sek, {})
        redak = {"timestamp": pandas.Timestamp(sek, unit="s")}

        rupa = False
        for kanal in KANALI:
            vrijednosti = kanta.get(kanal, [])

            if len(vrijednosti) > 0:
                x = sum(vrijednosti) / len(vrijednosti)
                self.zadnje[kanal] = x
                self.sekundi_bez_podatka[kanal] = 0
            else:
                self.sekundi_bez_podatka[kanal] = self.sekundi_bez_podatka.get(kanal, 0) + 1

               
                if kanal in self.zadnje and self.sekundi_bez_podatka[kanal] <= MAX_RUPA_SEK:
                    x = self.zadnje[kanal]
                else:
                    x = float("nan")
                    rupa = True

            redak[kanal] = x

        redak["rupa"] = rupa

        
        ovi_eventi = []
        preostali = []
        for event in self.eventi_cekaju:
            if math.floor(event["timestamp"]) <= sek:
                ovi_eventi.append(event)
            else:
                preostali.append(event)
        self.eventi_cekaju = preostali
        ovi_eventi.sort(key=vrijeme_eventa)

        for event in ovi_eventi:
            self.primijeni_event(event)

        for naziv, vrijednost in self.postavke.items():
            redak[naziv] = vrijednost

        if len(ovi_eventi) == 0:
            redak["event"] = "NONE"
        else:
            imena = []
            for event in ovi_eventi:
                imena.append(event["type"])
            redak["event"] = ", ".join(imena)

        return redak

class SkupZaUcenje:
    def __init__(self, putanja, session_id):
        self.putanja = Path(putanja)
        self.session_id = session_id
        self.cekaju = {}
        self.zapisano = 0

    def dodaj(self, t, features, izlaz_od_5, redak_t):
        prije_30s = t - pandas.Timedelta(seconds=HORIZONT)

        if prije_30s in self.cekaju and not redak_t["rupa"]:
            stari_features, stari_izlaz = self.cekaju[prije_30s]
            redak = redak_za_ucenje(
                prije_30s,
                stari_features,
                stari_izlaz,
                redak_t,
                izlaz_od_5["current_state"],
                self.session_id)
            self.zapisi(redak)

        self.cekaju[t] = (features, izlaz_od_5)

        for stari_t in list(self.cekaju.keys()):
            if stari_t <= prije_30s:
                del self.cekaju[stari_t]

    def zapisi(self, redak):
        datoteka_postoji = self.putanja.exists() and self.putanja.stat().st_size > 0
        tablica = pandas.DataFrame([redak])
        tablica = tablica.set_index("timestamp")
        tablica.to_csv(self.putanja, mode="a", header=not datoteka_postoji)
        self.zapisano += 1

class UTijekuObrada:
    def __init__(self, session_id, dataset="rezultati.csv"):
        self.prikupljanje = Prikupljanje()
        self.tablica = []
        self.skup = SkupZaUcenje(dataset, session_id)
        self.poslano_dijelu5 = 0
        self.greske_dijela5 = 0

    def novi_uzorak(self, uzorak):
        self.prikupljanje.novi_uzorak(uzorak)

    def novi_event(self, event):
        self.prikupljanje.novi_event(event)

    def korak(self, sada):
        granica = math.floor(sada - KASNJENJE)
        novi_redci = self.prikupljanje.zatvori_do(granica)

        for redak in novi_redci:
            self.tablica.append(redak)
            if len(self.tablica) > BUFFER_SEK:
                self.tablica.pop(0)
            self.obradi_zadnju_sekundu()

    def obradi_zadnju_sekundu(self):
        w = pandas.DataFrame(self.tablica).set_index("timestamp")
        t = w.index[-1]
        spremi_pregled("05_podaci_s_postavkama", w.iloc[[-1]])

        zn = rolling_znacajke(w).iloc[-1]

        if not zn["prozor_valjan"]:
            return

        prozor = w.iloc[-PROZOR:]

        #izlaz A: poruka za State Model
        poruka5 = poruka_za_dio5(prozor, zn)
        spremi_pregled("state_model_ulaz", {
            "timestamp": poruka5["timestamp"],
            "columns": str(poruka5["columns"]),
            "sequence": str(poruka5["sequence"]),
            "derived": str(poruka5["derived"]),
            "context": str(poruka5["context"])})

        try:
            izlaz5 = state_model_interface.on_pipeline_packet(poruka5)
        except Exception:
            self.greske_dijela5 += 1
            print(f"[{t}] State Model javio gresku- sekunda preskocena:")
            traceback.print_exc()
            return
        self.poslano_dijelu5 += 1

        pregled5 = dict(izlaz5)
        pregled5["timestamp"] = poruka5["timestamp"]
        spremi_pregled("state_model_izlaz", pregled5)

        #izlaz B: feature vector za Prediction
        features = feature_vector(prozor, zn)
        poruka6 = poruka_za_dio6(prozor, features, izlaz5)

        pregled6 = dict(features)
        pregled6["timestamp"] = poruka6["timestamp"]
        pregled6["current_state"] = izlaz5["current_state"]
        pregled6["previous_state"] = izlaz5["previous_state"]
        pregled6["time_in_state"] = izlaz5["time_in_state"]
        pregled6["state_probabilities"] = str(izlaz5["state_probabilities"])
        pregled6["transition_history"] = str(izlaz5.get("transition_history"))
        spremi_pregled("prediction_control_ulaz", pregled6)

        #izlaz C: dataset za ucenje
        self.skup.dodaj(t, features, izlaz5, prozor.iloc[-1])

        if SALJI_DIJELU6:
            lazni_prediction_control(poruka6)

    def sazetak(self):
        return (f"poslano State Modelu: {self.poslano_dijelu5}, "
                f"greske State Modela: {self.greske_dijela5}, "
                f"redaka u datasetu: {self.skup.zapisano} ({self.skup.putanja}), "
                f"zakasnjelih uzoraka: {self.prikupljanje.kasni_uzorci}, "
                f"zakasnjelih eventa: {self.prikupljanje.kasni_eventi}")


def main():
    if IZVOR == "dio3":
        izvor = IzvorDio3()
    else:
        izvor = LazniIzvorUzivo()
    session_id = "uzivo_" + datetime.now().strftime("%Y%m%d_%H%M%S")

    obrada = UTijekuObrada(session_id)
    print(f"Time-Series Pipeline radi uzivo ({session_id}). Ctrl+C za kraj.")

    try:
        from . import pregled
        pregled.ocisti()
        kraj = time.time() + TRAJE_SEK

        while True:
            if TRAJE_SEK > 0 and time.time() >= kraj:
                print("\nKraj")
                break
            sada = time.time()

            uzorci, eventi = izvor.dohvati(sada - KASNJENJE)
            for uzorak in uzorci:
                obrada.novi_uzorak(uzorak)
            for event in eventi:
                obrada.novi_event(event)

            try:
                obrada.korak(sada)
            except Exception:
                traceback.print_exc()

 
            sljedece_budenje = math.floor(time.time()) + 1 + KASNJENJE
            koliko_spavati = sljedece_budenje - time.time()
            time.sleep(max(0.0, koliko_spavati))

    except KeyboardInterrupt:
        print("\nZaustavljeno rucno.")
    finally:
        izvor.zatvori()
        print(obrada.sazetak())


if __name__ == "__main__":
    main()