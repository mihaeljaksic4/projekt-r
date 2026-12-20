#isto ai, nije moje
import pandas
from pathlib import Path

MAPA = Path("pregledi")
MAPA.mkdir(exist_ok=True)
UKLJUCENO = True
ISPISUJ = False

def ocisti():
    for datoteka in MAPA.glob("*.csv"):
        datoteka.unlink()

def spremi_pregled(naziv, podaci):
    if not UKLJUCENO:
        return
    putanja = MAPA / f"{naziv}.csv"

    if isinstance(podaci, pandas.DataFrame):
        tablica = podaci.copy()

    elif isinstance(podaci, dict):
        tablica = pandas.DataFrame([podaci])

    else:
        tablica = pandas.DataFrame(podaci)

    if tablica.empty:
        print(f"[PREGLED] {naziv}: nema podataka.")
        return

    postoji = putanja.exists() and putanja.stat().st_size > 0

    tablica.to_csv(
        putanja,
        mode="a",
        header=not postoji,
        index=isinstance(podaci, pandas.DataFrame),
        encoding="utf-8-sig"
    )

    if ISPISUJ:
        print(f"[PREGLED] {naziv}: dodano {len(tablica)} redaka | ukupna datoteka: {putanja}")
