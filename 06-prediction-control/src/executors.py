"""Izvršavanje akcija: akcija iz controllera -> naredba modulu 01 ili 02 preko servera."""

from server import posalji


def izvrsi(akcija, probni_rad=True):
    naziv, cilj, parametri = akcija["action"], akcija["target"], akcija["params"]

    if naziv == "NO_ACTION":
        return "preskoceno"

    if probni_rad:
        print(f"[PROBNI RAD] {cilj} {naziv} {parametri}")
        return "probni_rad"

    odgovor = posalji(cilj, naziv, parametri)

    if odgovor["ok"]:
        return "ok"
    if odgovor["error"] == "nedostupno":
        print(f"[NEDOSTUPNO] {cilj} nije spojen ili ne odgovara")
        return "nedostupno"
    print(f"[GREŠKA] {cilj} {naziv}: {odgovor['error']}")
    return "greska"
