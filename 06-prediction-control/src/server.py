import asyncio
import json
import threading
import time

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

HOST = "localhost"
PORT = 8001  # dogovoriti port
VREMENSKO_OGRANICENJE = 5

veze = {}      # naziv modula -> websocket
cekanja = {}   # id naredbe -> future za odgovor
brojac = 0
petlja = None


async def modul_spojen(ws):
    modul = ws.request.path.strip("/")
    veze[modul] = ws
    print(f"=== {modul} spojen")
    try:
        async for tekst in ws:
            poruka = json.loads(tekst)
            if poruka.get("message_type") != "response":
                continue
            odgovor = cekanja.pop(poruka.get("id"), None)
            if odgovor is not None and not odgovor.done():
                odgovor.set_result(poruka)
    except ConnectionClosed:
        pass
    finally:
        if veze.get(modul) is ws:
            del veze[modul]
        print(f"=== {modul} odspojen")


async def posalji_naredbu(modul, cmd, args):
    global brojac
    ws = veze.get(modul)
    if ws is None:
        return {"ok": False, "error": "nedostupno"}

    brojac += 1
    id_naredbe = f"c-{brojac}"
    odgovor = asyncio.get_running_loop().create_future()
    cekanja[id_naredbe] = odgovor

    poruka = {"message_type": "command", "timestamp": time.time(), "source": "control",
              "id": id_naredbe, "cmd": cmd, "args": args}
    print(f">>> NAREDBA {id_naredbe} {modul} {cmd} {args}")
    try:
        await ws.send(json.dumps(poruka))
        return await asyncio.wait_for(odgovor, VREMENSKO_OGRANICENJE)
    except (ConnectionClosed, asyncio.TimeoutError):
        cekanja.pop(id_naredbe, None)
        return {"ok": False, "error": "nedostupno"}


def pokreni_server():
    global petlja
    petlja = asyncio.new_event_loop()
    spreman = threading.Event()

    async def posluzuj():
        async with serve(modul_spojen, HOST, PORT):
            spreman.set()
            await asyncio.Future()

    threading.Thread(target=petlja.run_until_complete, args=(posluzuj(),), daemon=True).start()
    spreman.wait()
    print(f"Server za naredbe sluša na ws://{HOST}:{PORT}")


def posalji(modul, cmd, args):
    if petlja is None:
        return {"ok": False, "error": "nedostupno"}
    return asyncio.run_coroutine_threadsafe(posalji_naredbu(modul, cmd, args), petlja).result()


if __name__ == "__main__":
    pokreni_server()
    print("Čekam windows_agent...")
    while "windows_agent" not in veze:
        time.sleep(0.5)

    def naredba(cmd, **args):
        odgovor = posalji("windows_agent", cmd, args)
        print(f"<<< {odgovor}")
        return odgovor

    workload = naredba("start_workload", br_jezgri=2, trajanje=20)["result"]
    time.sleep(3)
    naredba("set_priority", pid=workload["pid"], razina="below_normal")
    time.sleep(3)
    naredba("nepostojeca")
    time.sleep(1)
    naredba("stop_workload", session_id=workload["session_id"])
