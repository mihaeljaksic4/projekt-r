import asyncio
import json
import time

from websockets.asyncio.client import connect

# ovaj primjer pokazuje kako TSP dohvaća mjerenja iz 3. dijela.
# blok unutar async with možeš prebaciti u svoj kod koji koristi WebSocket.

async def main():
    async with connect("ws://127.0.0.1:8000/ws/stream") as ws:
        sada = time.time()

        # start i end su Unix timestampovi u sekundama.
        # tražimo (ovdje konkretno) zadnjih 30 sekundi

        zahtjev = {
            "action": "get_range",
            "start": sada - 30,
            "end": sada,
        }
        await ws.send(json.dumps(zahtjev))
        print("Zahtjev poslan.")

        #odgovor je lista mjerenja poredanih po vremenu, ili [] ako ih nema.
        #ako zahtjev nije valjan, server vrati objekt s ključem "error".

        odgovor = await asyncio.wait_for(ws.recv(), timeout=5)
        print(json.loads(odgovor))


if __name__ == "__main__":
    asyncio.run(main())