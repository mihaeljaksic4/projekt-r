import json
import random
import time

from websockets.sync.client import connect

ADRESS = "ws://127.0.0.1:8000/ws/agent"

with connect(ADRESS) as veza: # spoji se na 3. dio
    print("Spojeno na 3. dio. Saljem mjerenja")
    try:
        while True:
            mjerenje = {
                "message_type": "telemetry",
                "timestamp": time.time(),
                "source": "test-agent",
                "metrics": {
                    "cpu_usage": random.uniform(40, 60), 
                    "ram_usage": 55.0,
                    "cpu_per_core": [40.0, 60.0],
                    "disk_read_mb_s": 6.0,
                    "disk_write_mb_s": 4.0,
                },
            }
            veza.send(json.dumps(mjerenje))
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("Zaustavljeno.")