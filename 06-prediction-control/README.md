# 6. Prediction & Control

Predviđa stanje sustava i CPU/GPU temperature za 30 s unaprijed te na temelju toga bira upravljačku akciju.

## Datoteke

| Datoteka | Što radi |
|---|---|
| `src/train.py` | iz snimljenih sesija napravi targete za t+30, istrenira Linear i Logistic Regression, spremi `models/predictor.joblib` |
| `src/predictor.py` | feature vector → predviđeno stanje i temperature za 30 s |
| `src/controller.py` | trenutno stanje + predikcija → jedna akcija ili `NO_ACTION` |
| `src/executors.py` | akcija iz controllera → naredba modulu 01 ili 02; vraća `ok` / `greska` / `nedostupno` |
| `src/server.py` | WebSocket server na koji se spajaju moduli 01 i 02; šalje im naredbe i čeka odgovor |
| `src/service.py` | petlja koja sve povezuje |

```
vektor značajki → Prediktor → Upravljac → izvrsi → server → modul 01 / 02
```

## Ulaz: feature vector (jednom u sekundi)

Jedan ravni dict, isti stupci za treniranje (CSV) i za rad. Nazivi prate Pipeline (04).

| Grupa | Stupci |
|---|---|
| identifikacija | `timestamp`, `session_id` (samo u CSV-u) |
| CPU / GPU opterećenje | `CPU_load_current`, `CPU_load_mean_30s`, `CPU_load_slope_30s`, `GPU_load_current`, `GPU_load_mean_30s` |
| temperature | `CPU_temp_current`, `CPU_temp_mean_30s`, `CPU_temp_slope_30s`, `GPU_temp_current`, `GPU_temp_slope_30s` |
| ventilator, RAM, disk | `fan_RPM_current`, `fan_RPM_mean_30s`, `RAM_current`, `disk_IO_mean_30s` |
| kontekst | `workload_type`, `fan_profile`, `performance_profile`, `power_plan`, opcionalno `workload_pid` |
| State Model | `current_state`, `previous_state`, `time_in_state` |

## Izlaz

Predikcija:
```json
{
  "predicted_state_30s": "THERMAL_RESPONSE",
  "state_probabilities": {"THERMAL_RESPONSE": 0.72, "SUSTAINED_LOAD": 0.18, "IDLE": 0.1},
  "predicted_cpu_temperature_30s": 86.4,
  "predicted_gpu_temperature_30s": 79.8
}
```

Akcija:
```json
{"action": "set_fan_profile", "target": "hw_adapter", "params": {"profile": "MAX"}}
```

## Slanje akcija modulima 01 i 02

Modul 06 je WebSocket server, a moduli 01 i 02 spajaju se na njega kao klijenti
(uz svoju vezu prema platformi 03, preko koje šalju telemetriju). Putanja govori koji je modul:

| Modul | Spaja se na |
|---|---|
| 01 HW adapter | `ws://localhost:8001/hw_adapter` |
| 02 Windows agent | `ws://localhost:8001/windows_agent` |

Naredba (06 → modul) i odgovor (modul → 06), isti format kao u `02-windows-agent/agent.py`:
```json
{"message_type": "command", "timestamp": 1765000000.0, "source": "control",
 "id": "c-1", "cmd": "set_priority", "args": {"pid": 4812, "razina": "below_normal"}}

{"message_type": "response", "timestamp": 1765000000.1, "source": "system-agent",
 "id": "c-1", "ok": true, "result": {...}}
```

Modul nakon promjene treba javiti platformi 03 događaj (npr. `priority_changed`), da Pipeline
zna da se postavka promijenila. Ako modul nije spojen ili ne odgovori u 5 s, akcija se preskoči
uz poruku `[NEDOSTUPNO]`; upravljač nastavlja raditi.

Ručni test s agentom: `python src/server.py`, pa pokrenuti `agent.py` iz modula 02
s adresom `ws://localhost:8001/windows_agent`.

## Pravila controllera

Provjeravaju se redom, prvo ispunjeno odlučuje; nakon akcije 30 s nema novih akcija.

1. predviđena T ≥ 95 °C → ventilator na `MAX`
2. sada `LOAD_RISING`/`SUSTAINED_LOAD`, za 30 s `THERMAL_RESPONSE`, T_cpu > 85 °C → ventilator jače
3. ventilator već na `MAX`, predviđena T > 85 °C → niži prioritet workloada
4. sada i za 30 s `IDLE`/`COOLING`, T < 60 °C → ventilator tiše

## Pokretanje

```bash
pip install -r requirements.txt
python src/train.py
python src/service.py
```

Sve naredbe se pokreću iz mape `06-prediction-control` (putanje su relativne).

Putanje i postavke (`PUTANJA_PODATAKA`, `PROBNI_RAD`, …) su konstante na vrhu datoteka.
`PROBNI_RAD = True` znači da se akcije samo ispisuju.

## TODO

- moduli 01 i 02 trebaju drugu WebSocket vezu prema 06 (port 8001 je prijedlog)
- nazivi fan profila prema modulu 01
- podaci uživo umjesto čitanja CSV-a
