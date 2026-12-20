import numpy
import pandas

STUPCI = ["cpu_usage", "gpu_usage", "ram_usage", "disk_io", "cpu_temp", "gpu_temp", "fan_rpm"]
KONTEKST = ["workload", "fan_profile", "performance_profile", "power_plan"]
PROZOR = 30
HORIZONT = 30
STANJA = ["IDLE", "LOAD_RISING", "SUSTAINED_LOAD", "THERMAL_RESPONSE", "THERMAL_STEADY", "COOLING"]



def slope(vrijednosti):
    return float(numpy.polyfit(numpy.arange(len(vrijednosti)), vrijednosti, 1)[0])


def rolling_znacajke(tablica):
    x = tablica[STUPCI]
    prozor = f"{PROZOR}s"
    r = x.rolling(prozor, min_periods=PROZOR)

    #nagib linearne regresije kroz prozor = cov(x, i) / var(i)  (vektorski)
    i = pandas.Series(numpy.arange(len(x), dtype=float), index=x.index)
    nagib = r.cov(i).div(i.rolling(prozor, min_periods=PROZOR).var(), axis=0)

    prosjek = r.mean()
    odstupanje = r.std()
    najmanja = r.min()
    najveca = r.max()
    razlika = x - x.shift(PROZOR - 1)


    prosjek.columns = [naziv + "_mean" for naziv in prosjek.columns]
    odstupanje.columns = [naziv + "_std" for naziv in odstupanje.columns]
    najmanja.columns = [naziv + "_min" for naziv in najmanja.columns]
    najveca.columns = [naziv + "_max" for naziv in najveca.columns]
    nagib.columns = [naziv + "_slope" for naziv in nagib.columns]
    razlika.columns = [naziv + "_delta" for naziv in razlika.columns]


    zn = pandas.concat([
        prosjek,
        odstupanje,
        najmanja,
        najveca,
        nagib,
        razlika], axis=1)

    rupe = tablica["rupa"].astype(float).rolling(prozor, min_periods=PROZOR).sum()

    zn["prozor_valjan"] = (rupe == 0)

    return zn

   

def poruka_za_dio5(djelic,zn):
    #izlaz A - sekvencijalni prozor za State Model
    return {
        "timestamp": djelic.index[-1].tz_localize("UTC").isoformat(),#djelic.index[-1].isoformat(), #djelic.index[-1].timestamp(),
        "columns": STUPCI,
        "sequence": djelic[STUPCI].values.tolist(),
        "derived": {
            "cpu_load_slope": float(zn["cpu_usage_slope"]),
            "cpu_temp_slope": float(zn["cpu_temp_slope"]),
            "gpu_temp_slope": float(zn["gpu_temp_slope"]),
            "fan_rpm_slope": float(zn["fan_rpm_slope"]),
        },
        "context": {k: str(djelic[k].iloc[-1]) for k in KONTEKST},
    }


def feature_vector(djelic, zn):
    #izlaz B - jedan redak za Prediction

    zadnji = djelic.iloc[-1]

    f= {
        "CPU_load_current": float(zadnji["cpu_usage"]),
        "CPU_load_mean_30s": float(zn["cpu_usage_mean"]),
        "CPU_load_slope_30s": float(zn["cpu_usage_slope"]),

        "GPU_load_current": float(zadnji["gpu_usage"]),
        "GPU_load_mean_30s": float(zn["gpu_usage_mean"]),

        "CPU_temp_current": float(zadnji["cpu_temp"]),
        "CPU_temp_mean_30s": float(zn["cpu_temp_mean"]),
        "CPU_temp_slope_30s": float(zn["cpu_temp_slope"]),

        "GPU_temp_current": float(zadnji["gpu_temp"]),
        "GPU_temp_slope_30s": float(zn["gpu_temp_slope"]),

        "fan_RPM_current": float(zadnji["fan_rpm"]),
        "fan_RPM_mean_30s": float(zn["fan_rpm_mean"]),

        "RAM_current": float(zadnji["ram_usage"]),
        "disk_IO_mean_30s": float(zn["disk_io_mean"]),

        "workload_type": str(zadnji["workload"]),
        "fan_profile": str(zadnji["fan_profile"]),
        "performance_profile": str(zadnji["performance_profile"]),
        "power_plan": str(zadnji["power_plan"]),
    }

    return f

def poruka_za_dio6(djelic, features, stanje_izlaz):
    #fv + izlaz z statemodela
    return {
        "timestamp": djelic.index[-1].tz_localize("UTC").isoformat(), #djelic.index[-1].isoformat(), #djelic.index[-1].timestamp(),
        "features": features,
        "state": {
             "current_state": stanje_izlaz["current_state"],
             "previous_state": stanje_izlaz["previous_state"],
             "time_in_state": stanje_izlaz["time_in_state"],
             "state_probabilities": stanje_izlaz["state_probabilities"]
        }
    }

def redak_za_ucenje(t, features, izlazod5, buduci_redak, buduce_stanje, session_id):
    vjerojatnosti = izlazod5.get("state_probabilities") or {}
    return {
        "timestamp": t,
        **features,
        "current_state": izlazod5["current_state"],
        "previous_state": izlazod5["previous_state"] or "NONE",
        "time_in_state": izlazod5["time_in_state"],
        **{f"p_{x}": float(vjerojatnosti.get(x, 0.0)) for x in STANJA},
        "target_state_t_plus_30": buduce_stanje,
        "target_cpu_temp_t_plus_30": float(buduci_redak["cpu_temp"]),
        "target_gpu_temp_t_plus_30": float(buduci_redak["gpu_temp"]),
        "session_id": session_id,
    }