import random
#isto ai, nije moje
# --- segment types --------------------------------------------------------
# workload: name sent in the event, cpu/gpu: target load in %,
# duration: (shortest, longest) in seconds
SEGMENTS = {
    "idle":     {"workload": "NONE",         "cpu": 5,  "gpu": 0,   "duration": (30, 120)},
    "browsing": {"workload": "BROWSING",     "cpu": 12, "gpu": 0,   "duration": (30, 90)},
    "cpu_test": {"workload": "CPU_STRESS",   "cpu": 90, "gpu": 0,   "duration": (60, 240)},
    "gpu_test": {"workload": "GPU_STRESS",   "cpu": 6,  "gpu": 100, "duration": (60, 240)},
    "both":     {"workload": "MIXED_STRESS", "cpu": 85, "gpu": 100, "duration": (60, 180)},
}
HEAVY_SEGMENTS = ["cpu_test", "gpu_test", "both"]

# --- performance modes ----------------------------------------------------
# max_cpu:    how much CPU the mode allows (SILENT limits it)
# heat_*:     how many °C the temperature rises per 1 % of load
# fan_*:      fan = base + slope * (cpu_temp - threshold), but at most fan_max
MODES = {
    "SILENT":   {"max_cpu": 75, "heat_cpu": 0.17, "heat_gpu": 0.18, "heat_gpu_temp": 0.11,
                 "fan_base": 2000, "fan_threshold": 68, "fan_slope": 250, "fan_max": 3900},
    "BALANCED": {"max_cpu": 90, "heat_cpu": 0.35, "heat_gpu": 0.24, "heat_gpu_temp": 0.17,
                 "fan_base": 2000, "fan_threshold": 60, "fan_slope": 110, "fan_max": 6100},
    "TURBO":    {"max_cpu": 95, "heat_cpu": 0.43, "heat_gpu": 0.31, "heat_gpu_temp": 0.16,
                 "fan_base": 3000, "fan_threshold": 56, "fan_slope": 120, "fan_max": 6300},
}

# --- other settings -------------------------------------------------------
MAX_FAN_RPM = 6200          # fan speed with the MAX fan profile
MAX_CPU_TEMP = 97           # above this the CPU throttles itself (like the real one)
FAN_STEP = 300              # fan can change at most this many rpm per second
LOAD_SPEED = 0.3            # how fast the load follows its target (0..1)
CPU_TEMP_SPEED = 0.12       # how fast the CPU temperature follows its target
GPU_TEMP_SPEED = 0.05       # GPU heats up and cools down more slowly

FAULTS = True               # deliberate faults (250 °C, gaps); False turns them off
FAULT_CHANCE = {            # chance per second
    "impossible_value": 0.003,
    "short_gap": 0.01,      # 1-3 s
    "long_gap": 0.002,      # 8-20 s
}


# --- small helpers ---------------------------------------------------------
def clamp(value, low, high):
    """Keep value between low and high."""
    return max(low, min(high, value))


def move_towards(value, target, speed):
    """Move value a part of the way to target (speed 0.1 = 10 % of the distance)."""
    return value + (target - value) * speed


class FakeLaptop:
    """Simulated laptop. Every call of next_second() makes one second of data."""

    def __init__(self, start_time, seed=None):
        self.rng = random.Random(seed)     # own random numbers (seed=None -> different every run)
        self.t = float(int(start_time))    # the second we will make next

        # settings (same starting values as POCETNE_POSTAVKE in obrada.py)
        self.mode = "BALANCED"
        self.fan_profile = "BALANCED"

        # physical state
        self.cpu_load = 5.0
        self.gpu_load = 0.0
        self.cpu_temp = 55.0
        self.gpu_temp = 40.0
        self.fan = 2000.0
        self.ram = 50.0

        # current segment
        self.segment = "idle"
        self.seconds_left = self.rng.randint(20, 40)   # short idle at the start

        # gaps: channel -> how many more seconds it sends nothing
        self.gaps = {}

    # =================== segments and events ===================
    def choose_next_segment(self):
        """After a heavy test usually idle (to see cooling), otherwise random."""
        if self.segment in HEAVY_SEGMENTS and self.rng.random() < 0.7:
            return "idle"
        return self.rng.choice(list(SEGMENTS))

    def start_next_segment(self):
        """Switch to a new segment and return the events that go with it."""
        events = []

        # sometimes change the performance mode
        if self.rng.random() < 0.35:
            new_mode = self.rng.choice(list(MODES))
            if new_mode != self.mode:
                self.mode = new_mode
                events.append(self.event("performance_profile_changed", {"value": new_mode}))

        # MAX fan: rarely switched on, more often switched off again
        chance = 0.5 if self.fan_profile == "MAX" else 0.15
        if self.rng.random() < chance:
            self.fan_profile = "BALANCED" if self.fan_profile == "MAX" else "MAX"
            events.append(self.event("fan_profile_changed", {"value": self.fan_profile}))

        # old workload stops, new one starts
        old_workload = SEGMENTS[self.segment]["workload"]
        self.segment = self.choose_next_segment()
        new_workload = SEGMENTS[self.segment]["workload"]

        if new_workload != old_workload:
            if old_workload != "NONE":
                events.append(self.event("workload_stopped", {"workload": old_workload.lower()}))
            if new_workload != "NONE":
                events.append(self.event("workload_started", {"workload": new_workload.lower()}))
                events.append(self.event("process_started", {"process": "stress.exe"}, delay=1))

        shortest, longest = SEGMENTS[self.segment]["duration"]
        self.seconds_left = self.rng.randint(shortest, longest)
        return events

    def event(self, event_type, extra, delay=0):
        """One event in part-3 format, e.g. event("fan_profile_changed", {"value": "MAX"})."""
        message = {"timestamp": self.t + delay, "type": event_type}
        message.update(extra)          # add the extra fields (value, workload, ...)
        return message

    # =================== physics ===================
    def update_load(self):
        """Load moves towards the segment target over a few seconds (ramp)."""
        target = SEGMENTS[self.segment]
        target_cpu = min(target["cpu"], MODES[self.mode]["max_cpu"])
        self.cpu_load = move_towards(self.cpu_load, target_cpu, LOAD_SPEED)
        self.gpu_load = move_towards(self.gpu_load, target["gpu"], LOAD_SPEED)

        # measured load = real load + noise
        cpu = self.cpu_load + self.rng.uniform(-4, 4)
        if self.segment == "browsing" and self.rng.random() < 0.25:
            cpu += 10                                       # small spikes while browsing
        gpu = self.gpu_load
        if gpu > 50:
            gpu -= self.rng.uniform(0, 2)                   # FurMark wobbles just below 100 %
        return clamp(cpu, 0, 100), clamp(gpu, 0, 100)

    def update_temperatures(self, cpu, gpu):
        """Temperatures move towards a target that depends on load and mode."""
        m = MODES[self.mode]
        extra_cooling = 5 if self.fan_profile == "MAX" else 0

        target_cpu_temp = 54 + m["heat_cpu"] * cpu + m["heat_gpu"] * gpu - extra_cooling
        target_cpu_temp = min(target_cpu_temp, MAX_CPU_TEMP)
        target_gpu_temp = 39 + 0.06 * cpu + m["heat_gpu_temp"] * gpu - extra_cooling / 2

        self.cpu_temp = move_towards(self.cpu_temp, target_cpu_temp, CPU_TEMP_SPEED)
        self.gpu_temp = move_towards(self.gpu_temp, target_gpu_temp, GPU_TEMP_SPEED)

    def update_fan(self):
        """Fan follows the CPU temperature, but changes at most FAN_STEP rpm per second."""
        if self.fan_profile == "MAX":
            target = MAX_FAN_RPM
        else:
            m = MODES[self.mode]
            target = m["fan_base"] + m["fan_slope"] * max(0, self.cpu_temp - m["fan_threshold"])
            target = min(target, m["fan_max"])
        self.fan += clamp(target - self.fan, -FAN_STEP, FAN_STEP)

    def update_other(self):
        """RAM drifts slowly, disk is usually low with an occasional burst."""
        self.ram = clamp(self.ram + self.rng.uniform(-1, 1), 35, 80)
        if self.rng.random() < 0.05:
            return self.rng.uniform(50, 300)
        return self.rng.uniform(2, 15)

    # =================== faults ===================
    def apply_faults(self, omen):
        """Sometimes break the OMEN values on purpose (cleaning must handle it)."""
        if not FAULTS:
            return
        if self.rng.random() < FAULT_CHANCE["impossible_value"]:
            omen["cpu_temp"] = 250.0
        if not self.gaps and self.rng.random() < FAULT_CHANCE["short_gap"]:
            channel = self.rng.choice(list(omen))
            self.gaps[channel] = self.rng.randint(1, 3)
        if not self.gaps and self.rng.random() < FAULT_CHANCE["long_gap"]:
            self.gaps["cpu_temp"] = self.rng.randint(8, 20)

    def count_down_gaps(self):
        for channel in list(self.gaps):
            self.gaps[channel] -= 1
            if self.gaps[channel] <= 0:
                del self.gaps[channel]

    # =================== one second ===================
    def next_second(self):
        """Return (samples, events) for one second and move time forward by 1 s."""
        events = []
        if self.seconds_left <= 0:
            events = self.start_next_segment()
        self.seconds_left -= 1

        cpu, gpu = self.update_load()
        self.update_temperatures(cpu, gpu)
        self.update_fan()
        disk = self.update_other()

        # values as the OMEN adapter would measure them (with a bit of noise)
        omen = {
            "cpu_temp": round(self.cpu_temp + self.rng.uniform(-0.5, 0.5), 1),
            "gpu_temp": round(self.gpu_temp + self.rng.uniform(-0.3, 0.3), 1),
            "fan_rpm": int(round(self.fan + self.rng.uniform(-50, 50), -1)),
        }
        self.apply_faults(omen)

        # messages in part-3 format
        t = self.t
        samples = [
            {"timestamp": t + 0.03, "source": "system-agent",
             "metrics": {"cpu_usage": round(cpu, 1), "ram_usage": round(self.ram, 1)}},
            {"timestamp": t + 0.05, "source": "system-agent", "metrics": {"gpu_usage": round(gpu, 1)}},
            {"timestamp": t + 0.07, "source": "system-agent", "metrics": {"disk_io": round(disk, 1)}},
        ]
        for i, (channel, value) in enumerate(omen.items()):
            if channel not in self.gaps:            # a channel in a gap sends nothing
                samples.append({"timestamp": t + 0.21 + i * 0.01, "source": "omen-adapter",
                                "metrics": {channel: value}})

        self.count_down_gaps()
        self.t += 1
        return samples, events


def generate_session(duration=600, start_time=1730000000.0, seed=1):
    """Whole session at once (for offline.py): returns (samples, events)."""
    laptop = FakeLaptop(start_time, seed)
    all_samples, all_events = [], []
    for _ in range(duration):
        samples, events = laptop.next_second()
        all_samples.extend(samples)
        all_events.extend(events)
    return all_samples, all_events
