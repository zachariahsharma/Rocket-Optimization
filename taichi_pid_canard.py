import os
import math
import json
import argparse
from dataclasses import dataclass
from typing import Tuple, List, Optional

# Third-party deps
try:
    import taichi as ti
except Exception as e:
    raise RuntimeError("Taichi is required. Install with 'pip install taichi' and retry.") from e

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    optuna.logging.disable_default_handler()
except Exception:
    optuna = None

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

# ----------------------------
# Material and geometry models
# ----------------------------
RHO_CARDBOARD      = 700.0
RHO_FIBERGLASS_LAM = 1850.0
RHO_POLYCARB       = 1200.0

# Defaults match optimization.py (can be overridden by JSON)
RADIUS_BODY_DEFAULT = 0.033
L_BODY_DEFAULT      = 0.80
NOSE_LEN_DEFAULT    = 0.20
T_CARD_DEFAULT      = 0.0025
T_FIB_DEFAULT       = 0.0015
T_NOSE_DEFAULT      = 0.0015

# Rear fins (trapezoid)
N_REAR   = 3
REAR_ROOT = 0.10; REAR_TIP = 0.05
REAR_SPAN_DEFAULT = 0.05
REAR_T_DEFAULT    = 0.003
REAR_POS  = 0.1

# Canards (forward fins)
N_CAN   = 3
CAN_ROOT = 0.06; CAN_TIP = 0.03
CAN_SPAN_DEFAULT = 0.03
CAN_T_DEFAULT    = 0.0025
CAN_POS_DEFAULT  = 0.50

EPOXY_EXTRA_DEFAULT = 0.02

# Motor and drag
BURN_TIME_S   = 0.90
MOTOR_DRY_KG  = 0.0555
POWER_OFF_CD_DEFAULT = 0.60
POWER_ON_CD_DEFAULT  = 0.55

# Control settings
DEFAULT_DELTA_MAX_DEG = 10.0
CLA_PER_RAD_DEFAULT   = 2.0 * math.pi  # typical small-angle lift slope per rad

G0 = 9.80665
RHO0 = 1.225
H_SCALE = 8500.0  # exponential density scale height (m)

@dataclass
class Comp:
    name: str
    m: float
    zc: float
    Icg: Tuple[float, float, float]

def _tube_I(m: float, ri: float, ro: float, L: float) -> Tuple[float, float, float]:
    Izz = 0.5 * m * (ro * ro + ri * ri)
    Ixx = Iyy = (1.0 / 12.0) * m * (3.0 * (ro * ro + ri * ri) + L * L)
    return (Ixx, Iyy, Izz)

def body_cardboard_fiberglass(z0: float, L: float, r_outer: float, t_card: float, t_fib: float) -> Comp:
    ri = r_outer - (t_card + t_fib)
    if ri <= 0:
        raise ValueError("Inner radius <= 0; reduce thickness or increase radius.")
    r1 = ri + t_card
    r2 = r1 + t_fib
    V_card = math.pi * (r1 * r1 - ri * ri) * L
    V_fib  = math.pi * (r2 * r2 - r1 * r1) * L
    m_card = RHO_CARDBOARD * V_card
    m_fib  = RHO_FIBERGLASS_LAM * V_fib
    I_card = _tube_I(m_card, ri, r1, L)
    I_fib  = _tube_I(m_fib,  r1, r2, L)
    m = m_card + m_fib
    zc = z0 + L / 2.0
    Ixx = I_card[0] + I_fib[0]
    Iyy = I_card[1] + I_fib[1]
    Izz = I_card[2] + I_fib[2]
    return Comp("body", m, zc, (Ixx, Iyy, Izz))

def hollow_cone_polycarb(z_base: float, L: float, r_base: float, t_wall: float) -> Comp:
    ro = r_base
    ri = max(ro - t_wall, 1e-6)
    V = (math.pi * L * (ro * ro - ri * ri)) / 3.0
    m = RHO_POLYCARB * V
    zc = z_base + L / 3.0
    r_mean = 0.5 * (ro + ri)
    Izz = 0.5 * m * (r_mean * r_mean)
    Ixx = Iyy = (1.0 / 12.0) * m * (3.0 * (r_mean * r_mean) + L * L)
    return Comp("nose", m, zc, (Ixx, Iyy, Izz))

def finset_fiberglass(name: str, n: int, z_le_root: float, root: float, tip: float, span: float, t: float, r_body_o: float) -> Comp:
    chord_avg = 0.5 * (root + tip)
    A_one = chord_avg * span
    m_one = A_one * t * RHO_FIBERGLASS_LAM
    m = n * m_one
    zc = z_le_root + 0.5 * root
    r_c = r_body_o + (2.0 / 3.0) * span
    Iplate = (1.0 / 12.0) * m_one * (chord_avg * chord_avg + span * span)
    Izz = n * (Iplate + m_one * r_c * r_c)
    Ixx = Iyy = n * Iplate
    return Comp(name, m, zc, (Ixx, Iyy, Izz))

def point_mass(name: str, m: float, zc: float) -> Comp:
    return Comp(name, m, zc, (0.0, 0.0, 0.0))

def combine(parts: List[Comp], epoxy_extra: float = 0.0):
    comps = parts[:]
    if epoxy_extra > 0.0:
        z_mid = sum(c.m * c.zc for c in comps) / max(sum(c.m for c in comps), 1e-9)
        comps.append(point_mass("epoxy", epoxy_extra, z_mid))
    M = sum(c.m for c in comps)
    z_cm = sum(c.m * c.zc for c in comps) / M
    Ixx = Iyy = Izz = 0.0
    for c in comps:
        dz = c.zc - z_cm
        Ixx += c.Icg[0] + c.m * (dz * dz)
        Iyy += c.Icg[1] + c.m * (dz * dz)
        Izz += c.Icg[2]
    return M, z_cm, (Ixx, Iyy, Izz)

def compute_mass_inertia_and_components(
    t_card: float,
    t_fib: float,
    t_nose: float,
    rear_span: float,
    can_span: float,
    can_pos: float,
    rear_t: float,
    can_t: float,
    epoxy_mass: float,
    radius_body: float,
    l_body: float,
    nose_len: float,
    rear_pos: float,
):
    body = body_cardboard_fiberglass(0.0, l_body, radius_body, t_card, t_fib)
    nose = hollow_cone_polycarb(l_body, nose_len, radius_body, t_nose)
    rear = finset_fiberglass("rear_fins", N_REAR, rear_pos, REAR_ROOT, REAR_TIP, rear_span, rear_t, radius_body)
    can  = finset_fiberglass("canards",  N_CAN,  can_pos,  CAN_ROOT,  CAN_TIP,  can_span,  can_t,  radius_body)
    total_mass, cm_wo_motor, inertias = combine([body, nose, rear, can], epoxy_extra=epoxy_mass)
    return total_mass, cm_wo_motor, inertias

def compute_motor_propellant_mass(
    grain_number: int = 3,
    grain_density: float = 1750.0,
    grain_outer_radius: float = 0.010,
    grain_initial_inner_radius: float = 0.004,
    grain_initial_height: float = 0.029,
) -> float:
    ro2 = grain_outer_radius * grain_outer_radius
    ri2 = grain_initial_inner_radius * grain_initial_inner_radius
    vol_per = math.pi * (ro2 - ri2) * grain_initial_height
    return grain_number * grain_density * vol_per

# ----------------------------
# Utility: .eng thrust loader
# ----------------------------

def load_eng_thrust_curve(path: str) -> Tuple[List[float], List[float]]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f".eng file not found: {path}")
    times: List[float] = []
    thrusts: List[float] = []
    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith(";"):
                continue
            parts = s.split()
            if len(parts) < 2:
                continue
            try:
                t = float(parts[0])
                F = float(parts[1])
            except Exception:
                continue
            times.append(t)
            thrusts.append(F)
    if len(times) == 0:
        # fallback to simple rectangle burn
        times = [0.0, BURN_TIME_S]
        thrusts = [80.0, 0.0]
    return times, thrusts

# -------------------------------------------
# Taichi simulation: 1D vertical with canards
# -------------------------------------------
@ti.data_oriented
class TaichiApogeeSim:
    def __init__(self, params: dict, target_apogee_m: float, dt: float = 0.002, max_time_s: float = 20.0):
        self.params = params
        self.target = float(target_apogee_m)
        self.dt = float(dt)
        self.max_time = float(max_time_s)

        # Extract parameters
        t_card = float(params.get("t_card", T_CARD_DEFAULT))
        t_fib  = float(params.get("t_fib",  T_FIB_DEFAULT))
        t_nose = float(params.get("t_nose", T_NOSE_DEFAULT))
        rear_span = float(params.get("rear_span", REAR_SPAN_DEFAULT))
        can_span  = float(params.get("can_span",  CAN_SPAN_DEFAULT))
        rear_t    = float(params.get("rear_t",    REAR_T_DEFAULT))
        can_t     = float(params.get("can_t",     CAN_T_DEFAULT))
        can_pos   = float(params.get("can_pos",   CAN_POS_DEFAULT))
        power_off_cd = float(params.get("power_off_cd", POWER_OFF_CD_DEFAULT))
        power_on_cd  = float(params.get("power_on_cd",  POWER_ON_CD_DEFAULT))
        epoxy_mass = float(params.get("epoxy_mass", EPOXY_EXTRA_DEFAULT))
        radius_body = float(params.get("radius_body", RADIUS_BODY_DEFAULT))
        l_body = float(params.get("l_body", L_BODY_DEFAULT))
        nose_len = float(params.get("nose_len", NOSE_LEN_DEFAULT))

        # Mass properties (dry w/o motor)
        dry_mass_wo_motor, _, _ = compute_mass_inertia_and_components(
            t_card, t_fib, t_nose, rear_span, can_span, can_pos, rear_t, can_t, epoxy_mass, radius_body, l_body, nose_len, REAR_POS
        )
        self.structural_mass = float(dry_mass_wo_motor)
        self.radius_body = radius_body
        self.area_ref = math.pi * radius_body * radius_body
        self.cd_off = power_off_cd
        self.cd_on  = power_on_cd

        # Canard aero model
        self.can_chord_avg = 0.5 * (CAN_ROOT + CAN_TIP)
        self.can_area_total = N_CAN * (self.can_chord_avg * can_span)
        self.delta_max_rad = math.radians(float(os.environ.get("CONTROL_DELTA_DEG", str(DEFAULT_DELTA_MAX_DEG))))
        self.cla_per_rad = float(os.environ.get("CONTROL_CLA_PER_RAD", str(CLA_PER_RAD_DEFAULT)))
        # We convert canard deflection into added drag coefficient empirically
        # Cd_extra = k_canard * |delta|, tuned during PID search if desired
        self.k_canard = float(os.environ.get("CANARD_CD_PER_RAD", "0.8"))

        # Motor propellant
        self.prop_mass = compute_motor_propellant_mass()
        self.mdot = self.prop_mass / max(BURN_TIME_S, 1e-6)

        # Thrust curve
        eng_path = os.path.join(os.path.dirname(__file__), "Cesaroni_68F79-13A.eng")
        self.eng_times, self.eng_thrust = load_eng_thrust_curve(eng_path)

        # Taichi init
        ti.init(arch=ti.cpu)
        self.max_steps = int(self.max_time / self.dt) + 5

        # Fields
        self.z = ti.field(dtype=ti.f64, shape=self.max_steps)
        self.v = ti.field(dtype=ti.f64, shape=self.max_steps)
        self.a = ti.field(dtype=ti.f64, shape=self.max_steps)
        self.t = ti.field(dtype=ti.f64, shape=self.max_steps)
        self.delta = ti.field(dtype=ti.f64, shape=self.max_steps)
        self.mass = ti.field(dtype=ti.f64, shape=self.max_steps)
        self.cd_eff = ti.field(dtype=ti.f64, shape=self.max_steps)

        # PID internal state (scalar fields)
        self.err_int = ti.field(dtype=ti.f64, shape=())
        self.err_prev = ti.field(dtype=ti.f64, shape=())

        # Thrust table fields
        self.M = len(self.eng_times)
        self.thr_t = ti.field(dtype=ti.f64, shape=self.M)
        self.thr_F = ti.field(dtype=ti.f64, shape=self.M)
        for i, (tt, FF) in enumerate(zip(self.eng_times, self.eng_thrust)):
            self.thr_t[i] = float(tt)
            self.thr_F[i] = float(FF)

        # Scalars
        self.struct_mass_ti = ti.field(dtype=ti.f64, shape=())
        self.struct_mass_ti[None] = self.structural_mass
        self.delta_max = ti.field(dtype=ti.f64, shape=())
        self.delta_max[None] = self.delta_max_rad
        self.area_ref_ti = ti.field(dtype=ti.f64, shape=())
        self.area_ref_ti[None] = self.area_ref
        self.cd_on_ti = ti.field(dtype=ti.f64, shape=())
        self.cd_on_ti[None] = self.cd_on
        self.cd_off_ti = ti.field(dtype=ti.f64, shape=())
        self.cd_off_ti[None] = self.cd_off
        self.k_canard_ti = ti.field(dtype=ti.f64, shape=())
        self.k_canard_ti[None] = self.k_canard
        self.target_ti = ti.field(dtype=ti.f64, shape=())
        self.target_ti[None] = self.target

    @ti.func
    def _rho(self, z: float) -> float:
        return RHO0 * ti.exp(-ti.max(0.0, z) / H_SCALE)

    @ti.func
    def _thrust_interp(self, t: float) -> float:
        # linear interpolation over thrust table without early returns
        val = 0.0
        last_idx = self.M - 1
        cond_lo = t <= self.thr_t[0]
        cond_hi = t >= self.thr_t[last_idx]
        if cond_lo:
            val = self.thr_F[0]
        else:
            if cond_hi:
                val = 0.0
            else:
                idx = 0
                for j in range(self.M - 1):
                    if t >= self.thr_t[j] and t < self.thr_t[j + 1]:
                        idx = j
                t0 = self.thr_t[idx]
                t1 = self.thr_t[idx + 1]
                F0 = self.thr_F[idx]
                F1 = self.thr_F[idx + 1]
                w = (t - t0) / ti.max(1e-9, (t1 - t0))
                val = F0 * (1.0 - w) + F1 * w
        return val

    @ti.kernel
    def simulate(self, Kp: float, Ki: float, Kd: float) -> int:
        # returns steps run
        self.err_int[None] = 0.0
        self.err_prev[None] = 0.0
        self.z[0] = 0.0
        self.v[0] = 0.0
        self.a[0] = 0.0
        self.t[0] = 0.0
        self.mass[0] = self.struct_mass_ti[None] + MOTOR_DRY_KG + self.prop_mass
        self.delta[0] = 0.0
        self.cd_eff[0] = self.cd_on_ti[None]

        steps_run = 0
        for i in range(1, self.max_steps):
            t = i * self.dt
            self.t[i] = t
            # mass decay during burn
            prop_left = ti.max(0.0, self.prop_mass - self.mdot * t)
            m = self.struct_mass_ti[None] + MOTOR_DRY_KG + prop_left
            self.mass[i] = m

            # aerodynamics
            rho = self._rho(self.z[i - 1])
            cd_base = self.cd_on_ti[None] if t <= BURN_TIME_S else self.cd_off_ti[None]

            # predicted apogee (ballistic, no drag)
            z_pred = self.z[i - 1] + (self.v[i - 1] * self.v[i - 1]) / (2.0 * G0)
            err = self.target_ti[None] - z_pred
            derr = (err - self.err_prev[None]) / self.dt
            self.err_int[None] = ti.min(ti.max(self.err_int[None] + err * self.dt, -2000.0), 2000.0)

            # PID -> desired canard deflection magnitude
            u = Kp * err + Ki * self.err_int[None] + Kd * derr
            u = ti.max(0.0, u)  # only add drag when predicting overshoot (err>0)
            delta_cmd = ti.min(self.delta_max[None], ti.abs(u))
            self.delta[i] = delta_cmd

            cd = cd_base + self.k_canard_ti[None] * ti.abs(delta_cmd)
            self.cd_eff[i] = cd

            v_prev = self.v[i - 1]
            V = ti.abs(v_prev)
            Drag = 0.5 * rho * V * V * cd * self.area_ref_ti[None]
            Thrust = self._thrust_interp(t)

            Fz = Thrust - Drag - m * G0
            a = Fz / ti.max(m, 1e-6)
            self.a[i] = a

            # integrate (semi-implicit Euler)
            v = v_prev + a * self.dt
            z = self.z[i - 1] + v * self.dt
            self.v[i] = v
            self.z[i] = z

            steps_run = i + 1
            self.err_prev[None] = err

        return steps_run

    def run(self, Kp: float, Ki: float, Kd: float):
        steps = self.simulate(Kp, Ki, Kd)
        z_apogee = 0.0
        for i in range(steps):
            if self.z[i] > z_apogee:
                z_apogee = float(self.z[i])
        return z_apogee, steps

# ----------------------------
# PID tuning via Optuna
# ----------------------------

def tune_pid(params: dict, target_m: float, trials: int = 60, seed: int = 42, dt: float = 0.002, max_time_s: float = 20.0):
    if optuna is None:
        raise RuntimeError("Optuna is required for PID tuning. Install with 'pip install optuna'.")

    sim = TaichiApogeeSim(params, target_m, dt=dt, max_time_s=max_time_s)

    def objective(trial: optuna.trial.Trial) -> float:
        Kp = trial.suggest_float("Kp", 0.0, 2.0)
        Ki = trial.suggest_float("Ki", 0.0, 1.0)
        Kd = trial.suggest_float("Kd", 0.0, 1.0)
        # Optionally tune canard drag scaling as well
        k_canard = trial.suggest_float("k_canard", 0.1, 2.0)
        sim.k_canard_ti[None] = k_canard
        z_apogee, _ = sim.run(Kp, Ki, Kd)
        err = z_apogee - target_m
        # Strong penalty for overshoot (positive err)
        loss = (abs(err)) + 10.0 * max(0.0, err)
        # small regularization to prefer smaller gains
        loss += 0.01 * (Kp + Ki + Kd)
        return float(loss)

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=trials)

    best = study.best_trial
    return {
        "best_loss": float(best.value),
        "Kp": float(best.params["Kp"]),
        "Ki": float(best.params["Ki"]),
        "Kd": float(best.params["Kd"]),
        "k_canard": float(best.params["k_canard"]),
    }

# ----------------------------
# Helpers
# ----------------------------

def load_params_json(path: Optional[str]) -> dict:
    if path is None:
        return {}
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Parameters file not found: {path}")
    with open(path, "r") as f:
        data = json.load(f)
    return data.get("best_params", data)

# ----------------------------
# CLI
# ----------------------------

def main():
    parser = argparse.ArgumentParser(description="Taichi-based rocket apogee PID tuning with canard drag control")
    parser.add_argument("--params-json", type=str, default=os.path.join(os.path.dirname(__file__), "best_params.json"), help="Path to params JSON (uses optimization.py output format)")
    parser.add_argument("--target", type=float, required=True, help="Target apogee altitude in meters")
    parser.add_argument("--trials", type=int, default=60, help="Optuna trials for PID tuning")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--dt", type=float, default=0.002, help="Simulation timestep (s)")
    parser.add_argument("--tmax", type=float, default=20.0, help="Max sim time (s)")
    parser.add_argument("--plot", action="store_true", help="Plot altitude and control history (requires matplotlib)")
    parser.add_argument("--run-only", action="store_true", help="Skip tuning; run with provided gains from --gains-json")
    parser.add_argument("--gains-json", type=str, default=None, help="Path to JSON with gains {Kp,Ki,Kd,k_canard}")
    args = parser.parse_args()

    params = load_params_json(args.params_json)

    if args.run_only:
        if args.gains_json is None:
            raise ValueError("--run-only requires --gains-json")
        with open(args.gains_json, "r") as f:
            gj = json.load(f)
        Kp = float(gj.get("Kp", 0.5))
        Ki = float(gj.get("Ki", 0.0))
        Kd = float(gj.get("Kd", 0.0))
        k_canard = float(gj.get("k_canard", 0.8))
        sim = TaichiApogeeSim(params, args.target, dt=args.dt, max_time_s=args.tmax)
        sim.k_canard_ti[None] = k_canard
        z_apogee, steps = sim.run(Kp, Ki, Kd)
        print(f"Apogee: {z_apogee:.3f} m | steps: {steps}")
        if args.plot and plt is not None:
            t = [sim.t[i] for i in range(steps)]
            z = [sim.z[i] for i in range(steps)]
            d = [sim.delta[i] for i in range(steps)]
            fig, ax = plt.subplots(2, 1, sharex=True)
            ax[0].plot(t, z)
            ax[0].axhline(args.target, color='r', linestyle='--', label='target')
            ax[0].set_ylabel('Altitude (m)')
            ax[0].legend()
            ax[1].plot(t, [float(x) * 180.0 / math.pi for x in d])
            ax[1].set_ylabel('Delta (deg)')
            ax[1].set_xlabel('Time (s)')
            plt.show()
        return

    # Tune PID
    best = tune_pid(params, args.target, trials=args.trials, seed=args.seed, dt=args.dt, max_time_s=args.tmax)
    print("Best PID gains:")
    print(json.dumps(best, indent=2))

    # Save gains
    gains_out = os.path.join(os.path.dirname(__file__), "pid_gains.json")
    try:
        with open(gains_out, "w") as f:
            json.dump(best, f, indent=2)
        print(f"Saved gains to: {gains_out}")
    except Exception as e:
        print(f"Failed to save gains: {e}")

    # Run with best gains once and optionally plot
    sim = TaichiApogeeSim(params, args.target, dt=args.dt, max_time_s=args.tmax)
    sim.k_canard_ti[None] = best["k_canard"]
    z_apogee, steps = sim.run(best["Kp"], best["Ki"], best["Kd"])
    print(f"Apogee with tuned gains: {z_apogee:.3f} m (target {args.target:.3f} m)")
    if args.plot and plt is not None:
        t = [sim.t[i] for i in range(steps)]
        z = [sim.z[i] for i in range(steps)]
        d = [sim.delta[i] for i in range(steps)]
        fig, ax = plt.subplots(2, 1, sharex=True)
        ax[0].plot(t, z)
        ax[0].axhline(args.target, color='r', linestyle='--', label='target')
        ax[0].set_ylabel('Altitude (m)')
        ax[0].legend()
        ax[1].plot(t, [float(x) * 180.0 / math.pi for x in d])
        ax[1].set_ylabel('Delta (deg)')
        ax[1].set_xlabel('Time (s)')
        plt.show()

if __name__ == "__main__":
    main() 