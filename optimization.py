from rocketpy import Environment, Flight, Rocket, SolidMotor
import math
from dataclasses import dataclass
from typing import Tuple, List, Optional, Any
import os
import optuna
from tqdm.auto import tqdm
optuna.logging.set_verbosity(optuna.logging.ERROR)
optuna.logging.disable_default_handler()
import json
import sys
import math
import threading
try:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
except Exception:
    plt = None
    Polygon = None

# ====== MATERIAL MODELS (tweak to match your layup) ======
RHO_CARDBOARD      = 700.0        # kg/m^3
RHO_FIBERGLASS_LAM = 1850.0       # kg/m^3 (solid laminate)
RHO_POLYCARB       = 1200.0       # kg/m^3

# ====== GEOMETRY (TODO: put your real numbers) ======
RADIUS_BODY = 0.033               # m (outer radius)
L_BODY      = 0.80                # m straight body section
NOSE_LEN    = 0.20                # m (cone length)
T_CARD      = 0.0025              # m cardboard thickness
T_FIB       = 0.0015              # m fiberglass skin thickness
T_NOSE      = 0.0015              # m polycarbonate wall thickness

# Rear fins (trapezoid dims approximate plate mass model)
N_REAR = 3
REAR_ROOT = 0.10; REAR_TIP = 0.05; REAR_SPAN = 0.05; REAR_T = 0.003
REAR_POS  = 0.1  # RocketPy fin 'position' ~ leading-edge root z (from tail)

# Canards (forward fins)
N_CAN = 3
CAN_ROOT = 0.06; CAN_TIP = 0.03; CAN_SPAN = 0.03; CAN_T = 0.0025
CAN_POS  = 0.50

# Optional glue/epoxy estimate (kg). Set to 0 if unknown.
EPOXY_EXTRA = 0.02

# ================= MASS/INERTIA HELPERS =================
@dataclass
class Comp:
    name: str
    m: float
    zc: float                    # centroid along axis (m), tail->nose
    Icg: Tuple[float,float,float]# (Ixx,Iyy,Izz) about its own centroid

def _tube_I(m, ri, ro, L):
    Izz = 0.5*m*(ro**2 + ri**2)
    Ixx = Iyy = (1/12)*m*(3*(ro**2 + ri**2) + L**2)
    return (Ixx, Iyy, Izz)

def body_cardboard_fiberglass(z0, L, r_outer, t_card, t_fib) -> Comp:
    ri = r_outer - (t_card + t_fib)
    assert ri > 0, "Inner radius <= 0; reduce thickness or increase radius."
    r1 = ri + t_card
    r2 = r1 + t_fib
    V_card = math.pi*(r1*r1 - ri*ri)*L
    V_fib  = math.pi*(r2*r2 - r1*r1)*L
    m_card = RHO_CARDBOARD * V_card
    m_fib  = RHO_FIBERGLASS_LAM * V_fib
    I_card = _tube_I(m_card, ri, r1, L)
    I_fib  = _tube_I(m_fib,  r1, r2, L)
    m = m_card + m_fib
    zc = z0 + L/2
    Ixx = I_card[0] + I_fib[0]
    Iyy = I_card[1] + I_fib[1]
    Izz = I_card[2] + I_fib[2]
    return Comp("body", m, zc, (Ixx, Iyy, Izz))

def hollow_cone_polycarb(z_base, L, r_base, t_wall) -> Comp:
    ro = r_base
    ri = max(ro - t_wall, 1e-6)
    V = (math.pi * L * (ro**2 - ri**2))/3.0
    m = RHO_POLYCARB * V
    # thin cone centroid ≈ L/3 from base
    zc = z_base + L/3
    r_mean = 0.5*(ro + ri)
    Izz = 0.5*m*(r_mean**2)
    Ixx = Iyy = (1/12)*m*(3*(r_mean**2) + L**2)
    return Comp("nose", m, zc, (Ixx, Iyy, Izz))

def finset_fiberglass(name, n, z_le_root, root, tip, span, t, r_body_o) -> Comp:
    # mass by rectangular planform approx (use average chord)
    chord_avg = 0.5*(root + tip)
    A_one = chord_avg * span
    m_one = A_one * t * RHO_FIBERGLASS_LAM
    m = n * m_one
    # centroid ~ LE + 0.5*root along z (good enough for inertia shift)
    zc = z_le_root + 0.5*root
    # distance to axis: body radius + 2/3 span (thin plate)
    r_c = r_body_o + (2.0/3.0)*span
    Iplate = (1/12)*m_one*(chord_avg**2 + span**2)
    Izz = n*(Iplate + m_one*r_c*r_c)
    Ixx = Iyy = n*Iplate
    return Comp(name, m, zc, (Ixx, Iyy, Izz))

def point_mass(name, m, zc) -> Comp:
    return Comp(name, m, zc, (0.0,0.0,0.0))

def combine(parts: List[Comp], epoxy_extra=0.0):
    comps = parts[:]
    if epoxy_extra > 0:
        # put epoxy at mass-weighted mid-point
        z_mid = sum(c.m*c.zc for c in comps)/max(sum(c.m for c in comps), 1e-9)
        comps.append(point_mass("epoxy", epoxy_extra, z_mid))

    M = sum(c.m for c in comps)
    z_cm = sum(c.m*c.zc for c in comps)/M
    Ixx = Iyy = Izz = 0.0
    for c in comps:
        dz = c.zc - z_cm
        Ixx += c.Icg[0] + c.m*(dz*dz)
        Iyy += c.Icg[1] + c.m*(dz*dz)
        Izz += c.Icg[2]                 # shift along z doesn't change Izz
    return M, z_cm, (Ixx, Iyy, Izz)

# ================= BUILD PARTS & TOTALS =================
TOTAL_LEN = L_BODY + NOSE_LEN

# Switch to Optuna-driven optimization rather than a single baseline run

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


def build_flight(
    t_card: float,
    t_fib: float,
    t_nose: float,
    rear_span: float,
    can_span: float,
    can_pos: float,
    rear_t: float,
    can_t: float,
    power_off_cd: float,
    power_on_cd: float,
    epoxy_mass: float,
    radius_body: float,
    l_body: float,
    nose_len: float,
    rear_pos: float,
) -> Flight:
    total_mass, cm_wo_motor, (I11, I22, I33) = compute_mass_inertia_and_components(
        t_card, t_fib, t_nose, rear_span, can_span, can_pos, rear_t, can_t, epoxy_mass, radius_body, l_body, nose_len, rear_pos
    )

    env = Environment(latitude=37.2, longitude=-121.8, elevation=30)
    env.set_date((2025, 1, 1, 12))
    env.set_atmospheric_model(type="standard_atmosphere")

    eng_path = os.path.join(os.path.dirname(__file__), "Cesaroni_68F79-13A.eng")

    solid = SolidMotor(
        thrust_source=eng_path,
        burn_time=0.90,                    # s
        dry_mass=0.0555,                   # kg (burnout)
        dry_inertia=(8.38e-5, 8.38e-5, 3.93e-6),
        nozzle_radius=0.008,
        throat_radius=0.0025,
        nozzle_position=0.0,
        coordinate_system_orientation="nozzle_to_combustion_chamber",
        grain_number=3,
        grain_density=1750,
        grain_outer_radius=0.010,
        grain_initial_inner_radius=0.004,
        grain_initial_height=0.029,
        grain_separation=0.002,
        grains_center_of_mass_position=0.070,
        center_of_dry_mass_position=0.066,
    )

    rocket = Rocket(
        radius=radius_body,
        mass=total_mass,
        inertia=(I11, I22, I33),
        power_off_drag=power_off_cd,               # constant Cd
        power_on_drag=power_on_cd,
        center_of_mass_without_motor=cm_wo_motor,
        coordinate_system_orientation="tail_to_nose",
    )

    rocket.add_motor(solid, position=0.0)  # motor nozzle at tail

    # Nose cone (von Karman) – RocketPy geometry for aero only (mass already accounted)
    TOTAL_LEN_LOCAL = l_body + nose_len
    rocket.add_nose(length=nose_len, kind="vonKarman", position=TOTAL_LEN_LOCAL - nose_len)

    # Aft fins (aero only; mass already in our model)
    rocket.add_trapezoidal_fins(
        n=N_REAR,
        root_chord=REAR_ROOT,
        tip_chord=REAR_TIP,
        span=rear_span,
        position=rear_pos,
        cant_angle=0.0,
    )

    # Forward fins / canards (aero only)
    rocket.add_trapezoidal_fins(
        n=N_CAN,
        root_chord=CAN_ROOT,
        tip_chord=CAN_TIP,
        span=can_span,
        position=can_pos,
        cant_angle=0.0,
    )

    # TARC requires ≥ 6 ft launch guidance
    flight = Flight(rocket=rocket, environment=env, rail_length=1.83, inclination=90, heading=90)
    return flight


def objective(trial: optuna.trial.Trial) -> float:
    # Structural thicknesses
    t_card = trial.suggest_float("t_card", 0.0015, 0.0040)
    t_fib  = trial.suggest_float("t_fib",  0.0010, 0.0025)
    t_nose = trial.suggest_float("t_nose", 0.0010, 0.0030)

    # Fin geometry (span) and thickness for mass model
    rear_span = trial.suggest_float("rear_span", 0.040, 0.070)
    can_span  = trial.suggest_float("can_span",  0.020, 0.050)
    rear_t    = trial.suggest_float("rear_t",    0.0020, 0.0045)
    can_t     = trial.suggest_float("can_t",     0.0020, 0.0035)

    # Canard axial position on body
    can_pos = trial.suggest_float("can_pos", 0.30, 0.65)

    # Aerodynamic drag coefficients
    power_off_cd = trial.suggest_float("power_off_cd", 0.45, 0.75)
    power_on_cd  = trial.suggest_float("power_on_cd",  0.45, 0.70)

    # Glue/epoxy mass
    epoxy_mass = trial.suggest_float("epoxy_mass", 0.0, 0.05)

    # Rocket parameters
    radius_body = trial.suggest_float("radius_body", 0.025, 0.045)
    l_body = trial.suggest_float("l_body", 0.60, 1.00)
    nose_len = trial.suggest_float("nose_len", 0.15, 0.35)
    rear_pos = REAR_ROOT  # force rear fin leading edge flush at rear_root

    try:
        flight = build_flight(
            t_card, t_fib, t_nose,
            rear_span, can_span, can_pos,
            rear_t, can_t,
            power_off_cd, power_on_cd,
            epoxy_mass,
            radius_body, l_body, nose_len, rear_pos
        )
        apogee_m = float(getattr(flight, "apogee", 0.0))
        if not math.isfinite(apogee_m) or apogee_m <= 0:
            raise ValueError("Invalid apogee")
        # Stability bounds and penalty (target band: 1.0 to 2.0 calibers)
        min_sm, max_sm = _extract_stability_bounds(flight)
        trial.set_user_attr("stab_min_c", min_sm)
        trial.set_user_attr("stab_max_c", max_sm)
        weight = float(os.environ.get("STABILITY_PENALTY", "100"))
        penalty = 0.0
        if min_sm is not None:
            penalty += max(0.0, 1.0 - float(min_sm)) * weight
        if max_sm is not None:
            penalty += max(0.0, float(max_sm) - 2.0) * weight
        # TARC constraints
        total_length_m = l_body + nose_len
        od_m = 2.0 * radius_body
        # Estimate liftoff mass ~ dry mass + motor propellant + motor dry mass
        prop_mass = compute_motor_propellant_mass()
        liftoff_mass = (compute_mass_inertia_and_components(
            t_card, t_fib, t_nose, rear_span, can_span, can_pos, rear_t, can_t,
            epoxy_mass, radius_body, l_body, nose_len, rear_pos
        )[0] + prop_mass + 0.0555)
        trial.set_user_attr("total_length_m", total_length_m)
        trial.set_user_attr("od_m", od_m)
        trial.set_user_attr("liftoff_mass_kg", liftoff_mass)
        # Control authority proxy (max angular accel from canards at max-q)
        _, cm_tmp, (I11_tmp, I22_tmp, I33_tmp) = compute_mass_inertia_and_components(
            t_card, t_fib, t_nose, rear_span, can_span, can_pos, rear_t, can_t,
            epoxy_mass, radius_body, l_body, nose_len, rear_pos
        )
        ctrl_alpha = _compute_control_authority_alpha_rad_s2(
            flight, radius_body, l_body, nose_len, can_pos, can_span, I22_tmp, cm_tmp
        )
        trial.set_user_attr("ctrl_alpha", ctrl_alpha)
        ctrl_w = float(os.environ.get("CONTROL_WEIGHT", "0.0"))
        ctrl_term = (ctrl_alpha or 0.0) * ctrl_w
        # Penalties: length >= 0.65 m, OD >= 0.047 m, liftoff mass <= 0.65 kg
        tarc_w = float(os.environ.get("TARC_PENALTY", "1000"))
        penalty += max(0.0, 0.65 - total_length_m) * tarc_w * 100.0  # scale meters to cm-equivalent
        penalty += max(0.0, 0.047 - od_m) * tarc_w * 100.0
        penalty += max(0.0, liftoff_mass - 0.65) * tarc_w * 100.0
        return apogee_m + ctrl_term - penalty
    except Exception:
        # Infeasible/failed simulations are penalized
        return -1.0


def _extract_stability_bounds(flight: Flight) -> Tuple[Optional[float], Optional[float]]:
	candidates = (
		"stability_margin",
		"static_margin",
		"stability_margins",
	)
	def _series_from_obj(obj: Any) -> Optional[List[float]]:
		# Function-like: has attribute 'y'
		if hasattr(obj, "y"):
			y = getattr(obj, "y")
			try:
				vals = [float(v) for v in y if v is not None and math.isfinite(float(v))]
				return vals if vals else None
			except Exception:
				return None
		# Dict with y/values
		if isinstance(obj, dict):
			inner = obj.get("y", obj.get("values"))
			if inner is not None:
				return _series_from_obj(inner)
		# List/tuple possibly of pairs
		if isinstance(obj, (list, tuple)):
			if len(obj) == 0:
				return None
			first = obj[0]
			try:
				if isinstance(first, (list, tuple)) and len(first) >= 2:
					vals = [float(x[1]) for x in obj if x is not None]
				else:
					vals = [float(x) for x in obj if x is not None]
				vals = [v for v in vals if math.isfinite(v)]
				return vals if vals else None
			except Exception:
				return None
		# Scalar: only attempt numeric primitives or numeric strings
		if isinstance(obj, (int, float)):
			fv = float(obj)
			return [fv] if math.isfinite(fv) else None
		if isinstance(obj, str):
			try:
				fv = float(obj.strip())
				return [fv] if math.isfinite(fv) else None
			except Exception:
				return None
		return None
	# First, use Flight's direct numeric bounds if available
	min_attr = getattr(flight, "min_stability_margin", None)
	max_attr = getattr(flight, "max_stability_margin", None)
	min_sm = None
	max_sm = None
	for v, assign in ((min_attr, "min"), (max_attr, "max")):
		try:
			fv = float(v) if v is not None else float("nan")
			if math.isfinite(fv):
				if assign == "min":
					min_sm = fv
				else:
					max_sm = fv
		except Exception:
			pass
	if min_sm is not None or max_sm is not None:
		return (min_sm, max_sm)
	# Fall back to series-based parsing
	series: Optional[List[float]] = None
	for attr in candidates:
		val: Any = getattr(flight, attr, None)
		if val is None:
			continue
		series = _series_from_obj(val)
		if series:
			break
	# Fallback to rocket scalar
	if not series and hasattr(flight, "rocket"):
		for attr in ("static_margin", "stability_margin"):
			val = getattr(flight.rocket, attr, None)
			series = _series_from_obj(val)
			if series:
				break
	if not series:
		return None, None
	return (min(series), max(series))


def _extract_series(flight: Flight, names: List[str]) -> Optional[List[float]]:
	for name in names:
		val = getattr(flight, name, None)
		if val is None:
			continue
		series = None
		try:
			# Reuse stability extractor's inner function via simple conversion
			def to_series(obj: Any) -> Optional[List[float]]:
				if hasattr(obj, "y"):
					try:
						vals = [float(v) for v in getattr(obj, "y") if v is not None and math.isfinite(float(v))]
						return vals if vals else None
					except Exception:
						return None
				if isinstance(obj, dict):
					inner = obj.get("y", obj.get("values"))
					return to_series(inner) if inner is not None else None
				if isinstance(obj, (list, tuple)):
					if not obj:
						return None
					first = obj[0]
					try:
						if isinstance(first, (list, tuple)) and len(first) >= 2:
							vals = [float(x[1]) for x in obj if x is not None]
						else:
							vals = [float(x) for x in obj if x is not None]
						vals = [v for v in vals if math.isfinite(v)]
						return vals if vals else None
					except Exception:
						return None
				if isinstance(obj, (int, float)):
					fv = float(obj)
					return [fv] if math.isfinite(fv) else None
				if isinstance(obj, str):
					try:
						fv = float(obj.strip())
						return [fv] if math.isfinite(fv) else None
					except Exception:
						return None
				return None
			series = to_series(val)
		except Exception:
			series = None
		if series:
			return series
	return None


def _compute_control_authority_alpha_rad_s2(
	flight: Flight,
	radius_body: float,
	l_body: float,
	nose_len: float,
	can_pos: float,
	can_span: float,
	Iyy: float,
	cm_wo_motor: float,
) -> Optional[float]:
	# Try dynamic pressure series directly
	q_series = _extract_series(flight, ["dynamic_pressure"])
	if not q_series:
		# Rebuild from density and speed if available
		rho_series = _extract_series(flight, ["air_density", "density"])
		v_series = _extract_series(flight, ["speed", "free_stream_speed", "velocity"])
		if rho_series and v_series and len(rho_series) == len(v_series):
			try:
				q_series = [0.5 * r * (v*v) for r, v in zip(rho_series, v_series)]
			except Exception:
				q_series = None
	if not q_series:
		# Fallback to a single max dynamic pressure attribute if present
		for attr in ("max_dynamic_pressure", "maximum_dynamic_pressure"):
			val = getattr(flight, attr, None)
			if val is None:
				continue
			try:
				q = float(val)
				if math.isfinite(q) and q > 0:
					q_series = [q]
					break
			except Exception:
				continue
	if not q_series:
		return None
	q_max = max(q_series)
	# Canard aero geometry
	chord_avg = 0.5 * (CAN_ROOT + CAN_TIP)
	area_one = chord_avg * can_span
	S_can_total = N_CAN * area_one
	z_can_centroid = can_pos + 0.5 * CAN_ROOT
	r_arm = abs(z_can_centroid - cm_wo_motor)
	if Iyy <= 0 or S_can_total <= 0 or r_arm <= 0:
		return None
	CLA_PER_RAD = float(os.environ.get("CONTROL_CLA_PER_RAD", str(2.0 * math.pi)))
	delta_deg = float(os.environ.get("CONTROL_DELTA_DEG", "10.0"))
	delta_rad = math.radians(delta_deg)
	try:
		alpha = (q_max * S_can_total * CLA_PER_RAD * delta_rad * r_arm) / Iyy
		return float(alpha) if math.isfinite(alpha) else None
	except Exception:
		return None


def _build_rocket_from_params_for_render(params: dict) -> Rocket:
    # Extract parameters with fallbacks
    t_card = float(params.get("t_card", T_CARD))
    t_fib  = float(params.get("t_fib",  T_FIB))
    t_nose = float(params.get("t_nose", T_NOSE))

    rear_span = float(params.get("rear_span", REAR_SPAN))
    can_span  = float(params.get("can_span",  CAN_SPAN))
    rear_t    = float(params.get("rear_t",    REAR_T))
    can_t     = float(params.get("can_t",     CAN_T))

    can_pos = float(params.get("can_pos", CAN_POS))

    power_off_cd = float(params.get("power_off_cd", 0.60))
    power_on_cd  = float(params.get("power_on_cd",  0.55))

    epoxy_mass = float(params.get("epoxy_mass", EPOXY_EXTRA))

    # Rocket parameters
    radius_body = float(params.get("radius_body", RADIUS_BODY))
    l_body = float(params.get("l_body", L_BODY))
    nose_len = float(params.get("nose_len", NOSE_LEN))
    rear_pos = REAR_ROOT

    total_mass, cm_wo_motor, (I11, I22, I33) = compute_mass_inertia_and_components(
        t_card, t_fib, t_nose, rear_span, can_span, can_pos, rear_t, can_t, epoxy_mass, radius_body, l_body, nose_len, rear_pos
    )

    eng_path = os.path.join(os.path.dirname(__file__), "Cesaroni_68F79-13A.eng")

    solid = SolidMotor(
        thrust_source=eng_path,
        burn_time=0.90,
        dry_mass=0.0555,
        dry_inertia=(8.38e-5, 8.38e-5, 3.93e-6),
        nozzle_radius=0.008,
        throat_radius=0.0025,
        nozzle_position=0.0,
        coordinate_system_orientation="nozzle_to_combustion_chamber",
        grain_number=3,
        grain_density=1750,
        grain_outer_radius=0.010,
        grain_initial_inner_radius=0.004,
        grain_initial_height=0.029,
        grain_separation=0.002,
        grains_center_of_mass_position=0.070,
        center_of_dry_mass_position=0.066,
    )

    rocket = Rocket(
        radius=radius_body,
        mass=total_mass,
        inertia=(I11, I22, I33),
        power_off_drag=power_off_cd,
        power_on_drag=power_on_cd,
        center_of_mass_without_motor=cm_wo_motor,
        coordinate_system_orientation="tail_to_nose",
    )

    rocket.add_motor(solid, position=0.0)
    rocket.add_nose(length=nose_len, kind="vonKarman", position=TOTAL_LEN - nose_len)
    rocket.add_trapezoidal_fins(
        n=N_REAR,
        root_chord=REAR_ROOT,
        tip_chord=REAR_TIP,
        span=rear_span,
        position=rear_pos,
        cant_angle=0.0,
    )
    rocket.add_trapezoidal_fins(
        n=N_CAN,
        root_chord=CAN_ROOT,
        tip_chord=CAN_TIP,
        span=can_span,
        position=can_pos,
        cant_angle=0.0,
    )
    return rocket


def render_rocket_side_profile(params: dict, output_path: str):
    if plt is None:
        raise RuntimeError("matplotlib is not installed. Please install it with 'pip install matplotlib'.")
    rocket = _build_rocket_from_params_for_render(params)
    rocket.draw()
    fig = plt.gcf()
    # fig.savefig(output_path, dpi=200)
    plt.close(fig)


def render_rocket_from_json(json_path: str, output_path: Optional[str] = None):
    if not os.path.isfile(json_path):
        raise FileNotFoundError(f"Parameters file not found: {json_path}")
    with open(json_path, "r") as f:
        data = json.load(f)
    params = data.get("best_params", data)
    if output_path is None:
        base, _ = os.path.splitext(json_path)
        output_path = base + ".jpg"
    render_rocket_side_profile(params, output_path)


def evaluate_apogee_from_params(params: dict) -> float:
    t_card = float(params.get("t_card", T_CARD))
    t_fib  = float(params.get("t_fib",  T_FIB))
    t_nose = float(params.get("t_nose", T_NOSE))

    rear_span = float(params.get("rear_span", REAR_SPAN))
    can_span  = float(params.get("can_span",  CAN_SPAN))
    rear_t    = float(params.get("rear_t",    REAR_T))
    can_t     = float(params.get("can_t",     CAN_T))

    can_pos = float(params.get("can_pos", CAN_POS))

    power_off_cd = float(params.get("power_off_cd", 0.60))
    power_on_cd  = float(params.get("power_on_cd",  0.55))

    epoxy_mass = float(params.get("epoxy_mass", EPOXY_EXTRA))

    # Rocket parameters
    radius_body = float(params.get("radius_body", RADIUS_BODY))
    l_body = float(params.get("l_body", L_BODY))
    nose_len = float(params.get("nose_len", NOSE_LEN))
    rear_pos = REAR_ROOT

    flight = build_flight(
        t_card, t_fib, t_nose,
        rear_span, can_span, can_pos,
        rear_t, can_t,
        power_off_cd, power_on_cd,
        epoxy_mass,
        radius_body, l_body, nose_len, rear_pos
    )
    apogee_m = float(getattr(flight, "apogee", 0.0))
    return apogee_m


def evaluate_apogee_from_json(json_path: str) -> float:
    if not os.path.isfile(json_path):
        raise FileNotFoundError(f"Parameters file not found: {json_path}")
    with open(json_path, "r") as f:
        data = json.load(f)
    params = data.get("best_params", data)
    return evaluate_apogee_from_params(params)


if __name__ == "__main__":
    # Evaluate-only mode (compute apogee for given params JSON)
    eval_json = os.environ.get("EVAL_FROM_JSON")
    if eval_json:
        only_num_flag = os.environ.get("EVAL_ONLY_APOGEE", "")
        only_num = str(only_num_flag).lower() in ("1", "true", "yes", "y")
        try:
            ap = evaluate_apogee_from_json(eval_json)
            if only_num:
                print(f"{ap:.6f}")
            else:
                print(f"Apogee from {eval_json}: {ap:.3f} m")
        except Exception as e:
            print(f"Failed to evaluate apogee: {e}")
        sys.exit(0)

    # Rendering-only mode
    render_json = os.environ.get("RENDER_FROM_JSON")
    if render_json:
        render_out_env = os.environ.get("RENDER_OUTPUT")
        render_out = render_out_env if isinstance(render_out_env, str) and len(render_out_env) > 0 else None
        try:
            render_rocket_from_json(render_json, render_out)
            print(f"Rendered rocket JPG to: {render_out or os.path.splitext(render_json)[0] + '.jpg'}")
        except Exception as e:
            print(f"Failed to render rocket image: {e}")
        sys.exit(0)

    n_trials = int(os.environ.get("OPTUNA_TRIALS", "20"))
    seed = int(os.environ.get("OPTUNA_SEED", "42"))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    # Parallel jobs
    n_jobs_env = os.environ.get("OPTUNA_JOBS")
    try:
        n_jobs = int(n_jobs_env) if n_jobs_env is not None else max(os.cpu_count() or 1, 1)
    except Exception:
        n_jobs = 1
    pbar = tqdm(total=n_trials, desc="Optuna Trials", leave=True)
    _lock = threading.Lock()
    def _progress_callback(study, trial):
        ap = trial.value
        last_ap = ap if isinstance(ap, (int, float)) else float('nan')
        best_ap = study.best_value if study.best_trial is not None else float('nan')
        # Pull stability attrs if present
        stab_min = trial.user_attrs.get("stab_min_c") if hasattr(trial, "user_attrs") else None
        stab_max = trial.user_attrs.get("stab_max_c") if hasattr(trial, "user_attrs") else None
        try:
            postfix = {
                "last_apogee_m": f"{last_ap:.2f}" if math.isfinite(last_ap) else "nan",
                "best_apogee_m": f"{best_ap:.2f}" if isinstance(best_ap, (int, float)) and math.isfinite(best_ap) else "nan",
                "stab_min_c": f"{float(stab_min):.2f}" if stab_min is not None and math.isfinite(float(stab_min)) else "-",
                "stab_max_c": f"{float(stab_max):.2f}" if stab_max is not None and math.isfinite(float(stab_max)) else "-",
                "len_m": f"{trial.user_attrs.get('total_length_m', float('nan')):.3f}" if math.isfinite(float(trial.user_attrs.get('total_length_m', float('nan')))) else "-",
                "od_m": f"{trial.user_attrs.get('od_m', float('nan')):.3f}" if math.isfinite(float(trial.user_attrs.get('od_m', float('nan')))) else "-",
                "m0_kg": f"{trial.user_attrs.get('liftoff_mass_kg', float('nan')):.3f}" if math.isfinite(float(trial.user_attrs.get('liftoff_mass_kg', float('nan')))) else "-",
                "ctrl_alpha": f"{float(trial.user_attrs.get('ctrl_alpha', float('nan'))):.3e}" if math.isfinite(float(trial.user_attrs.get('ctrl_alpha', float('nan')))) else "-",
            }
        except Exception:
            postfix = {"last_apogee_m": str(ap), "best_apogee_m": str(best_ap)}
        with _lock:
            pbar.set_postfix(postfix)
            pbar.update(1)
    study.optimize(objective, n_trials=n_trials, callbacks=[_progress_callback], n_jobs=n_jobs)
    pbar.close()

    best = study.best_trial
    print(f"Best apogee: {best.value:.2f} m")
    print("Best parameters:")
    for k, v in best.params.items():
        print(f"  {k}: {v}")

    # Save best parameters and apogee to JSON
    output_path = os.environ.get(
        "OPTUNA_OUTPUT",
        os.path.join(os.path.dirname(__file__), "best_params.json"),
    )
    try:
        best_value_num = best.value if isinstance(best.value, (int, float)) else float("nan")
        to_save = {
            "best_apogee_m": float(best_value_num),
            "best_params": {k: float(v) if isinstance(v, (int, float)) else v for k, v in best.params.items()},
        }
        with open(output_path, "w") as f:
            json.dump(to_save, f, indent=2)
        print(f"Saved best parameters to: {output_path}")
    except Exception as e:
        print(f"Failed to save best parameters: {e}")

    # Rebuild and print a quick summary for the best configuration
    bp = best.params
    flight = build_flight(
        bp["t_card"], bp["t_fib"], bp["t_nose"],
        bp["rear_span"], bp["can_span"], bp["can_pos"],
        bp["rear_t"], bp["can_t"],
        bp["power_off_cd"], bp["power_on_cd"],
        bp["epoxy_mass"],
        bp["radius_body"], bp["l_body"], bp["nose_len"], REAR_ROOT
    )
    total_mass, cm_wo_motor, (I11, I22, I33) = compute_mass_inertia_and_components(
        bp["t_card"], bp["t_fib"], bp["t_nose"], bp["rear_span"], bp["can_span"], bp["can_pos"], bp["rear_t"], bp["can_t"], bp["epoxy_mass"], bp["radius_body"], bp["l_body"], bp["nose_len"], REAR_ROOT
    )
    print(f"Dry mass: {total_mass:.3f} kg | COM (no motor): {cm_wo_motor*1000:.0f} mm")
    print(f"Inertia (I11,I22,I33): {I11:.6e}, {I22:.6e}, {I33:.6e} kg·m²")
    flight.prints.maximum_values()
    print(flight.prints.apogee_conditions())
    # Compute and print control-alpha for the best configuration
    ctrl_alpha = _compute_control_authority_alpha_rad_s2(
        flight,
        bp["radius_body"], bp["l_body"], bp["nose_len"],
        bp["can_pos"], bp["can_span"],
        I22, cm_wo_motor,
    )
    if ctrl_alpha is not None and math.isfinite(ctrl_alpha):
        ctrl_alpha_deg = ctrl_alpha * (180.0 / math.pi)
        print(f"Control alpha: {ctrl_alpha:.3e} rad/s^2 ({ctrl_alpha_deg:.3e} deg/s^2) at max-q, δ={os.environ.get('CONTROL_DELTA_DEG','10.0')}°, C_Lα/rad={os.environ.get('CONTROL_CLA_PER_RAD', str(2.0*math.pi))}")
    else:
        print("Control alpha: N/A")
