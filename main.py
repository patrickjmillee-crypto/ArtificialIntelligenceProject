import math
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
import pyray as pr

def train_fuel_map_ai(n_samples=2000):
    rng = np.random.default_rng(42)
    rpms = rng.uniform(500.0, 7000.0, n_samples)
    maps = rng.uniform(20.0, 105.0, n_samples)
    
    X = np.column_stack((rpms, maps))
    y = []
    for r, m in zip(rpms, maps):
        m_air_g = (((m * 1000.0) * 0.0005 * get_ve(r, m)) / (287.05 * 293.15)) * 1000.0
        m_fuel_g = m_air_g / get_target_afr(r, m)
        pw = ((m_fuel_g / 4.5) * 1000.0) + 0.85
        pw += rng.normal(0, 0.04)  # Simulated sensor noise
        y.append(pw)
    y = np.array(y)

    # 80/20 Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=500, random_state=42)
    )
    model.fit(X_train, y_train)

    # Evaluate on unseen test data
    y_pred = model.predict(X_test)
    mlp = model.named_steps["mlpregressor"]

    metrics = {
        "samples": len(X_train),
        "test_samples": len(X_test),
        "r2": r2_score(y_test, y_pred),
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": root_mean_squared_error(y_test, y_pred),
        "epochs": mlp.n_iter_,
        "loss": mlp.loss_
    }
    return model, metrics

def apply_fault_physics(base_pw: float, fault_mode: str, misfire_active: bool):
    if fault_mode == "RICH":
        return base_pw * 1.65, True
    elif fault_mode == "LEAN":
        return max(0.4, base_pw * 0.55), True
    elif fault_mode == "MISFIRE":
        return base_pw, (not misfire_active)
    return base_pw, True

def build_pw_curve(grid_rect: pr.Rectangle, map_kpa: float, fault_mode: str = "NORMAL", min_rpm=500.0, max_rpm=7000.0, min_pw=0.8, max_pw=12.0, steps=50):
    points = []
    
    IAT_K = 20 + 273.15
    vCYLINDER = 0.0005
    rSPECIFIC = 287.05
    mINJECTOR = 4.5
    tDEAD = 0.85
    TRIM_MULTIPLIER = 1.0 + (-0.05) + 0.05
    MAP_PA = map_kpa * 1000.0

    for i in range(steps + 1):
        t_x = i / steps
        rpm = min_rpm + t_x * (max_rpm - min_rpm)

        m_air_g = ((MAP_PA * vCYLINDER * get_ve(rpm, map_kpa)) / (rSPECIFIC * IAT_K)) * 1000.0
        m_fuel_g = (m_air_g / get_target_afr(rpm, map_kpa)) * TRIM_MULTIPLIER
        healthy_pw = ((m_fuel_g / mINJECTOR) * 1000.0) + tDEAD
        
        # Apply the exact same fault multiplier as the live point!
        pw, _ = apply_fault_physics(healthy_pw, fault_mode, False)

        norm_x = (rpm - min_rpm) / (max_rpm - min_rpm)
        norm_y = max(0.0, min(1.0, (pw - min_pw) / (max_pw - min_pw)))

        px = grid_rect.x + (norm_x * grid_rect.width)
        py = (grid_rect.y + grid_rect.height) - (norm_y * grid_rect.height)
        points.append(pr.Vector2(px, py))

    return points

def build_ai_curve(model, grid_rect: pr.Rectangle, map_kpa: float, min_rpm=500.0, max_rpm=7000.0, min_pw=0.8, max_pw=12.0, steps=50):
    rpms = np.linspace(min_rpm, max_rpm, steps + 1)
    maps = np.full_like(rpms, map_kpa)
    
    # Predict all points at once
    predicted_pws = model.predict(np.column_stack((rpms, maps)))
    
    points = []
    for rpm, pw in zip(rpms, predicted_pws):
        norm_x = (rpm - min_rpm) / (max_rpm - min_rpm)
        norm_y = max(0.0, min(1.0, (pw - min_pw) / (max_pw - min_pw)))
        px = grid_rect.x + (norm_x * grid_rect.width)
        py = (grid_rect.y + grid_rect.height) - (norm_y * grid_rect.height)
        points.append(pr.Vector2(px, py))
        
    return points

def get_ve(r: float, map_kpa: float) -> float:
    VE_BASE = .35       #Minimum VE at idle/closed throttle
    VE_PEAK = .92       #Maximum VE at peak torque & WOT 
    RPM_PEAK = 4200.0   #RPM where the engine breathes best
    SIGMA_RPM = 2200.0  #Width of the torque curve
    
    MAP_NORM = max(0.0, min(1.0, (map_kpa - 25.0) / (100.0 - 25.0)))
    LOAD_GAIN = (VE_PEAK - VE_BASE) * (MAP_NORM ** .7)
    
    RPM_EFFICIENCY = math.exp(-((r - RPM_PEAK) ** 2) / (2 * (SIGMA_RPM ** 2)))
    VE = VE_BASE + (LOAD_GAIN * RPM_EFFICIENCY)
    return round(VE, 4)

def get_target_afr(r: float, map_kpa: float) -> float:
    AFR_STOICH = 14.7       #stoichiometric cruise/idle
    AFR_POWER = 12.8        #rich target under heavy load 
    MAP_THRESHOLD = 75.0    #kPa threshold for power enrichment 
    STEEPNESS = 0.15        #transition sharpness
    
    #sigmoid enrichment based on MAP load 
    ENRICHMENT_FACTOR = 1.0 / (1.0 + math.exp(-STEEPNESS * (map_kpa - MAP_THRESHOLD)))
    AFR = AFR_STOICH - ((AFR_STOICH - AFR_POWER) * ENRICHMENT_FACTOR)
    
    #slight high-RPM component protection enrichment above 5000 rpm
    if r> 5000:
        AFR -= (r - 5000) * .0002
        
    return round(AFR, 2)
    
def draw_engine_simulation(panel: pr.Rectangle, crank_deg: float, rpm: float, map_kpa: float, ai_pw: float, physics_pw: float, fault_mode: str = "NORMAL", spark_fired: bool = True, engine_health: float = 100.0, engine_blown: bool = False, is_knocking: bool = False, knock_events: int = 0):
    cx = panel.x + panel.width * 0.5
    top_y = panel.y + 20

    # 1. Header & Engine Health Bar
    title = "LIVE 4-STROKE ENGINE (AI vs. ACTUAL)"
    pr.draw_text(title, int(cx - pr.measure_text(title, 22) / 2), int(top_y), 22, pr.SKYBLUE)

    # Health Bar
    bar_w = panel.width * 0.65
    bar_x = cx - bar_w * 0.5
    bar_y = top_y + 30
    pr.draw_rectangle(int(bar_x), int(bar_y), int(bar_w), 16, pr.BLACK)
    hp_color = pr.GREEN if engine_health > 60 else (pr.ORANGE if engine_health > 25 else pr.RED)
    pr.draw_rectangle(int(bar_x + 2), int(bar_y + 2), int((bar_w - 4) * (engine_health / 100.0)), 12, hp_color)
    hp_label = f"Engine Integrity: {engine_health:.0f}%  |  Knock Events: {knock_events}"
    pr.draw_text(hp_label, int(cx - pr.measure_text(hp_label, 16) / 2), int(bar_y + 20), 16, pr.WHITE)

    # 2. Kinematics Setup
    shake_x = 0.0
    shake_y = 0.0
    if not engine_blown:
        if is_knocking:
            shake_x = math.sin(crank_deg * 1.7) * 10.0
            shake_y = math.cos(crank_deg * 2.3) * 6.0
        elif fault_mode == "MISFIRE" and not spark_fired:
            shake_x = math.sin(crank_deg * 0.5) * 6.0

    crank_cx = cx + shake_x
    crank_cy = panel.y + panel.height * 0.65 + shake_y
    crank_r = min(panel.width * 0.14, panel.height * 0.11)
    rod_len = crank_r * 2.5
    cyl_w = crank_r * 2.1
    piston_h = crank_r * 0.85

    theta = math.radians(crank_deg)
    pin_x = crank_cx + crank_r * math.sin(theta)
    pin_y = crank_cy - crank_r * math.cos(theta)
    dx = pin_x - crank_cx
    wrist_y = pin_y - math.sqrt(max(1.0, rod_len**2 - dx**2))
    tdc_y = crank_cy - crank_r - rod_len
    head_y = tdc_y - (piston_h * 0.55) - 25.0
    cyl_bottom_y = crank_cy - crank_r * 0.4

    # =========================================================================
    # BLOWN ENGINE STATE (Catastrophic Failure Animation)
    # =========================================================================
    if engine_blown:
        # Fireball & Smoke Plumes
        t = pr.get_time()
        pr.draw_circle_v(pr.Vector2(crank_cx, head_y - 10), 55.0 + math.sin(t * 10) * 8, pr.Color(255, 80, 10, 200))
        pr.draw_circle_v(pr.Vector2(crank_cx - 25, head_y - 45), 38.0, pr.Color(40, 40, 40, 220))
        pr.draw_circle_v(pr.Vector2(crank_cx + 30, head_y - 60), 45.0, pr.Color(30, 30, 30, 210))
        pr.draw_circle_v(pr.Vector2(crank_cx, head_y - 85), 50.0, pr.Color(50, 50, 50, 190))

        # Cracked Cylinder Walls
        wall_thick = 10
        pr.draw_rectangle(int(crank_cx - cyl_w / 2 - wall_thick), int(head_y + 15), wall_thick, int(cyl_bottom_y - head_y - 15), pr.LIGHTGRAY)
        pr.draw_rectangle(int(crank_cx + cyl_w / 2), int(head_y), wall_thick, int(cyl_bottom_y - head_y), pr.LIGHTGRAY)
        # Jagged crack line
        pr.draw_line_ex(pr.Vector2(crank_cx - cyl_w / 2, head_y + 30), pr.Vector2(crank_cx - 10, head_y + 55), 4.0, pr.RED)
        pr.draw_line_ex(pr.Vector2(crank_cx - 10, head_y + 55), pr.Vector2(crank_cx + 15, head_y + 45), 4.0, pr.RED)

        # Ejected Piston & Bent Connecting Rod
        blown_piston = pr.Rectangle(crank_cx - cyl_w * 0.35, head_y - 95 + math.sin(t * 6) * 4, cyl_w - 4, piston_h)
        pr.draw_rectangle_pro(blown_piston, pr.Vector2(cyl_w / 2, piston_h / 2), 28.0, pr.DARKGRAY)
        pr.draw_line_ex(pr.Vector2(crank_cx, crank_cy), pr.Vector2(crank_cx - 20, head_y - 50), 8.0, pr.RED)

        # Big Failure Banner
        warn1 = "CATASTROPHIC ENGINE FAILURE!"
        warn2 = "Severe Lean Detonation / Fault Damage Destroyed Piston"
        pr.draw_text(warn1, int(cx - pr.measure_text(warn1, 26) / 2), int(crank_cy + crank_r * 1.35), 26, pr.RED)
        pr.draw_text(warn2, int(cx - pr.measure_text(warn2, 18) / 2), int(crank_cy + crank_r * 1.35 + 34), 18, pr.GOLD)
        return

    # =========================================================================
    # NORMAL / FAULT RUNNING STATE
    # =========================================================================
    cycle_deg = crank_deg % 720.0
    if cycle_deg < 180.0:
        stroke_name = "1. INTAKE (Fuel + Air)"
        stroke_color = pr.SKYBLUE
        intake_open = math.sin(math.radians(cycle_deg)) * 12.0
        exhaust_open = 0.0
    elif cycle_deg < 360.0:
        stroke_name = "2. COMPRESSION (KNOCKING!)" if is_knocking else "2. COMPRESSION"
        stroke_color = pr.RED if is_knocking else pr.ORANGE
        intake_open = 0.0
        exhaust_open = 0.0
    elif cycle_deg < 540.0:
        stroke_name = "3. POWER (Combustion)" if spark_fired else "3. POWER (MISFIRE - NO SPARK!)"
        stroke_color = pr.RED if spark_fired else pr.MAGENTA
        intake_open = 0.0
        exhaust_open = 0.0
    else:
        stroke_name = "4. EXHAUST"
        stroke_color = pr.LIGHTGRAY
        intake_open = 0.0
        exhaust_open = math.sin(math.radians(cycle_deg - 540.0)) * 12.0

    pr.draw_text(f"Phase: {stroke_name}", int(cx - pr.measure_text(f"Phase: {stroke_name}", 19) / 2), int(bar_y + 44), 19, stroke_color)

    # Chamber Fill Color
    fuel_ratio = max(0.0, min(1.0, (physics_pw - 0.5) / 10.0))
    chamber_rect = pr.Rectangle(crank_cx - cyl_w / 2, head_y, cyl_w, max(10.0, (wrist_y - piston_h / 2) - head_y))

    if cycle_deg < 180.0:
        pr.draw_rectangle_rec(chamber_rect, pr.Color(50, 220, 120, int(45 + 160 * fuel_ratio)))
    elif 180.0 <= cycle_deg < 360.0:
        if is_knocking and cycle_deg > 290.0:
            # Pre-ignition knock flash BEFORE TDC!
            pr.draw_rectangle_rec(chamber_rect, pr.Color(255, 255, 255, 240))
        else:
            comp_ratio = (cycle_deg - 180.0) / 180.0
            pr.draw_rectangle_rec(chamber_rect, pr.Color(255, 165, 0, int(80 + 130 * comp_ratio)))
    elif 360.0 <= cycle_deg < 540.0:
        burn_fade = 1.0 - ((cycle_deg - 360.0) / 180.0)
        if not spark_fired:
            pr.draw_rectangle_rec(chamber_rect, pr.Color(50, 200, 100, int(130 * burn_fade)))
        elif fault_mode == "LEAN":
            pr.draw_rectangle_rec(chamber_rect, pr.Color(200, 235, 255, int(235 * burn_fade)))
        elif fault_mode == "RICH":
            pr.draw_rectangle_rec(chamber_rect, pr.Color(220, 40, 0, int(240 * burn_fade)))
        else:
            pr.draw_rectangle_rec(chamber_rect, pr.Color(255, 70, 20, int(min(255, (140 + 115 * fuel_ratio) * burn_fade))))
    else:
        exh_fade = 1.0 - ((cycle_deg - 540.0) / 180.0)
        if fault_mode == "RICH":
            pr.draw_rectangle_rec(chamber_rect, pr.Color(20, 20, 20, int(200 * exh_fade)))
        elif not spark_fired:
            pr.draw_rectangle_rec(chamber_rect, pr.Color(60, 180, 90, int(140 * exh_fade)))
        else:
            pr.draw_rectangle_rec(chamber_rect, pr.Color(150, 150, 150, int(110 * exh_fade)))

    # Intake Port, Throttle Plate & Fuel Injector
    port_y = head_y - 22
    pr.draw_rectangle(int(crank_cx - cyl_w * 0.95), int(port_y), int(cyl_w * 0.7), 22, pr.Color(40, 40, 45, 255))
    throttle_norm = max(0.0, min(1.0, (map_kpa - 25.0) / 75.0))
    plate_angle = math.radians(80.0 * (1.0 - throttle_norm))
    tx, ty = crank_cx - cyl_w * 0.78, port_y + 11
    pr.draw_line_ex(pr.Vector2(tx - 10 * math.cos(plate_angle), ty - 10 * math.sin(plate_angle)), pr.Vector2(tx + 10 * math.cos(plate_angle), ty + 10 * math.sin(plate_angle)), 3.5, pr.GOLD)
    pr.draw_text(f"Throttle: {int(throttle_norm * 100)}%", int(tx - 40), int(port_y - 18), 14, pr.GOLD)

    inj_x, inj_y = crank_cx - cyl_w * 0.42, port_y - 10
    pr.draw_rectangle(int(inj_x - 5), int(inj_y - 12), 10, 16, pr.GREEN)
    if cycle_deg < 180.0:
        spray_len = 14.0 + (fuel_ratio * 45.0)
        pr.draw_triangle(pr.Vector2(inj_x, inj_y + 4), pr.Vector2(inj_x - 6, inj_y + spray_len), pr.Vector2(inj_x + 18, inj_y + spray_len), pr.Color(0, 255, 100, 190))

    pr.draw_rectangle(int(crank_cx + cyl_w * 0.25), int(port_y), int(cyl_w * 0.7), 22, pr.Color(40, 40, 45, 255))

    # Cylinder Walls & Head
    wall_thick = 10
    pr.draw_rectangle(int(crank_cx - cyl_w / 2 - wall_thick), int(head_y - 12), wall_thick, int(cyl_bottom_y - head_y + 12), pr.LIGHTGRAY)
    pr.draw_rectangle(int(crank_cx + cyl_w / 2), int(head_y - 12), wall_thick, int(cyl_bottom_y - head_y + 12), pr.LIGHTGRAY)
    pr.draw_rectangle(int(crank_cx - cyl_w / 2 - wall_thick), int(head_y - 12), int(cyl_w + wall_thick * 2), 12, pr.LIGHTGRAY)

    # Valves & Spark Plug
    in_vx, ex_vx = crank_cx - cyl_w * 0.25, crank_cx + cyl_w * 0.25
    pr.draw_line_ex(pr.Vector2(in_vx, head_y - 26 + intake_open), pr.Vector2(in_vx, head_y + intake_open), 4.0, pr.SKYBLUE)
    pr.draw_line_ex(pr.Vector2(in_vx - 14, head_y + intake_open), pr.Vector2(in_vx + 14, head_y + intake_open), 5.0, pr.SKYBLUE)
    pr.draw_line_ex(pr.Vector2(ex_vx, head_y - 26 + exhaust_open), pr.Vector2(ex_vx, head_y + exhaust_open), 4.0, pr.ORANGE)
    pr.draw_line_ex(pr.Vector2(ex_vx - 14, head_y + exhaust_open), pr.Vector2(ex_vx + 14, head_y + exhaust_open), 5.0, pr.ORANGE)

    pr.draw_rectangle(int(crank_cx - 4), int(head_y - 24), 8, 26, pr.WHITE)
    if spark_fired and (355.0 <= cycle_deg <= 385.0):
        pr.draw_circle_v(pr.Vector2(crank_cx, head_y + 4), 11.0, pr.YELLOW)
        pr.draw_circle_v(pr.Vector2(crank_cx, head_y + 4), 6.0, pr.WHITE)

    # Crankcase, Connecting Rod & Piston
    pr.draw_circle_lines(int(crank_cx), int(crank_cy), crank_r * 1.25, pr.GRAY)
    pr.draw_line_ex(pr.Vector2(crank_cx, crank_cy), pr.Vector2(pin_x, pin_y), 10.0, pr.GRAY)
    pr.draw_line_ex(pr.Vector2(pin_x, pin_y), pr.Vector2(crank_cx, wrist_y), 8.0, pr.LIGHTGRAY)

    piston_rect = pr.Rectangle(crank_cx - cyl_w / 2 + 2, wrist_y - piston_h / 2, cyl_w - 4, piston_h)
    pr.draw_rectangle_rounded(piston_rect, 0.15, 8, pr.RAYWHITE)

def draw_tracker_toggle_button(rect: pr.Rectangle, track_ai: bool) -> bool:
    label = "Active ECU: AI Neural Net (Green)" if track_ai else "Active ECU: Physics / Fault Line (Red)"
    if pr.gui_button(rect, label):
        return not track_ai
    return track_ai
    
RPM = 0
MAP_KPA = 30 #KPA 
TPS = 0 # % of how open the throttle is
#map coordinates --> table axes


currentAFR = 0 
PULSE_WIDTH = 1.5 #injector open time
#Target fueling outputs


ECT = 85 #engine coolant temp -->celcius 
IAT = 20 #intake air temp --> celcius
IAT_K = IAT + 273.15
BARO = 101.3 #barometric pressure --> kPa
FUEL_PRESSURE = 300 #fuel pressure --> kPa
BATTERY_VOLTAGE = 13.5 #battery_voltage --> V
STFT = -.05 #fuel trims percentage down
LTFT = +.05 #fuel trims percentage up
KNOCK = 0 #number of knock events
tDEAD = 0.85 #injector dead time / battery voltage offset (ms)
MAP_PA = MAP_KPA * 1000 #conversion from KPA --> pA

#Sensor and Environmental modifiers 

#X axis calculation --> Engine RPM
deltaTime = .002
Nteeth = 36 
RPM = 60 / (deltaTime * Nteeth)    

#Y axis Calculation --> Engine Load
LoadPercentage = (MAP_KPA / BARO) * 100 #MAP Based

#Z axis Calculation --> putting x and y together
vCYLINDER = .0005 #Volume per one cylinder (m^3)
rSPECIFIC = 287.05 #Specific gas constant for dry air 
mINJECTOR = 4.5 #injector flow rate (g/s)
mAIR_KG= (MAP_PA *vCYLINDER * (get_ve(RPM, MAP_KPA)))/(rSPECIFIC * IAT_K) #air mass per cylinder 
mAIR_G= mAIR_KG * 1000 #coverting KG --> G
mFUEL_G = mAIR_G/ get_target_afr(RPM , MAP_KPA)
TRIM_MULTIPLIER = 1.0 + STFT + LTFT
mFUEL_TRIMMED_G = mFUEL_G * TRIM_MULTIPLIER
PULSE_WIDTH = ((mFUEL_TRIMMED_G / mINJECTOR) * 1000) + tDEAD
#all variables set to idle baseline values for a 4 stroke engine 


print(f"RPM: {RPM:.1f} | Load: {LoadPercentage:.1f} | VE: {get_ve(RPM, MAP_KPA)} | AFR: {get_target_afr(RPM, MAP_KPA)} | PW: {PULSE_WIDTH:.3f} ms")















#this will be the start of the visualization of the fuel map for help of understanding

pr.init_window(800, 450, "Fuel Map AI")
CURRENTM = pr.get_current_monitor()
SCREEN_WIDTH = pr.get_monitor_width(CURRENTM)
SCREEN_HEIGHT = pr.get_monitor_height(CURRENTM)
REFRESHRATEM = pr.get_monitor_refresh_rate(CURRENTM)
pr.set_target_fps(REFRESHRATEM)
if pr.is_window_fullscreen() == False:
    pr.toggle_fullscreen()

# LEFT MENU PANEL AND VARIABLES 
LEFTMENU = pr.Rectangle(SCREEN_WIDTH / 42, SCREEN_HEIGHT / 15, SCREEN_WIDTH/2, SCREEN_HEIGHT - (SCREEN_HEIGHT/10))
LEFTMENUINSIDE = pr.Rectangle(LEFTMENU.x + 5, LEFTMENU.y + 5, LEFTMENU.width - 10, LEFTMENU.height - 10)
MOUSE_CELL = pr.ffi.new("Vector2 *", [0, 0])
GRAPH_RECT = pr.Rectangle(LEFTMENUINSIDE.x + 50, LEFTMENUINSIDE.y + 40, LEFTMENUINSIDE.width - 90, LEFTMENUINSIDE.height/3)
CURVE_POINTS = build_pw_curve(GRAPH_RECT, MAP_KPA)
TEXT_SIZE_Y_LABEL = pr.measure_text_ex(pr.get_font_default(), "PULSE WIDTH", 30, 2.0)
YTEXTPOSITION = pr.Vector2(int(GRAPH_RECT.x - 25), int(GRAPH_RECT.y + (GRAPH_RECT.height / 2) ))
YTEXTORIGIN = pr.Vector2(TEXT_SIZE_Y_LABEL.x/2, TEXT_SIZE_Y_LABEL.y/2)

# RIGHT MENU PANEL (Mirrors LEFTMENU on the right half of the screen)
RIGHTMENU = pr.Rectangle(
LEFTMENU.x + LEFTMENU.width + (SCREEN_WIDTH / 42),
LEFTMENU.y,
SCREEN_WIDTH - (LEFTMENU.width + (SCREEN_WIDTH / 42) * 3),
LEFTMENU.height
)
RIGHTMENUINSIDE = pr.Rectangle(RIGHTMENU.x + 5, RIGHTMENU.y + 5, RIGHTMENU.width - 10, RIGHTMENU.height - 10)

# ENGINE SIMULATION STATE (720 degrees = full 4-stroke cycle)
crank_angle_deg = 0.0

# ENGINE VARIABLES 
TRACK_AI_LINE = False  # False = tracks Physics line (Red/Gold), True = tracks AI line (Green)
ENGINE_HEALTH = 100.0   # 100% = Healthy, 0% = Blown Up
ENGINE_BLOWN = False
KNOCK_EVENTS = 0
ENGINE_FAULT = "NORMAL"  # Options: "NORMAL", "MISFIRE", "RICH", "LEAN"
cycle_counter = 0
is_misfire_cycle = False

def apply_fault_physics(base_pw: float, fault_mode: str, misfire_active: bool):
    if fault_mode == "RICH":
        return base_pw * 1.65, True
    elif fault_mode == "LEAN":
        return max(0.4, base_pw * 0.55), True
    elif fault_mode == "MISFIRE":
        return base_pw, (not misfire_active)
    return base_pw, True

#AI Variables 
AI_MODEL, AI_METRICS = train_fuel_map_ai()
AI_CURVE_POINTS = build_ai_curve(AI_MODEL, GRAPH_RECT, MAP_KPA)
MAP_SLIDER_PTR = pr.ffi.new("float *", float(MAP_KPA))
RPM_SLIDER_PTR = pr.ffi.new("float *", float(RPM))  # <-- ADD THIS LINE



while not pr.window_should_close():
    pr.begin_drawing()
    pr.clear_background(pr.GRAY)


    #GRAPH DRAWING LEFT MENU 
    # 1. DRAW LEFT MENU BACKGROUND & GRID
    pr.draw_rectangle_rounded(LEFTMENU, .04, 100, pr.BLACK)
    pr.draw_rectangle_rounded(LEFTMENUINSIDE, .04, 100, pr.DARKGRAY)
    pr.gui_grid(GRAPH_RECT, "Fuel Map Graph", 40.0, 2, MOUSE_CELL)
    pr.draw_text("RPM", int(GRAPH_RECT.x + GRAPH_RECT.width/2 - (pr.measure_text("RPM", 40)/2)), int(GRAPH_RECT.y + GRAPH_RECT.height), 40, pr.RED)
    pr.draw_text_pro(pr.get_font_default(), "PULSE WIDTH", YTEXTPOSITION, YTEXTORIGIN, -90, 30, 2.0, pr.RED)

    # 2. DRAW SLIDERS & BUTTONS (Read user inputs first)
    SLIDER_RECT = pr.Rectangle(GRAPH_RECT.x, GRAPH_RECT.y + GRAPH_RECT.height + 50, GRAPH_RECT.width, 20)
    pr.gui_slider(SLIDER_RECT, "25 kPa", "100 kPa", MAP_SLIDER_PTR, 25.0, 100.0)
    pr.draw_text("Closed Throttle (Low Load)", int(SLIDER_RECT.x), int(SLIDER_RECT.y - 12), 10, pr.RED)
    pr.draw_text("Wide-Open Throttle (Full Load)", int(SLIDER_RECT.x + GRAPH_RECT.width - pr.measure_text("Wide-Open Throttle (Full Load)", 10)), int(SLIDER_RECT.y - 12), 10, pr.RED)

    RPM_SLIDER_RECT = pr.Rectangle(GRAPH_RECT.x, SLIDER_RECT.y + 42, GRAPH_RECT.width, 20)
    pr.gui_slider(RPM_SLIDER_RECT, "500 RPM", "7000 RPM", RPM_SLIDER_PTR, 500.0, 7000.0)
    pr.draw_text("Idle (Low RPM)", int(RPM_SLIDER_RECT.x), int(RPM_SLIDER_RECT.y - 12), 10, pr.GOLD)
    pr.draw_text("Redline (High RPM)", int(RPM_SLIDER_RECT.x + GRAPH_RECT.width - pr.measure_text("Redline (High RPM)", 10)), int(RPM_SLIDER_RECT.y - 12), 10, pr.GOLD)

    if MAP_SLIDER_PTR[0] != MAP_KPA:
        MAP_KPA = MAP_SLIDER_PTR[0]
    if RPM_SLIDER_PTR[0] != RPM:
        RPM = RPM_SLIDER_PTR[0]

    btn_y = RPM_SLIDER_RECT.y + RPM_SLIDER_RECT.height + 15
    btn_w = (GRAPH_RECT.width - 30) / 4.0
    btn_h = 26
    if pr.gui_button(pr.Rectangle(GRAPH_RECT.x, btn_y, btn_w, btn_h), "Normal"):
        ENGINE_FAULT = "NORMAL"
    if pr.gui_button(pr.Rectangle(GRAPH_RECT.x + (btn_w + 10), btn_y, btn_w, btn_h), "Misfire"):
        ENGINE_FAULT = "MISFIRE"
    if pr.gui_button(pr.Rectangle(GRAPH_RECT.x + (btn_w + 10) * 2, btn_y, btn_w, btn_h), "Too Rich"):
        ENGINE_FAULT = "RICH"
    if pr.gui_button(pr.Rectangle(GRAPH_RECT.x + (btn_w + 10) * 3, btn_y, btn_w, btn_h), "Too Lean"):
        ENGINE_FAULT = "LEAN"

    tracker_btn_rect = pr.Rectangle(GRAPH_RECT.x, btn_y + btn_h + 8, GRAPH_RECT.width, 26)
    TRACK_AI_LINE = draw_tracker_toggle_button(tracker_btn_rect, TRACK_AI_LINE)

    # 3. STEP 2 GOES RIGHT HERE (Calculate values & draw curves + dot AFTER inputs)
    current_cycle = int(crank_angle_deg // 720.0)
    if current_cycle != cycle_counter:
        cycle_counter = current_cycle
        is_misfire_cycle = (ENGINE_FAULT == "MISFIRE") and (cycle_counter % 3 == 0)

    mAIR_G = (((MAP_KPA * 1000.0) * vCYLINDER * get_ve(RPM, MAP_KPA)) / (rSPECIFIC * IAT_K)) * 1000.0
    mFUEL_TRIMMED_G = (mAIR_G / get_target_afr(RPM, MAP_KPA)) * TRIM_MULTIPLIER
    healthy_pw = ((mFUEL_TRIMMED_G / mINJECTOR) * 1000.0) + tDEAD
    PULSE_WIDTH, spark_fired = apply_fault_physics(healthy_pw, ENGINE_FAULT, is_misfire_cycle)
    ai_live_pw = float(AI_MODEL.predict([[RPM, MAP_KPA]])[0])

    CURVE_POINTS = build_pw_curve(GRAPH_RECT, MAP_KPA, ENGINE_FAULT)
    AI_CURVE_POINTS = build_ai_curve(AI_MODEL, GRAPH_RECT, MAP_KPA)

    pr.draw_line_strip(CURVE_POINTS, len(CURVE_POINTS), pr.RED)
    pr.draw_line_strip(AI_CURVE_POINTS, len(AI_CURVE_POINTS), pr.GREEN)

    tracked_pw = ai_live_pw if TRACK_AI_LINE else PULSE_WIDTH
    dot_color = pr.LIME if TRACK_AI_LINE else pr.GOLD
    dot_norm_x = max(0.0, min(1.0, (RPM - 500.0) / (7000.0 - 500.0)))
    dot_norm_y = max(0.0, min(1.0, (tracked_pw - 0.8) / (12.0 - 0.8)))
    dot_x = GRAPH_RECT.x + (dot_norm_x * GRAPH_RECT.width)
    dot_y = (GRAPH_RECT.y + GRAPH_RECT.height) - (dot_norm_y * GRAPH_RECT.height)
    pr.draw_circle_v(pr.Vector2(dot_x, dot_y), 6.0, dot_color)
    #METRICS CODE
    panel_x = int(GRAPH_RECT.x)
    y_off = int(tracker_btn_rect.y + tracker_btn_rect.height + 16)

    # 1. MODEL TRAINING & MODEL ACCURACY
    pr.draw_text("MODEL TELEMETRY (MLPRegressor 64x64)", panel_x, y_off, 20, pr.SKYBLUE)
    pr.draw_text(f"Train / Test Split: {AI_METRICS['samples']} / {AI_METRICS['test_samples']} samples", panel_x, y_off + 28, 18, pr.LIGHTGRAY)
    pr.draw_text(f"Epochs Converged:   {AI_METRICS['epochs']}  |  Final Loss: {AI_METRICS['loss']:.5f}", panel_x, y_off + 52, 18, pr.LIGHTGRAY)
    pr.draw_text(f"Test R2 Accuracy:   {AI_METRICS['r2'] * 100:.2f}%", panel_x, y_off + 76, 18, pr.GREEN)
    pr.draw_text(f"Test MAE Error:     +/- {AI_METRICS['mae']:.4f} ms", panel_x, y_off + 100, 18, pr.GREEN)
    pr.draw_text(f"Test RMSE Error:    +/- {AI_METRICS['rmse']:.4f} ms", panel_x, y_off + 124, 18, pr.GREEN)

    # 2. LIVE OPERATING POINT COMPARISONS
    live_err = abs(PULSE_WIDTH - ai_live_pw)
    y_live = y_off + 158

    pr.draw_text(f"LIVE POINT ({RPM:.0f} RPM @ {MAP_KPA:.1f} kPa)", panel_x, y_live, 20, pr.GOLD)
    pr.draw_text(f"Physics PW: {PULSE_WIDTH:.3f} ms  |  AI PW: {ai_live_pw:.3f} ms  |  Diff: {live_err:.3f} ms", panel_x, y_live + 28, 18, pr.WHITE)

    # 3. CURVE LEGEND (Pinned to the bottom of LEFTMENUINSIDE)
    legend_y = int(LEFTMENUINSIDE.y + LEFTMENUINSIDE.height - 32)
    pr.draw_line_ex(pr.Vector2(panel_x, legend_y + 8), pr.Vector2(panel_x + 30, legend_y + 8), 3.0, pr.RED)
    pr.draw_text("Physics Ground Truth", panel_x + 40, legend_y, 18, pr.WHITE)

    pr.draw_line_ex(pr.Vector2(panel_x + 260, legend_y + 8), pr.Vector2(panel_x + 290, legend_y + 8), 3.0, pr.GREEN)
    pr.draw_text("AI Neural Net (MLP)", panel_x + 300, legend_y, 18, pr.WHITE)

    # RIGHT MENU: ENGINE VISUALIZATION (Place right before pr.end_drawing())
    pr.draw_rectangle_rounded(RIGHTMENU, .04, 100, pr.BLACK)
    pr.draw_rectangle_rounded(RIGHTMENUINSIDE, .04, 100, pr.DARKGRAY)

    dt = pr.get_frame_time()
    visual_deg_per_sec = (RPM / 60.0) * 360.0 * 0.12
    crank_angle_deg += visual_deg_per_sec * dt

    
    active_motor_pw = ai_live_pw if TRACK_AI_LINE else PULSE_WIDTH
    active_motor_fault = "NORMAL" if TRACK_AI_LINE else ENGINE_FAULT
    active_motor_spark = True if TRACK_AI_LINE else spark_fired

    dt = pr.get_frame_time()
    is_knocking = False

    if not ENGINE_BLOWN:
        # 1. Determine if current graph state causes Knock or Damage
        pw_error_ratio = abs(active_motor_pw - ai_live_pw) / max(0.5, ai_live_pw)

        if active_motor_fault == "LEAN" and MAP_KPA > 55.0:
            # Lean under load causes violent pre-ignition / knock!
            is_knocking = True
            damage_rate = 14.0 * ((MAP_KPA - 50.0) / 50.0)  # Faster damage at higher boost/load
            ENGINE_HEALTH = max(0.0, ENGINE_HEALTH - damage_rate * dt)
            if int(crank_angle_deg % 360) < 15:
                KNOCK_EVENTS += 1
        elif active_motor_fault == "MISFIRE":
            # Violent mechanical vibration from misfiring cylinder
            ENGINE_HEALTH = max(0.0, ENGINE_HEALTH - 5.5 * dt)
        elif active_motor_fault == "RICH" and MAP_KPA > 75.0:
            # Cylinder washdown & extreme exhaust temps under high load
            ENGINE_HEALTH = max(0.0, ENGINE_HEALTH - 4.5 * dt)
        elif TRACK_AI_LINE and ENGINE_HEALTH < 100.0:
            # Running on the clean AI fuel map slowly stabilizes temperatures
            ENGINE_HEALTH = min(100.0, ENGINE_HEALTH + 2.0 * dt)

        # 2. Trigger Engine Blow-Up when health hits 0%
        if ENGINE_HEALTH <= 0.0:
            ENGINE_BLOWN = True

        # 3. Advance crankshaft normally (or stumble during knock/misfire)
        rpm_factor = 0.65 if is_knocking else 1.0
        visual_deg_per_sec = (RPM / 60.0) * 360.0 * 0.12 * rpm_factor
        crank_angle_deg += visual_deg_per_sec * dt

    draw_engine_simulation(
        RIGHTMENUINSIDE,
        crank_angle_deg,
        RPM,
        MAP_KPA,
        ai_live_pw,
        active_motor_pw,
        active_motor_fault,
        active_motor_spark,
        ENGINE_HEALTH,
        ENGINE_BLOWN,
        is_knocking,
        KNOCK_EVENTS
    )

    if ENGINE_BLOWN:
        rebuild_rect = pr.Rectangle(
            RIGHTMENUINSIDE.x + (RIGHTMENUINSIDE.width * 0.5) - 110,
            RIGHTMENUINSIDE.y + RIGHTMENUINSIDE.height - 65,
            220,
            34
        )
        if pr.gui_button(rebuild_rect, "REBUILD ENGINE (100%)"):
            ENGINE_HEALTH = 100.0
            ENGINE_BLOWN = False
            KNOCK_EVENTS = 0
            ENGINE_FAULT = "NORMAL"
    pr.end_drawing()

pr.close_window()
