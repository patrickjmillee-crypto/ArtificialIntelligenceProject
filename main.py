import math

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
