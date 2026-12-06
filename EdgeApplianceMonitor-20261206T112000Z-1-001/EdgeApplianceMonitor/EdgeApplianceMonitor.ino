// File: Monitor.ino (Save inside folder: Documents/Arduino/Monitor/Monitor.ino)
#include <Arduino.h>
#include <arduinoFFT.h>
#include <math.h>
#include <WiFi.h>
#include <time.h>

// ============================================================================
// 0. WI-FI & LUMIA 950 XL TELEMETRY SERVER SETTINGS
// ============================================================================
const char* WIFI_SSID     = "best network circa 1997";
const char* WIFI_PASSWORD = "impostorsus";

const char*    LUMIA_IP   = "10.199.81.103";
const uint16_t LUMIA_PORT = 5000;

const char* NTP_SERVER = "pool.ntp.org";
const long  GMT_OFFSET_SEC = 2 * 3600;
const int   DAYLIGHT_OFFSET_SEC = 3600;

// ============================================================================
// 1. PIN DEFINITIONS & PWM BUZZER SETTINGS (ESP32 v1.1 / ESP32 Dev Module)
// ============================================================================
#define PIEZO_ADC_PIN        32   // Piezo sensor (ADC1, biased at 1.65V)
#define NTC_ADC_PIN          35   // NTC thermistor (ADC1)
#define RELAY_PIN            23   // OUTPUT ONLY: HIGH = NC open (Machine OFF), LOW = NC closed (Machine ON)
#define BUZZER_PIN           22   // Piezo buzzer driven via ESP32 LEDC PWM

// Pushbuttons (wired between GPIO and GND, internal pull-ups enabled)
#define BTN_LEARN_NOLOAD_PIN 33   // Phase 2: Learn work under NO LOAD (15s, Relay ON)
#define BTN_RESET_PIN        25   // Reset from failure / lockout
#define BTN_LEARN_BG_PIN     26   // Phase 1: Learn BACKGROUND noise (5s, Relay OFF)
#define BTN_LEARN_LOAD_PIN   27   // Phase 3: Learn work UNDER LOAD (20s, Relay ON)

constexpr bool RELAY_HIGH_OPENS_NC = true;

// Hardware PWM configuration for Buzzer (GPIO 22)
constexpr uint8_t  BUZZER_LEDC_CH     = 0;
constexpr uint8_t  BUZZER_LEDC_RES    = 8;
constexpr uint32_t BUZZER_FREQ_LOCK   = 2200;
constexpr uint32_t BUZZER_FREQ_CRIT_A = 2700;
constexpr uint32_t BUZZER_FREQ_CRIT_B = 3400;

// ============================================================================
// 2. NTC THERMISTOR & ADC CALIBRATION PARAMETERS
// ============================================================================
constexpr float ADC_TO_VOLTS          = 3.3f / 4095.0f;
constexpr float NTC_SERIES_R          = 10000.0f;
constexpr float NTC_NOMINAL_R         = 10000.0f;
constexpr float NTC_BETA              = 3950.0f;
constexpr bool  NTC_THERMISTOR_TO_VCC = true;

// ============================================================================
// 3. DSP, FREQUENCY & THERMAL THRESHOLDS (2048 Hz -> 1024 Hz Nyquist)
// ============================================================================
constexpr uint16_t SAMPLES          = 2048;     // 1.0s window, 1 Hz/bin
constexpr float    SAMPLING_FREQ    = 2048.0f;
constexpr uint32_t SAMPLE_PERIOD_US = 1000000UL / SAMPLES; // 488 us
constexpr uint16_t FFT_MIN_BIN      = 8;        // 8 Hz high-pass
constexpr uint16_t FFT_MAX_BIN      = 950;      // 950 Hz anti-alias guard

// Mechanical detection thresholds
constexpr float BASE_IDLE_VIB_THRESH = 0.0025f; // 2.5 mV active floor
constexpr float PEAK_PROMINENCE_MIN  = 1.90f;

// Tier 3 immediate hardware safety ceilings
constexpr float CRIT_TEMP_C         = 75.0f;
constexpr float CRIT_VIB_MULT       = 3.5f;

// 3-Phase Calibration Durations
constexpr uint8_t  BG_CALIB_WINDOWS     = 5;    // Phase 1: 5s background (Relay OFF)
constexpr uint8_t  NOLOAD_CALIB_WINDOWS = 15;   // Phase 2: 15s work under no load
constexpr uint8_t  LOAD_CALIB_WINDOWS   = 20;   // Phase 3: 20s work under load
constexpr uint32_t STAGE_SETTLE_MS      = 1500;
constexpr uint32_t CALIB_WAIT_MAX_MS    = 3000;
constexpr uint8_t  DEBOUNCE_COUNT       = 2;
constexpr uint8_t  SUSTAINED_STEP_SEC   = 5;

// Balanced sensitivity thresholds (reduces false alarms while online learning adapts)
constexpr uint8_t  WEAR_SLOPE_WIN     = 20;
constexpr float    WEAR_EMA_ALPHA     = 0.22f;
constexpr float    ML_TIER1_THRESH    = 2.35f;    // Relaxed from 1.85 to eliminate false positives
constexpr float    ML_TIER3_THRESH    = 5.60f;    // Relaxed from 4.80
constexpr float    Z_TIER3_THRESH     = 5.60f;
constexpr float    WEAR_SLOPE_MIN     = 0.025f;
constexpr float    TEMP_SLOPE_WARN_CM = 1.6f;

// Self-Improving Online Adaptation Settings (Between Working Cycles)
constexpr uint8_t  MAX_BANK_SAMPLES     = 36;   // Original calibration + up to 16-21 learned runtime samples
constexpr uint8_t  CYCLE_CAND_CAP       = 12;   // Max confident samples harvested per working cycle
constexpr uint8_t  CONFIDENT_STREAK_MIN = 4;    // Require 4 consecutive confident seconds before harvesting
constexpr float    SELF_LEARN_MAX_ML    = 1.25f;// Must be well inside normal manifold
constexpr float    SELF_LEARN_MAX_Z     = 1.60f;// Must be within 1.6 sigma of known baseline

// Buffered Telemetry Configuration
constexpr uint8_t  SPEC_SEND_BINS     = 64;
constexpr uint8_t  TELEM_SEND_BATCH   = 15;
constexpr uint8_t  MAX_TELEM_RECORDS  = 30;

// ============================================================================
// 4. DATA STRUCTURES: SELF-IMPROVING DUAL-STATE NORMAL MANIFOLD
// ============================================================================
enum SystemState {
  STATE_CALIB_BG,         // Phase 1: Background noise (Relay OFF)
  STATE_CALIB_NOLOAD,     // Phase 2: Work under no load (Relay ON)
  STATE_CALIB_LOAD,       // Phase 3: Work under load (Relay ON)
  STATE_IDLE,
  STATE_RUNNING,
  STATE_PENDING_LOCKOUT,
  STATE_LOCKED_OUT,
  STATE_CRITICAL_CUTOFF
};

constexpr uint8_t NUM_FEATURES = 10;
struct FeatureVector {
  float f[NUM_FEATURES];
};

struct TelemRecord {
  float domFreq;
  float spectrum[SPEC_SEND_BINS];
};

struct BaselineProfiler {
  bool trained = false;
  uint16_t count = 0;
  float mean[NUM_FEATURES]    = {0};
  float m2[NUM_FEATURES]      = {0};
  float std_dev[NUM_FEATURES] = {0};

  const float min_std[NUM_FEATURES] = {
    0.0045f, 0.25f, 0.35f, 4.0f, 6.0f, 0.09f, 0.030f, 0.025f, 0.025f, 1.8f
  };

  void reset() {
    trained = false;
    count = 0;
    for (int i = 0; i < NUM_FEATURES; i++) {
      mean[i] = 0.0f;
      m2[i] = 0.0f;
      std_dev[i] = min_std[i];
    }
  }

  void update(const FeatureVector &x) {
    count++;
    for (int i = 0; i < NUM_FEATURES; i++) {
      float delta = x.f[i] - mean[i];
      mean[i] += delta / count;
      float delta2 = x.f[i] - mean[i];
      m2[i] += delta * delta2;
    }
  }

  void finalize() {
    if (count < 2) return;
    for (int i = 0; i < NUM_FEATURES; i++) {
      float variance = m2[i] / (count - 1);
      float s = sqrtf(variance);
      std_dev[i] = (s > min_std[i]) ? s : min_std[i];
    }
    trained = true;
  }

  // Recompute exact mean & std_dev from the active sample bank (anchor + adapted samples)
  void fitFromBank(const FeatureVector bank[], uint8_t bankCount) {
    if (bankCount < 2) return;
    reset();
    for (uint8_t s = 0; s < bankCount; s++) {
      update(bank[s]);
    }
    finalize();
  }

  float zFeature(const FeatureVector &x, int i) const {
    if (!trained) return 0.0f;
    float z = (x.f[i] - mean[i]) / std_dev[i];
    if ((i == 3 || i == 4) && z < 0.0f) z *= 0.60f;
    if (i == 9 && z < 0.0f) z = 0.0f;
    if (z < -10.0f) z = -10.0f;
    if (z > 20.0f) z = 20.0f;
    return z;
  }

  float score(const FeatureVector &x) const {
    if (!trained) return 1e6f;
    float sum_sq = 0.0f;
    float max_z = 0.0f;
    for (int i = 0; i < NUM_FEATURES; i++) {
      float z = zFeature(x, i);
      float az = fabsf(z);
      if (az > max_z) max_z = az;
      sum_sq += z * z;
    }
    float rms_z = sqrtf(sum_sq / NUM_FEATURES);
    return 0.60f * rms_z + 0.40f * max_z;
  }
};

struct RegimeAutoencoder {
  static constexpr uint8_t IN_DIM  = NUM_FEATURES;
  static constexpr uint8_t HID_DIM = 5;
  static constexpr uint8_t MAX_SAMPLES = MAX_BANK_SAMPLES;

  bool ready = false;
  float w1[HID_DIM][IN_DIM];
  float b1[HID_DIM];
  float w2[IN_DIM][HID_DIM];
  float b2[IN_DIM];
  float errMean = 0.0f;
  float errStd  = 0.04f;
  uint32_t rngState = 0x2468ACE1;

  float nextRandSigned() {
    rngState ^= rngState << 13;
    rngState ^= rngState >> 17;
    rngState ^= rngState << 5;
    return ((float)(rngState & 0xFFFF) / 32767.5f) - 1.0f;
  }

  void forward(const float in[IN_DIM], float hid[HID_DIM], float out[IN_DIM]) const {
    for (int h = 0; h < HID_DIM; h++) {
      float sum = b1[h];
      for (int i = 0; i < IN_DIM; i++) sum += w1[h][i] * in[i];
      hid[h] = tanhf(sum);
    }
    for (int i = 0; i < IN_DIM; i++) {
      float sum = b2[i];
      for (int h = 0; h < HID_DIM; h++) sum += w2[i][h] * hid[h];
      out[i] = sum;
    }
  }

  float reconstructionError(const float in[IN_DIM]) const {
    float hid[HID_DIM], out[IN_DIM];
    forward(in, hid, out);
    float sqSum = 0.0f;
    for (int i = 0; i < IN_DIM; i++) {
      float d = out[i] - in[i];
      sqSum += d * d;
    }
    return sqrtf(sqSum / IN_DIM);
  }

  void train(const FeatureVector samples[], uint8_t count, const BaselineProfiler &base, uint16_t epochs = 150) {
    if (count < 2 || !base.trained) return;
    if (count > MAX_SAMPLES) count = MAX_SAMPLES;

    // Warm-start weights if already trained so online updates refine smoothly without forgetting
    if (!ready) {
      rngState = 0x2468ACE1;
      for (int h = 0; h < HID_DIM; h++) {
        b1[h] = 0.05f * nextRandSigned();
        for (int i = 0; i < IN_DIM; i++) {
          w1[h][i] = 0.22f * nextRandSigned();
          w2[i][h] = 0.22f * nextRandSigned();
        }
      }
      for (int i = 0; i < IN_DIM; i++) b2[i] = 0.0f;
    }

    float normData[MAX_SAMPLES][IN_DIM];
    for (uint8_t s = 0; s < count; s++) {
      for (int i = 0; i < IN_DIM; i++) {
        normData[s][i] = base.zFeature(samples[s], i) * 0.45f;
      }
    }

    const float lr = ready ? 0.015f : 0.025f;
    for (uint16_t epoch = 0; epoch < epochs; epoch++) {
      for (uint8_t s = 0; s < count; s++) {
        float inNoisy[IN_DIM];
        for (int i = 0; i < IN_DIM; i++) inNoisy[i] = normData[s][i] + 0.05f * nextRandSigned();

        float hid[HID_DIM], out[IN_DIM];
        forward(inNoisy, hid, out);

        float errOut[IN_DIM];
        for (int i = 0; i < IN_DIM; i++) errOut[i] = out[i] - normData[s][i];

        float gradH[HID_DIM];
        for (int h = 0; h < HID_DIM; h++) {
          float sum = 0.0f;
          for (int i = 0; i < IN_DIM; i++) sum += errOut[i] * w2[i][h];
          gradH[h] = sum * (1.0f - hid[h] * hid[h]);
        }

        for (int i = 0; i < IN_DIM; i++) {
          b2[i] -= lr * errOut[i];
          for (int h = 0; h < HID_DIM; h++) w2[i][h] -= lr * errOut[i] * hid[h];
        }
        for (int h = 0; h < HID_DIM; h++) {
          b1[h] -= lr * gradH[h];
          for (int i = 0; i < IN_DIM; i++) w1[h][i] -= lr * gradH[h] * inNoisy[i];
        }
      }
    }

    float sumErr = 0.0f;
    float errs[MAX_SAMPLES];
    for (uint8_t s = 0; s < count; s++) {
      errs[s] = reconstructionError(normData[s]);
      sumErr += errs[s];
    }
    errMean = sumErr / count;

    float varSum = 0.0f;
    for (uint8_t s = 0; s < count; s++) {
      float d = errs[s] - errMean;
      varSum += d * d;
    }
    float sDev = sqrtf(varSum / (count - 1));
    errStd = (sDev > 0.04f) ? sDev : 0.04f;
    ready = true;
  }

  float anomalyScore(const FeatureVector &feat, const BaselineProfiler &base) const {
    if (!ready || !base.trained) return 1e6f;
    float in[IN_DIM];
    for (int i = 0; i < IN_DIM; i++) in[i] = base.zFeature(feat, i) * 0.45f;
    float err = reconstructionError(in);
    float normDeviation = (err - errMean) / errStd;
    return (normDeviation > 0.0f) ? normDeviation : 0.0f;
  }
};

struct SlowWearMetrics {
  float emaMlScore    = 0.0f;
  float mlSlopePerSec = 0.0f;
  float tempSlopeCMin = 0.0f;
  bool  windowReady   = false;
};

struct SlowWearTracker {
  bool initialized = false;
  float emaMl   = 0.0f;
  float emaTemp = 25.0f;
  float bufMl[WEAR_SLOPE_WIN]   = {0};
  float bufTemp[WEAR_SLOPE_WIN] = {0};
  uint8_t count = 0;
  uint8_t idx = 0;

  void reset() {
    initialized = false;
    count = 0;
    idx = 0;
    memset(bufMl, 0, sizeof(bufMl));
    memset(bufTemp, 0, sizeof(bufTemp));
  }

  float olsSlope(const float *ring) const {
    if (count < 5) return 0.0f;
    uint8_t n = count;
    uint8_t start = (count < WEAR_SLOPE_WIN) ? 0 : idx;
    float meanX = 0.5f * (float)(n - 1);
    float meanY = 0.0f;
    for (uint8_t k = 0; k < n; k++) meanY += ring[(start + k) % WEAR_SLOPE_WIN];
    meanY /= (float)n;

    float num = 0.0f, den = 0.0f;
    for (uint8_t k = 0; k < n; k++) {
      float dx = (float)k - meanX;
      float dy = ring[(start + k) % WEAR_SLOPE_WIN] - meanY;
      num += dx * dy;
      den += dx * dx;
    }
    return (den > 1e-6f) ? (num / den) : 0.0f;
  }

  SlowWearMetrics update(float mlScore, float tempC) {
    if (!initialized) {
      emaMl = mlScore;
      emaTemp = tempC;
      initialized = true;
    } else {
      emaMl   += WEAR_EMA_ALPHA * (mlScore - emaMl);
      emaTemp += WEAR_EMA_ALPHA * (tempC   - emaTemp);
    }
    bufMl[idx]   = emaMl;
    bufTemp[idx] = emaTemp;
    idx = (idx + 1) % WEAR_SLOPE_WIN;
    if (count < WEAR_SLOPE_WIN) count++;

    SlowWearMetrics m;
    m.emaMlScore    = emaMl;
    m.mlSlopePerSec = olsSlope(bufMl);
    m.tempSlopeCMin = olsSlope(bufTemp) * 60.0f;
    m.windowReady   = (count >= 8);
    return m;
  }
};

// ============================================================================
// 5. GLOBALS, SAMPLE BANKS, INTER-CYCLE CANDIDATES & BUTTON FLAGS
// ============================================================================
float vReal[SAMPLES];
float vImag[SAMPLES];
float magSpec[SAMPLES / 2] = {0};

ArduinoFFT<float> FFT = ArduinoFFT<float>(vReal, vImag, SAMPLES, SAMPLING_FREQ);

BaselineProfiler baseNoLoad;
BaselineProfiler baseLoad;
RegimeAutoencoder mlNoLoad;
RegimeAutoencoder mlLoad;
SlowWearTracker wearTracker;

// Persistent known sample banks (Original Calibration + Adapted Runtime Samples)
FeatureVector noLoadBank[MAX_BANK_SAMPLES];
uint8_t noLoadBankCount  = 0;
uint8_t noLoadAnchorSize = 0; // Protects original calibration samples from overwrite
uint8_t noLoadWritePtr   = 0;

FeatureVector loadBank[MAX_BANK_SAMPLES];
uint8_t loadBankCount    = 0;
uint8_t loadAnchorSize   = 0;
uint8_t loadWritePtr     = 0;

// Inter-cycle candidate buffers (harvested during confident RUNNING, merged during IDLE)
FeatureVector cycleCandNoLoad[CYCLE_CAND_CAP];
uint8_t cycleCandNoLoadCount = 0;
uint8_t confidentNoLoadStreak = 0;

FeatureVector cycleCandLoad[CYCLE_CAND_CAP];
uint8_t cycleCandLoadCount   = 0;
uint8_t confidentLoadStreak  = 0;

uint32_t totalAdaptedSamples = 0;

SystemState currentState = STATE_CALIB_BG;
bool autoChainAllPhases = true;
bool machinePowerOn = false;
uint32_t stageStartMillis = 0;

uint8_t bgCount = 0;
float bgVibMean = 0.0f;
float bgVibM2   = 0.0f;
float idleVibThresh = BASE_IDLE_VIB_THRESH;

uint8_t activeStreak = 0;
uint8_t tier1DriftStreak = 0;
uint8_t tier1SustainedStreak = 0;
uint8_t tier3Streak = 0;
uint32_t runStartMillis = 0;

// In-memory ring buffer storing full frequency snapshots before batched Wi-Fi TX
TelemRecord telemRing[MAX_TELEM_RECORDS];
uint8_t telemHead  = 0;
uint8_t telemCount = 0;

bool pendingIncident = false;
String pendingIncidentType = "";
String pendingIncidentMsg = "";
uint32_t lastWifiAttemptMs = 0;

volatile bool reqBgFlag     = false;
volatile bool reqNoLoadFlag = false;
volatile bool reqLoadFlag   = false;
volatile bool reqResetFlag  = false;

volatile uint32_t lastBgMs     = 0;
volatile uint32_t lastNoLoadMs = 0;
volatile uint32_t lastLoadMs   = 0;
volatile uint32_t lastRstMs    = 0;
constexpr uint32_t BTN_DEBOUNCE_MS = 250;

void IRAM_ATTR onBgBtnISR() {
  uint32_t now = millis();
  if (now - lastBgMs >= BTN_DEBOUNCE_MS) { lastBgMs = now; reqBgFlag = true; }
}
void IRAM_ATTR onNoLoadBtnISR() {
  uint32_t now = millis();
  if (now - lastNoLoadMs >= BTN_DEBOUNCE_MS) { lastNoLoadMs = now; reqNoLoadFlag = true; }
}
void IRAM_ATTR onLoadBtnISR() {
  uint32_t now = millis();
  if (now - lastLoadMs >= BTN_DEBOUNCE_MS) { lastLoadMs = now; reqLoadFlag = true; }
}
void IRAM_ATTR onResetBtnISR() {
  uint32_t now = millis();
  if (now - lastRstMs >= BTN_DEBOUNCE_MS) { lastRstMs = now; reqResetFlag = true; }
}

// ============================================================================
// 5B. WI-FI & BATCHED MEMORY TELEMETRY SENDER (TRANSMITS EVERY 15s)
// ============================================================================
void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.printf("[WIFI] Connecting to \"%s\"", WIFI_SSID);

  uint32_t start = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - start < 10000)) {
    delay(500);
    Serial.print(".");
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("\n[WIFI] Connected! ESP32 IP: %s\n", WiFi.localIP().toString().c_str());
    configTime(GMT_OFFSET_SEC, DAYLIGHT_OFFSET_SEC, NTP_SERVER);
  } else {
    Serial.println("\n[WIFI] Connection timed out (buffering data in RAM; retrying in background).");
  }
}

int getCurrentHour() {
  struct tm timeinfo;
  if (getLocalTime(&timeinfo, 10)) {
    return timeinfo.tm_hour;
  }
  return (int)((millis() / 3600000UL) % 24);
}

void queueIncident(const char* type, const String& msg) {
  if (pendingIncident && pendingIncidentType == "FAIL" && String(type) != "FAIL") {
    return;
  }
  pendingIncident = true;
  pendingIncidentType = String(type);
  pendingIncidentMsg = msg;
}

void storeAndSendTelemetry(float latestDomFreq) {
  TelemRecord &rec = telemRing[telemHead];
  rec.domFreq = latestDomFreq;

  const float binsPerGroup = (float)(FFT_MAX_BIN - FFT_MIN_BIN + 1) / (float)SPEC_SEND_BINS;
  for (uint8_t g = 0; g < SPEC_SEND_BINS; g++) {
    uint16_t bStart = FFT_MIN_BIN + (uint16_t)(g * binsPerGroup);
    uint16_t bEnd   = FFT_MIN_BIN + (uint16_t)((g + 1) * binsPerGroup);
    if (bEnd > FFT_MAX_BIN + 1) bEnd = FFT_MAX_BIN + 1;

    float peakInBand = 0.0f;
    for (uint16_t b = bStart; b < bEnd; b++) {
      if (magSpec[b] > peakInBand) peakInBand = magSpec[b];
    }
    rec.spectrum[g] = peakInBand;
  }

  telemHead = (telemHead + 1) % MAX_TELEM_RECORDS;
  if (telemCount < MAX_TELEM_RECORDS) {
    telemCount++;
  }

  if (!pendingIncident && telemCount < TELEM_SEND_BATCH) {
    return;
  }

  if (WiFi.status() != WL_CONNECTED) {
    if (millis() - lastWifiAttemptMs > 15000) {
      lastWifiAttemptMs = millis();
      WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    }
    return;
  }

  uint8_t startIdx = (telemHead + MAX_TELEM_RECORDS - telemCount) % MAX_TELEM_RECORDS;

  String json;
  json.reserve(1024 + telemCount * 420);
  json = "{\"freq\":[";
  for (uint8_t k = 0; k < telemCount; k++) {
    uint8_t idx = (startIdx + k) % MAX_TELEM_RECORDS;
    json += String(telemRing[idx].domFreq, 2);
    if (k < telemCount - 1) json += ",";
  }

  uint8_t latestIdx = (telemHead + MAX_TELEM_RECORDS - 1) % MAX_TELEM_RECORDS;
  json += "],\"spectrum\":[";
  for (uint8_t g = 0; g < SPEC_SEND_BINS; g++) {
    json += String(telemRing[latestIdx].spectrum[g], 4);
    if (g < SPEC_SEND_BINS - 1) json += ",";
  }

  json += "],\"spectra\":[";
  for (uint8_t k = 0; k < telemCount; k++) {
    uint8_t idx = (startIdx + k) % MAX_TELEM_RECORDS;
    json += "[";
    for (uint8_t g = 0; g < SPEC_SEND_BINS; g++) {
      json += String(telemRing[idx].spectrum[g], 4);
      if (g < SPEC_SEND_BINS - 1) json += ",";
    }
    json += "]";
    if (k < telemCount - 1) json += ",";
  }

  json += "],\"incidents\":[";
  if (pendingIncident) {
    int hour = getCurrentHour();
    String safeMsg = pendingIncidentMsg;
    safeMsg.replace("\"", "'");
    json += "{\"hour\":" + String(hour) +
            ",\"type\":\"" + pendingIncidentType + "\"" +
            ",\"msg\":\"" + safeMsg + "\"}";
  }
  json += "]}";

  WiFiClient client;
  client.setTimeout(350);
  if (client.connect(LUMIA_IP, LUMIA_PORT)) {
    client.println(json);
    client.stop();
    telemCount = 0;
    pendingIncident = false;
  }
}

// ============================================================================
// 6. HARDWARE, PWM BUZZER & SENSOR READERS
// ============================================================================
void initBuzzerPWM() {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
  ledcAttach(BUZZER_PIN, BUZZER_FREQ_LOCK, BUZZER_LEDC_RES);
  ledcWriteTone(BUZZER_PIN, 0);
  ledcWrite(BUZZER_PIN, 0);
#else
  ledcSetup(BUZZER_LEDC_CH, BUZZER_FREQ_LOCK, BUZZER_LEDC_RES);
  ledcAttachPin(BUZZER_PIN, BUZZER_LEDC_CH);
  ledcWriteTone(BUZZER_LEDC_CH, 0);
  ledcWrite(BUZZER_LEDC_CH, 0);
#endif
}

void setBuzzerPWM(uint32_t freqHz) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
  if (freqHz == 0) { ledcWriteTone(BUZZER_PIN, 0); ledcWrite(BUZZER_PIN, 0); }
  else             { ledcWriteTone(BUZZER_PIN, freqHz); }
#else
  if (freqHz == 0) { ledcWriteTone(BUZZER_LEDC_CH, 0); ledcWrite(BUZZER_LEDC_CH, 0); }
  else             { ledcWriteTone(BUZZER_LEDC_CH, freqHz); }
#endif
}

void setMachinePower(bool powerOn) {
  machinePowerOn = powerOn;
  bool pinHigh = RELAY_HIGH_OPENS_NC ? !powerOn : powerOn;
  digitalWrite(RELAY_PIN, pinHigh ? HIGH : LOW);
}

inline float readPiezoVoltsRaw() {
  return analogRead(PIEZO_ADC_PIN) * ADC_TO_VOLTS;
}

float readNtcTempC() {
  (void)analogRead(NTC_ADC_PIN);
  (void)analogRead(NTC_ADC_PIN);
  delayMicroseconds(50);

  uint32_t sum = 0;
  for (int i = 0; i < 16; i++) sum += analogRead(NTC_ADC_PIN);
  float adc = sum / 16.0f;

  if (adc < 1.0f) adc = 1.0f;
  if (adc > 4094.0f) adc = 4094.0f;

  float rNtc = NTC_THERMISTOR_TO_VCC
                 ? NTC_SERIES_R * (4095.0f / adc - 1.0f)
                 : NTC_SERIES_R / (4095.0f / adc - 1.0f);

  float steinhart = logf(rNtc / NTC_NOMINAL_R) / NTC_BETA + (1.0f / 298.15f);
  return (1.0f / steinhart) - 273.15f;
}

// ============================================================================
// 7. DETERMINISTIC 1-SECOND ACQUISITION & UNFILTERED SPECTRAL EXTRACTION
// ============================================================================
float bandEnergyAround(float centerHz, float halfWidthHz) {
  int16_t bLow  = (int16_t)floorf((centerHz - halfWidthHz) * SAMPLES / SAMPLING_FREQ);
  int16_t bHigh = (int16_t)ceilf((centerHz + halfWidthHz) * SAMPLES / SAMPLING_FREQ);
  if (bLow < (int16_t)FFT_MIN_BIN) bLow = FFT_MIN_BIN;
  if (bHigh > (int16_t)FFT_MAX_BIN) bHigh = FFT_MAX_BIN;

  float eSum = 0.0f;
  for (int16_t b = bLow; b <= bHigh; b++) eSum += magSpec[b] * magSpec[b];
  return eSum;
}

FeatureVector acquireAndExtractFeatures() {
  FeatureVector feat = {0};

  for (int k = 0; k < 4; k++) (void)analogRead(PIEZO_ADC_PIN);
  delayMicroseconds(80);

  uint32_t nextTick = micros();
  float vibSum = 0.0f;

  for (uint16_t i = 0; i < SAMPLES; i++) {
    while ((int32_t)(micros() - nextTick) < 0) {}
    nextTick += SAMPLE_PERIOD_US;

    float raw = readPiezoVoltsRaw();
    vReal[i] = raw;
    vImag[i] = 0.0f;
    vibSum += raw;
  }

  float vibMean = vibSum / SAMPLES;
  float sumSq = 0.0f, sumQuad = 0.0f, peak = 0.0f;

  for (uint16_t i = 0; i < SAMPLES; i++) {
    float ac = vReal[i] - vibMean;
    vReal[i] = ac;

    float x2 = ac * ac;
    sumSq += x2;
    sumQuad += x2 * x2;
    float ax = fabsf(ac);
    if (ax > peak) peak = ax;
  }

  float variance = sumSq / SAMPLES;
  float rms = sqrtf(variance);
  float crest = peak / (rms + 1e-6f);
  float kurt = (variance > 1e-10f) ? ((sumQuad / SAMPLES) / (variance * variance)) : 3.0f;

  FFT.windowing(FFTWindow::Hann, FFTDirection::Forward);
  FFT.compute(FFTDirection::Forward);
  FFT.complexToMagnitude();

  const float normFactor = 4.0f / (float)SAMPLES;
  uint16_t peakBin = FFT_MIN_BIN;
  float maxClusterEnergy = 0.0f;
  float sumMag = 0.0f;
  uint16_t binCount = 0;

  float weightedFreqSum = 0.0f;
  float totalEnergySum  = 0.0f;
  float bandMidSq = 0.0f, band260_420Sq = 0.0f, band420_950Sq = 0.0f;

  for (uint16_t bin = FFT_MIN_BIN; bin <= FFT_MAX_BIN; bin++) {
    float mag = vReal[bin] * normFactor;
    magSpec[bin] = mag;
    sumMag += mag;
    binCount++;
  }

  for (uint16_t bin = FFT_MIN_BIN; bin <= FFT_MAX_BIN; bin++) {
    float freq   = (bin * SAMPLING_FREQ) / SAMPLES;
    float mag    = magSpec[bin];
    float energy = mag * mag;

    float eL = (bin > FFT_MIN_BIN) ? (magSpec[bin - 1] * magSpec[bin - 1]) : 0.0f;
    float eR = (bin < FFT_MAX_BIN) ? (magSpec[bin + 1] * magSpec[bin + 1]) : 0.0f;
    float clusterE = eL + energy + eR;

    if (clusterE > maxClusterEnergy) {
      maxClusterEnergy = clusterE;
      peakBin = bin;
    }

    weightedFreqSum += freq * energy;
    totalEnergySum  += energy;

    if (freq >= 80.0f && freq < 260.0f)        bandMidSq     += energy;
    else if (freq >= 260.0f && freq < 420.0f)  band260_420Sq += energy;
    else if (freq >= 420.0f)                   band420_950Sq += energy;
  }

  float meanSpecFloor = (binCount > 0) ? (sumMag / (float)binCount) : 1e-6f;
  float peakMag = magSpec[peakBin];
  float prominence = peakMag / (meanSpecFloor + 1e-6f);

  bool inActiveCalib = (currentState == STATE_CALIB_NOLOAD || currentState == STATE_CALIB_LOAD);
  bool signalPresent = inActiveCalib || (rms > idleVibThresh * 0.65f);

  float domFreq = 0.0f;
  if (signalPresent && peakMag > 1e-6f) {
    float interpBin = (float)peakBin;
    if (peakBin > FFT_MIN_BIN && peakBin < FFT_MAX_BIN) {
      float yL = magSpec[peakBin - 1];
      float yC = magSpec[peakBin];
      float yR = magSpec[peakBin + 1];
      float denom = (yL - 2.0f * yC + yR);
      if (fabsf(denom) > 1e-9f) {
        float delta = 0.5f * (yL - yR) / denom;
        if (delta > -0.5f && delta < 0.5f) interpBin += delta;
      }
    }
    domFreq = (prominence >= PEAK_PROMINENCE_MIN)
                ? ((interpBin * SAMPLING_FREQ) / SAMPLES)
                : ((totalEnergySum > 1e-9f) ? (weightedFreqSum / totalEnergySum) : ((interpBin * SAMPLING_FREQ) / SAMPLES));
  }

  float safeTotalEnergy = totalEnergySum + 1e-9f;
  float specCentroid    = (totalEnergySum > 1e-9f) ? (weightedFreqSum / safeTotalEnergy) : domFreq;
  float midBandRatio    = bandMidSq     / safeTotalEnergy;
  float b260_420Ratio   = band260_420Sq / safeTotalEnergy;
  float b420_950Ratio   = band420_950Sq / safeTotalEnergy;

  float harmonicRatio = 0.0f;
  if (domFreq >= 8.0f) {
    float e1 = bandEnergyAround(domFreq, 4.0f);
    float e2 = (domFreq * 2.0f < 944.0f) ? bandEnergyAround(domFreq * 2.0f, 6.0f) : 0.0f;
    float e3 = (domFreq * 3.0f < 942.0f) ? bandEnergyAround(domFreq * 3.0f, 8.0f) : 0.0f;
    harmonicRatio = (e2 + e3) / (e1 + 1e-7f);
  }

  float tempC = readNtcTempC();

  feat.f[0] = rms;
  feat.f[1] = crest;
  feat.f[2] = kurt;
  feat.f[3] = domFreq;
  feat.f[4] = specCentroid;
  feat.f[5] = harmonicRatio;
  feat.f[6] = midBandRatio;
  feat.f[7] = b260_420Ratio;
  feat.f[8] = b420_950Ratio;
  feat.f[9] = tempC;
  return feat;
}

// ============================================================================
// 8. INTER-CYCLE SELF-IMPROVEMENT & 3-PHASE CALIBRATION
// ============================================================================
bool isSystemCalibrated() {
  return baseNoLoad.trained || baseLoad.trained;
}

const char* stateToString(SystemState s) {
  switch (s) {
    case STATE_CALIB_BG:        return "1:CALIB_BG";
    case STATE_CALIB_NOLOAD:    return "2:CALIB_NOLOAD";
    case STATE_CALIB_LOAD:      return "3:CALIB_LOAD";
    case STATE_IDLE:            return "IDLE";
    case STATE_RUNNING:         return "RUNNING";
    case STATE_PENDING_LOCKOUT: return "PENDING_LOCKOUT";
    case STATE_LOCKED_OUT:      return "LOCKED_OUT";
    case STATE_CRITICAL_CUTOFF: return "CRITICAL_CUTOFF";
    default:                    return "UNKNOWN";
  }
}

void discardCycleCandidates() {
  cycleCandNoLoadCount  = 0;
  cycleCandLoadCount    = 0;
  confidentNoLoadStreak = 0;
  confidentLoadStreak   = 0;
}

void clearFaultStreaks() {
  activeStreak = 0;
  tier1DriftStreak = 0;
  tier1SustainedStreak = 0;
  tier3Streak = 0;
  wearTracker.reset();
  discardCycleCandidates();
}

// Harvests high-confidence normal samples mid-cycle without mutating active baselines
void collectConfidentCycleSample(const FeatureVector &feat, float zNoLoad, float mlNoLoadS,
                                 float zLoad, float mlLoadS, const SlowWearMetrics &wear) {
  // Never harvest if any fault/wear streak or rapid thermal rise is active
  if (tier1DriftStreak > 0 || tier1SustainedStreak > 0 || tier3Streak > 0) {
    discardCycleCandidates();
    return;
  }
  if (wear.windowReady && wear.tempSlopeCMin > 1.0f) {
    confidentNoLoadStreak = 0;
    confidentLoadStreak   = 0;
    return;
  }

  // Decide which regime clearly owns this sample (with separation margin)
  bool matchNoLoad = baseNoLoad.trained && mlNoLoad.ready &&
                     (mlNoLoadS <= SELF_LEARN_MAX_ML) && (zNoLoad <= SELF_LEARN_MAX_Z) &&
                     (!baseLoad.trained || mlNoLoadS + 0.25f < mlLoadS);

  bool matchLoad   = baseLoad.trained && mlLoad.ready &&
                     (mlLoadS <= SELF_LEARN_MAX_ML) && (zLoad <= SELF_LEARN_MAX_Z) &&
                     (!baseNoLoad.trained || mlLoadS + 0.25f < mlNoLoadS);

  if (matchNoLoad) {
    confidentNoLoadStreak++;
    confidentLoadStreak = 0;
    if (confidentNoLoadStreak >= CONFIDENT_STREAK_MIN && cycleCandNoLoadCount < CYCLE_CAND_CAP) {
      cycleCandNoLoad[cycleCandNoLoadCount++] = feat;
      confidentNoLoadStreak = 0; // Space out accepted samples across the cycle
    }
  } else if (matchLoad) {
    confidentLoadStreak++;
    confidentNoLoadStreak = 0;
    if (confidentLoadStreak >= CONFIDENT_STREAK_MIN && cycleCandLoadCount < CYCLE_CAND_CAP) {
      cycleCandLoad[cycleCandLoadCount++] = feat;
      confidentLoadStreak = 0;
    }
  } else {
    confidentNoLoadStreak = 0;
    confidentLoadStreak   = 0;
  }
}

// Called safely between working cycles (RUNNING -> IDLE) to merge & retrain
void consolidateInterCycleLearning() {
  bool updatedAny = false;

  if (cycleCandNoLoadCount > 0 && baseNoLoad.trained) {
    for (uint8_t k = 0; k < cycleCandNoLoadCount; k++) {
      if (noLoadBankCount < MAX_BANK_SAMPLES) {
        noLoadBank[noLoadBankCount++] = cycleCandNoLoad[k];
      } else {
        // Ring-replace only post-calibration slots (keep original anchors [0 .. noLoadAnchorSize-1])
        noLoadBank[noLoadWritePtr] = cycleCandNoLoad[k];
        noLoadWritePtr++;
        if (noLoadWritePtr >= MAX_BANK_SAMPLES) noLoadWritePtr = noLoadAnchorSize;
      }
      totalAdaptedSamples++;
    }
    baseNoLoad.fitFromBank(noLoadBank, noLoadBankCount);
    mlNoLoad.train(noLoadBank, noLoadBankCount, baseNoLoad, 60);
    Serial.printf("[SELF-LEARN] Merged +%d NO-LOAD samples -> Bank=%d/%d (VIB=%.4fV, DOM_F=%.1fHz)\n",
                  cycleCandNoLoadCount, noLoadBankCount, MAX_BANK_SAMPLES,
                  baseNoLoad.mean[0], baseNoLoad.mean[3]);
    updatedAny = true;
  }

  if (cycleCandLoadCount > 0 && baseLoad.trained) {
    for (uint8_t k = 0; k < cycleCandLoadCount; k++) {
      if (loadBankCount < MAX_BANK_SAMPLES) {
        loadBank[loadBankCount++] = cycleCandLoad[k];
      } else {
        loadBank[loadWritePtr] = cycleCandLoad[k];
        loadWritePtr++;
        if (loadWritePtr >= MAX_BANK_SAMPLES) loadWritePtr = loadAnchorSize;
      }
      totalAdaptedSamples++;
    }
    baseLoad.fitFromBank(loadBank, loadBankCount);
    mlLoad.train(loadBank, loadBankCount, baseLoad, 60);
    Serial.printf("[SELF-LEARN] Merged +%d LOAD samples -> Bank=%d/%d (VIB=%.4fV, DOM_F=%.1fHz)\n",
                  cycleCandLoadCount, loadBankCount, MAX_BANK_SAMPLES,
                  baseLoad.mean[0], baseLoad.mean[3]);
    updatedAny = true;
  }

  if (updatedAny && bgCount > 0 && baseNoLoad.trained && baseNoLoad.mean[0] > bgVibMean * 1.10f) {
    idleVibThresh = bgVibMean + 0.40f * (baseNoLoad.mean[0] - bgVibMean);
  }

  discardCycleCandidates();
}

void startPhase1Background(bool chainNext) {
  autoChainAllPhases = chainNext;
  clearFaultStreaks();
  bgCount = 0;
  bgVibMean = 0.0f;
  bgVibM2 = 0.0f;
  idleVibThresh = BASE_IDLE_VIB_THRESH;

  setBuzzerPWM(0);
  setMachinePower(false);
  stageStartMillis = millis();
  currentState = STATE_CALIB_BG;

  Serial.println("[PHASE 1/3 - BACKGROUND] Relay OFF — measuring 5s background noise floor...");
}

void startPhase2NoLoad(bool chainToLoad) {
  autoChainAllPhases = chainToLoad;
  baseNoLoad.reset();
  mlNoLoad.ready = false;
  noLoadBankCount  = 0;
  noLoadAnchorSize = 0;
  clearFaultStreaks();

  setBuzzerPWM(0);
  setMachinePower(true);
  stageStartMillis = millis();
  currentState = STATE_CALIB_NOLOAD;

  Serial.printf("[PHASE 2/3 - NO LOAD] Relay ON — run machine EMPTY for %ds...\n",
                NOLOAD_CALIB_WINDOWS);
}

void startPhase3Load() {
  autoChainAllPhases = false;
  baseLoad.reset();
  mlLoad.ready = false;
  loadBankCount  = 0;
  loadAnchorSize = 0;
  clearFaultStreaks();

  setBuzzerPWM(0);
  setMachinePower(true);
  stageStartMillis = millis();
  currentState = STATE_CALIB_LOAD;

  Serial.printf("[PHASE 3/3 - UNDER LOAD] Relay ON — operate machine UNDER NORMAL LOAD for %ds...\n",
                LOAD_CALIB_WINDOWS);
}

void resetFromFailure() {
  clearFaultStreaks();
  runStartMillis = millis();
  setBuzzerPWM(0);

  if (!isSystemCalibrated()) {
    startPhase1Background(true);
  } else {
    setMachinePower(true);
    currentState = STATE_IDLE;
    Serial.println("[RESET] Fault cleared, PWM Buzzer OFF, power restored to IDLE.");
  }
}

void updateActuators(SystemState state) {
  static bool toggle = false;
  toggle = !toggle;

  if (state == STATE_CRITICAL_CUTOFF) {
    setBuzzerPWM(toggle ? BUZZER_FREQ_CRIT_A : BUZZER_FREQ_CRIT_B);
  } else if (state == STATE_LOCKED_OUT) {
    setBuzzerPWM(toggle ? BUZZER_FREQ_LOCK : 0);
  } else {
    setBuzzerPWM(0);
  }
}

void evaluateStateMachine(const FeatureVector &feat, float zNoLoad, float mlNoLoadS,
                          float zLoad, float mlLoadS, float zScore, float mlScore,
                          const SlowWearMetrics &wear, const char *regimeTag) {
  float vibRms = feat.f[0];
  float tempC  = feat.f[9];
  bool applianceActive = (vibRms > idleVibThresh);

  // PHASE 1: BACKGROUND NOISE
  if (currentState == STATE_CALIB_BG) {
    setMachinePower(false);
    setBuzzerPWM(0);

    if (millis() - stageStartMillis < STAGE_SETTLE_MS) {
      Serial.println("[PHASE 1/3] Waiting for spin-down...");
      return;
    }

    bgCount++;
    float delta = vibRms - bgVibMean;
    bgVibMean += delta / bgCount;
    float delta2 = vibRms - bgVibMean;
    bgVibM2 += delta * delta2;

    Serial.printf("[PHASE 1/3] Background %d/%d (VIB=%.4fV, TEMP=%.1fC)\n",
                  bgCount, BG_CALIB_WINDOWS, vibRms, tempC);

    if (bgCount >= BG_CALIB_WINDOWS) {
      float bgStd = (bgCount > 1) ? sqrtf(bgVibM2 / (bgCount - 1)) : 0.0005f;
      if (bgStd < 0.0003f) bgStd = 0.0003f;
      float autoThresh = bgVibMean + 2.5f * bgStd;
      idleVibThresh = (autoThresh > BASE_IDLE_VIB_THRESH) ? autoThresh : BASE_IDLE_VIB_THRESH;

      Serial.printf("[PHASE 1/3 DONE] BG_MEAN=%.4fV, BG_STD=%.4fV -> IDLE_THRESH=%.4fV\n",
                    bgVibMean, bgStd, idleVibThresh);

      if (autoChainAllPhases) {
        startPhase2NoLoad(true);
      } else {
        setMachinePower(true);
        currentState = isSystemCalibrated() ? STATE_IDLE : STATE_CALIB_NOLOAD;
        if (currentState == STATE_CALIB_NOLOAD) startPhase2NoLoad(false);
      }
    }
    return;
  }

  // PHASE 2: WORK UNDER NO LOAD
  if (currentState == STATE_CALIB_NOLOAD) {
    setMachinePower(true);
    setBuzzerPWM(0);

    uint32_t elapsed = millis() - stageStartMillis;
    if (elapsed < STAGE_SETTLE_MS) {
      Serial.println("[PHASE 2/3] Waiting for spin-up...");
      return;
    }

    bool readyToRecord = applianceActive || (elapsed >= CALIB_WAIT_MAX_MS);
    if (!readyToRecord) {
      Serial.printf("[PHASE 2/3] Waiting for no-load signal (VIB=%.4fV / %.4fV)...\n",
                    vibRms, idleVibThresh);
      return;
    }

    if (noLoadBankCount < NOLOAD_CALIB_WINDOWS) {
      noLoadBank[noLoadBankCount++] = feat;
      baseNoLoad.update(feat);
    }

    Serial.printf("[PHASE 2/3] No-Load %d/%d (VIB=%.4fV, DOM_F=%.1fHz, CENT_F=%.1fHz)\n",
                  noLoadBankCount, NOLOAD_CALIB_WINDOWS, vibRms, feat.f[3], feat.f[4]);

    if (noLoadBankCount >= NOLOAD_CALIB_WINDOWS) {
      noLoadAnchorSize = noLoadBankCount;
      noLoadWritePtr   = noLoadAnchorSize;
      baseNoLoad.finalize();
      mlNoLoad.train(noLoadBank, noLoadBankCount, baseNoLoad, 150);

      if (bgCount > 0 && baseNoLoad.mean[0] > bgVibMean * 1.10f) {
        idleVibThresh = bgVibMean + 0.40f * (baseNoLoad.mean[0] - bgVibMean);
      }

      Serial.printf("[PHASE 2/3 DONE] No-Load learned (VIB=%.4fV, DOM_F=%.1fHz, IDLE_THRESH=%.4fV)!\n",
                    baseNoLoad.mean[0], baseNoLoad.mean[3], idleVibThresh);

      if (autoChainAllPhases) {
        startPhase3Load();
      } else {
        wearTracker.reset();
        currentState = STATE_RUNNING;
        runStartMillis = millis();
      }
    }
    return;
  }

  // PHASE 3: WORK UNDER LOAD
  if (currentState == STATE_CALIB_LOAD) {
    setMachinePower(true);
    setBuzzerPWM(0);

    uint32_t elapsed = millis() - stageStartMillis;
    if (elapsed < STAGE_SETTLE_MS) {
      Serial.println("[PHASE 3/3] Apply normal working load now...");
      return;
    }

    bool readyToRecord = applianceActive || (elapsed >= CALIB_WAIT_MAX_MS);
    if (!readyToRecord) {
      Serial.printf("[PHASE 3/3] Waiting for loaded signal (VIB=%.4fV / %.4fV)...\n",
                    vibRms, idleVibThresh);
      return;
    }

    if (loadBankCount < LOAD_CALIB_WINDOWS) {
      loadBank[loadBankCount++] = feat;
      baseLoad.update(feat);
    }

    Serial.printf("[PHASE 3/3] Under-Load %d/%d (VIB=%.4fV, DOM_F=%.1fHz, CENT_F=%.1fHz)\n",
                  loadBankCount, LOAD_CALIB_WINDOWS, vibRms, feat.f[3], feat.f[4]);

    if (loadBankCount >= LOAD_CALIB_WINDOWS) {
      loadAnchorSize = loadBankCount;
      loadWritePtr   = loadAnchorSize;
      baseLoad.finalize();
      mlLoad.train(loadBank, loadBankCount, baseLoad, 150);
      wearTracker.reset();
      currentState = STATE_RUNNING;
      runStartMillis = millis();
      Serial.printf("[PHASE 3/3 DONE] Under-Load learned (VIB=%.4fV, DOM_F=%.1fHz)! Self-learning active.\n",
                    baseLoad.mean[0], baseLoad.mean[3]);
    }
    return;
  }

  // RUNTIME MONITORING
  if (!isSystemCalibrated()) {
    setMachinePower(true);
    return;
  }

  if (currentState == STATE_LOCKED_OUT || currentState == STATE_CRITICAL_CUTOFF) {
    setMachinePower(false);
    discardCycleCandidates();
    return;
  }

  if (currentState == STATE_IDLE) {
    if (applianceActive) {
      activeStreak++;
      if (activeStreak >= DEBOUNCE_COUNT) {
        currentState = STATE_RUNNING;
        runStartMillis = millis();
        tier1DriftStreak = 0;
        tier1SustainedStreak = 0;
        tier3Streak = 0;
        discardCycleCandidates();
        Serial.println("[EVENT] Machine started.");
      }
    } else {
      activeStreak = 0;
    }
    return;
  }

  // TRANSITION: RUNNING / PENDING_LOCKOUT -> IDLE (Between two working cycles!)
  if ((currentState == STATE_RUNNING || currentState == STATE_PENDING_LOCKOUT) && !applianceActive) {
    activeStreak = 0;
    if (currentState == STATE_PENDING_LOCKOUT) {
      discardCycleCandidates(); // Never learn from a cycle that flagged wear
      setMachinePower(false);
      currentState = STATE_LOCKED_OUT;
      Serial.println("[TIER 1 ACTUATION] Cycle finished -> Power LOCKED OUT, PWM Buzzer ON.");
      queueIncident("FAIL", "Cycle lockout (EMA=" + String(wear.emaMlScore, 2) + ")");
    } else {
      currentState = STATE_IDLE;
      Serial.println("[EVENT] Cycle finished -> IDLE. Consolidating confident samples...");
      consolidateInterCycleLearning();
    }
    return;
  }

  if (millis() - runStartMillis < 1500) return;

  float refVibMax = baseLoad.trained ? baseLoad.mean[0] : baseNoLoad.mean[0];
  if (refVibMax < 0.012f) refVibMax = 0.012f;
  float refTemp   = baseLoad.trained ? baseLoad.mean[9] : baseNoLoad.mean[9];

  // 1. FAST CHANNEL (Tier 3 Immediate Cutoff -> FAIL incident on Lumia)
  bool hardCritical = (tempC > CRIT_TEMP_C) || (vibRms > refVibMax * CRIT_VIB_MULT);
  bool mlCritical   = (mlScore >= ML_TIER3_THRESH) && (zScore >= Z_TIER3_THRESH);

  if (hardCritical || mlCritical) {
    tier3Streak++;
    discardCycleCandidates();
    if (tier3Streak >= DEBOUNCE_COUNT) {
      setMachinePower(false);
      currentState = STATE_CRITICAL_CUTOFF;
      Serial.printf("[TIER 3 CRITICAL] MODE=%s | DOM_F=%.1fHz | TEMP=%.1fC | ML=%.2f | Z=%.2f -> Power CUT OFF!\n",
                    regimeTag, feat.f[3], tempC, mlScore, zScore);

      String reason = (tempC > CRIT_TEMP_C)
                        ? ("Overtemp " + String(tempC, 1) + "C")
                        : ("Critical vib/ML=" + String(mlScore, 1));
      queueIncident("FAIL", reason);
      return;
    }
  } else {
    tier3Streak = 0;
  }

  // 2. SLOW / STEP CHANNEL (Tier 1 Progressive Wear -> WARN incident on Lumia)
  bool gradualDrift = wear.windowReady &&
                      (wear.emaMlScore >= ML_TIER1_THRESH) &&
                      (wear.mlSlopePerSec >= WEAR_SLOPE_MIN);

  bool sustainedThermalDrift = wear.windowReady &&
                               (tempC > refTemp + 4.5f) &&
                               (wear.tempSlopeCMin >= TEMP_SLOPE_WARN_CM);

  if (gradualDrift || sustainedThermalDrift) tier1DriftStreak++;
  else tier1DriftStreak = 0;

  if (wear.emaMlScore >= ML_TIER1_THRESH) tier1SustainedStreak++;
  else tier1SustainedStreak = 0;

  if ((tier1DriftStreak >= DEBOUNCE_COUNT || tier1SustainedStreak >= SUSTAINED_STEP_SEC) &&
      currentState == STATE_RUNNING) {
    discardCycleCandidates();
    currentState = STATE_PENDING_LOCKOUT;
    Serial.printf("[TIER 1 WEAR] MODE=%s | EMA_ML=%.2f | SLOPE=%.3f/s -> Will lock out after cycle.\n",
                  regimeTag, wear.emaMlScore, wear.mlSlopePerSec);
    queueIncident("WARN", "Progressive wear (ML=" + String(wear.emaMlScore, 2) + ")");
    return;
  }

  // 3. ONLINE CANDIDATE HARVESTING (When healthy & clearly matching No-Load or Load)
  if (currentState == STATE_RUNNING) {
    collectConfidentCycleSample(feat, zNoLoad, mlNoLoadS, zLoad, mlLoadS, wear);
  }
}

// ============================================================================
// 9. SETUP & MAIN LOOP
// ============================================================================
void setup() {
  Serial.begin(115200);
  delay(500);

  pinMode(RELAY_PIN, OUTPUT);
  initBuzzerPWM();
  setBuzzerPWM(0);

  pinMode(BTN_LEARN_BG_PIN, INPUT_PULLUP);
  pinMode(BTN_LEARN_NOLOAD_PIN, INPUT_PULLUP);
  pinMode(BTN_LEARN_LOAD_PIN, INPUT_PULLUP);
  pinMode(BTN_RESET_PIN, INPUT_PULLUP);

  attachInterrupt(digitalPinToInterrupt(BTN_LEARN_BG_PIN),     onBgBtnISR,     FALLING);
  attachInterrupt(digitalPinToInterrupt(BTN_LEARN_NOLOAD_PIN), onNoLoadBtnISR, FALLING);
  attachInterrupt(digitalPinToInterrupt(BTN_LEARN_LOAD_PIN),   onLoadBtnISR,   FALLING);
  attachInterrupt(digitalPinToInterrupt(BTN_RESET_PIN),        onResetBtnISR,  FALLING);

  pinMode(PIEZO_ADC_PIN, INPUT);
  pinMode(NTC_ADC_PIN, INPUT);

  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);

  connectWiFi();

  Serial.println("\n=== Monitor: Self-Improving Dual-Manifold ML + 15s RAM-Buffered Telemetry ===");
  Serial.println("Buttons: [GPIO 26] 1:Background | [GPIO 33] 2:No-Load | [GPIO 27] 3:Under-Load | [GPIO 25] Reset");
  Serial.println("Serial : [1/I] Background | [2/N] No-Load | [3/L] Under-Load | [C] Chain All 3 | [R] Reset | [T] Test Buzzer");

  startPhase1Background(true);
}

void loop() {
  if (reqResetFlag || digitalRead(BTN_RESET_PIN) == LOW) {
    reqResetFlag = false;
    resetFromFailure();
  } else if (reqBgFlag || digitalRead(BTN_LEARN_BG_PIN) == LOW) {
    reqBgFlag = false;
    startPhase1Background(false);
  } else if (reqNoLoadFlag || digitalRead(BTN_LEARN_NOLOAD_PIN) == LOW) {
    reqNoLoadFlag = false;
    startPhase2NoLoad(false);
  } else if (reqLoadFlag || digitalRead(BTN_LEARN_LOAD_PIN) == LOW) {
    reqLoadFlag = false;
    startPhase3Load();
  }

  while (Serial.available()) {
    char cmd = toupper(Serial.read());
    if      (cmd == '1' || cmd == 'I') startPhase1Background(false);
    else if (cmd == '2' || cmd == 'N') startPhase2NoLoad(false);
    else if (cmd == '3' || cmd == 'L') startPhase3Load();
    else if (cmd == 'C')               startPhase1Background(true);
    else if (cmd == 'R')               resetFromFailure();
    else if (cmd == 'T') {
      Serial.println("[TEST] Pulsing PWM buzzer (GPIO 22) at 2500 Hz for 600ms...");
      setBuzzerPWM(2500);
      delay(600);
      setBuzzerPWM(0);
    }
  }

  FeatureVector feat = acquireAndExtractFeatures();

  float zNoLoad   = baseNoLoad.trained ? baseNoLoad.score(feat) : 1e6f;
  float zLoad     = baseLoad.trained   ? baseLoad.score(feat)   : 1e6f;
  float mlNoLoadS = mlNoLoad.ready     ? mlNoLoad.anomalyScore(feat, baseNoLoad) : 1e6f;
  float mlLoadS   = mlLoad.ready       ? mlLoad.anomalyScore(feat, baseLoad)     : 1e6f;

  float zScore  = 0.0f;
  float mlScore = 0.0f;
  const char *regimeTag = "UNCAL";

  if (isSystemCalibrated()) {
    if (mlLoadS <= mlNoLoadS) {
      mlScore   = mlLoadS;
      zScore    = zLoad;
      regimeTag = "LOAD";
    } else {
      mlScore   = mlNoLoadS;
      zScore    = zNoLoad;
      regimeTag = "NOLOAD";
    }
  }
  bool inCalib = (currentState == STATE_CALIB_BG ||
                  currentState == STATE_CALIB_NOLOAD ||
                  currentState == STATE_CALIB_LOAD);

  SlowWearMetrics wear = inCalib ? SlowWearMetrics{} : wearTracker.update(mlScore, feat.f[9]);

  evaluateStateMachine(feat, zNoLoad, mlNoLoadS, zLoad, mlLoadS, zScore, mlScore, wear, regimeTag);
  updateActuators(currentState);
  storeAndSendTelemetry(feat.f[3]);

  Serial.printf("STATE:%-15s | REG:%-6s | ML:%5.2f (EMA:%4.2f) | Z:%5.2f | TEMP:%5.1fC | VIB:%.4fV | DOM_F:%5.1fHz | BANK:%d/%d (+%lu)\n",
                stateToString(currentState), regimeTag,
                mlScore, wear.emaMlScore, zScore,
                feat.f[9], feat.f[0], feat.f[3],
                noLoadBankCount, loadBankCount, (unsigned long)totalAdaptedSamples);
}