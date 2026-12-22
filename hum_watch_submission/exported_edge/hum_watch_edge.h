/*
 * HUM WATCH — Offline Radio-Less Edge Inference Header (C99)
 * Target MCU : STM32G474RET6 (ARM Cortex-M4F, 170 MHz, radio-less)
 * Recommended: Minimal-3ch (Vib240/360+dT, Q15)
 * Est. Flash : 19458 / 524288 bytes
 * Est. SRAM  : 3168 / 131072 bytes
 * Est. BOM   : $91.20 USD ([CATEGORY D: pending receipts])
 *
 * SECURITY   : ZERO Wi-Fi, Bluetooth, cellular, or RF stack dependencies.
 * GOVERNANCE : Strictly advisory triage output. Never drives breaker relays.
 * PROVENANCE : Auto-generated from [CATEGORY A: SIMULATION ONLY] Python pipeline.
 */

#ifndef HUM_WATCH_EDGE_H
#define HUM_WATCH_EDGE_H

#include <stdint.h>
#include <stdbool.h>

#define HW_NUM_FEATURES      9
#define HW_PERSISTENCE_K     6
#define HW_PERSISTENCE_M     8
#define HW_Q_HAT             3.807710f
#define HW_Q_HAT_THERMAL     6.560379f
#define HW_WEIGHT_VIB        0.417567f
#define HW_WEIGHT_MIC        0.400000f
#define HW_WEIGHT_TH         0.182433f
#define HW_CONCORDANCE_BONUS 0.409162f
#define HW_WATCH_RATIO       0.800000f
#define HW_ALPHA_CONFORMAL   0.008240f

typedef enum {
    HW_STATE_NORMAL = 0,
    HW_STATE_WATCH = 1,
    HW_STATE_INSPECT_SOON = 2,
    HW_STATE_UNCERTAIN = 3,
    HW_STATE_DRIFT_REBASELINE = 4
} hw_triage_state_t;

typedef struct {
    float features[HW_NUM_FEATURES]; /* vib[0..3], mic[4..7], delta_t[8] */
    float voltage_pu;
    float current_pu;
    float ambient_c;
    bool  quality_valid;
    bool  drift_discontinuity_flag;
} hw_window_input_t;

typedef struct {
    uint8_t exceed_ring[HW_PERSISTENCE_M];
    uint8_t ring_idx;
    float   v2_rc_state;
    float   i2_rc_state;
    uint8_t rc_initialized;
} hw_runtime_state_t;

typedef struct {
    hw_triage_state_t state;
    float             composite_score;
    float             thermal_z;
    bool              raw_exceed;
    bool              persistent_alert;
} hw_triage_output_t;

void hw_init_state(hw_runtime_state_t *st);
hw_triage_output_t hw_infer_window(
    const hw_window_input_t *in,
    hw_runtime_state_t *st
);

#endif /* HUM_WATCH_EDGE_H */
