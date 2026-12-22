/*
 * HUM WATCH — Offline Radio-Less Edge Inference Implementation (Pure C99)
 * Auto-generated physics-constrained regression + Ledoit-Wolf Mahalanobis
 * + Split-Conformal threshold + 6-of-8 persistence + Epistemic abstention.
 */

#include "hum_watch_edge.h"
#include <math.h>

static const float HW_W_MECH[4][8] = {
    {2.207164f, 0.730893f, 0.675902f, 0.263162f, 45.777635f, 31.400952f, 31.930994f, 24.607429f},
    {0.743334f, 0.590313f, 0.272291f, 0.229850f, 4.230088f, 4.994406f, 0.000000f, 0.000000f},
    {0.352248f, 0.327503f, 0.099268f, 0.075254f, 1.996850f, 2.114214f, 0.319166f, 1.042299f},
    {0.045600f, 0.030842f, 0.012086f, 0.028703f, 0.234010f, 0.231928f, 0.151941f, 0.095174f}
};
static const float HW_W_THERMAL[3] = {-0.161677f, 6.805886f, 22.595167f};
static const float HW_RES_MEAN[9] = {0.000000f, 0.000000f, 0.000000f, 0.000000f, 0.000000f, 0.000000f, -0.000000f, 0.000000f, 0.029496f};
static const float HW_RES_STD[9] = {0.091349f, 0.094131f, 0.086527f, 0.092777f, 0.986689f, 0.996398f, 0.953431f, 0.892403f, 1.001334f};
static const float HW_INV_COV_VIB[4][4] = {
    {120.645636f, 0.000000f, 0.000000f, 0.000000f},
    {0.000000f, 120.645636f, 0.000000f, 0.000000f},
    {0.000000f, 0.000000f, 120.645636f, 0.000000f},
    {0.000000f, 0.000000f, 0.000000f, 120.645636f}
};
static const float HW_INV_COV_MIC[4][4] = {
    {1.094147f, 0.000000f, 0.000000f, 0.000000f},
    {0.000000f, 1.094147f, 0.000000f, 0.000000f},
    {0.000000f, 0.000000f, 1.094147f, 0.000000f},
    {0.000000f, 0.000000f, 0.000000f, 1.094147f}
};

void hw_init_state(hw_runtime_state_t *st) {
    for (int i = 0; i < HW_PERSISTENCE_M; ++i) {
        st->exceed_ring[i] = 0;
    }
    st->ring_idx = 0;
    st->v2_rc_state = 1.0f;
    st->i2_rc_state = 0.0f;
    st->rc_initialized = 0;
}

static float quad_form_4(const float x[4], const float A[4][4]) {
    float sum = 0.0f;
    for (int r = 0; r < 4; ++r) {
        float row_dot = 0.0f;
        for (int c = 0; c < 4; ++c) {
            row_dot += A[r][c] * x[c];
        }
        sum += x[r] * row_dot;
    }
    return (sum > 0.0f) ? sqrtf(sum) : 0.0f;
}

hw_triage_output_t hw_infer_window(
    const hw_window_input_t *in,
    hw_runtime_state_t *st
) {
    hw_triage_output_t out;
    out.state = HW_STATE_NORMAL;
    out.composite_score = 0.0f;
    out.thermal_z = 0.0f;
    out.raw_exceed = false;
    out.persistent_alert = false;

    /* Rule #3: Epistemic abstention precedes triage inference */
    if (in->drift_discontinuity_flag) {
        out.state = HW_STATE_DRIFT_REBASELINE;
        return out;
    }
    if (!in->quality_valid) {
        out.state = HW_STATE_UNCERTAIN;
        return out;
    }

    /* Stage 4: Physics-conditioned design vector X = [1, V^2, I^2, (T_amb-18)/10] */
    const float v2 = in->voltage_pu * in->voltage_pu;
    const float i2 = in->current_pu * in->current_pu;
    const float amb_s = (in->ambient_c - 18.0f) * 0.1f;
    const float x_mech[4] = {1.0f, v2, i2, amb_s};

    /* IEEE C57.91-informed first-order RC thermal lag filter (dt=10min, tau=2.4h) */
    const float rc_alpha = 0.06708f;
    if (!st->rc_initialized) {
        st->v2_rc_state = v2;
        st->i2_rc_state = i2;
        st->rc_initialized = 1;
    } else {
        st->v2_rc_state += rc_alpha * (v2 - st->v2_rc_state);
        st->i2_rc_state += rc_alpha * (i2 - st->i2_rc_state);
    }

    float pos_vib[4];
    float pos_mic[4];
    for (int ch = 0; ch < 8; ++ch) {
        float pred = 0.0f;
        for (int j = 0; j < 4; ++j) {
            pred += x_mech[j] * HW_W_MECH[j][ch];
        }
        float res = (in->features[ch] - pred) - HW_RES_MEAN[ch];
        if (ch < 4) {
            pos_vib[ch] = (res > 0.0f) ? res : 0.0f;
        } else {
            pos_mic[ch - 4] = (res > 0.0f) ? res : 0.0f;
        }
    }

    const float pred_th = HW_W_THERMAL[0]
                        + HW_W_THERMAL[1] * st->v2_rc_state
                        + HW_W_THERMAL[2] * st->i2_rc_state;
    const float std_th = (HW_RES_STD[8] > 1e-4f) ? HW_RES_STD[8] : 1e-4f;
    const float z_th = (in->features[8] - pred_th - HW_RES_MEAN[8]) / std_th;
    const float pos_th = (z_th > 0.0f) ? z_th : 0.0f;
    out.thermal_z = z_th;

    /* Stage 5 & 6: Ledoit-Wolf Mahalanobis + Cross-Sensor Concordance Fusion */
    const float vib_s = quad_form_4(pos_vib, HW_INV_COV_VIB);
    const float mic_s = quad_form_4(pos_mic, HW_INV_COV_MIC);
    const float w_sum = HW_WEIGHT_VIB + HW_WEIGHT_MIC + HW_WEIGHT_TH;
    const float weighted = (HW_WEIGHT_VIB * vib_s + HW_WEIGHT_MIC * mic_s + HW_WEIGHT_TH * pos_th) / w_sum;
    const float concordance = HW_CONCORDANCE_BONUS * sqrtf(vib_s * mic_s);
    out.composite_score = weighted + concordance;

    /* Stage 7: Finite-sample Split-Conformal exceedance */
    const float th_lim = (HW_Q_HAT_THERMAL * 1.45f > 3.6f) ? (HW_Q_HAT_THERMAL * 1.45f) : 3.6f;
    out.raw_exceed = (out.composite_score > HW_Q_HAT) || (pos_th > th_lim);

    /* Stage 8: k-of-m Temporal Persistence ring buffer */
    st->exceed_ring[st->ring_idx] = out.raw_exceed ? 1U : 0U;
    st->ring_idx = (uint8_t)((st->ring_idx + 1U) % HW_PERSISTENCE_M);
    uint8_t sum_hits = 0U;
    for (int i = 0; i < HW_PERSISTENCE_M; ++i) {
        sum_hits += st->exceed_ring[i];
    }
    out.persistent_alert = (sum_hits >= HW_PERSISTENCE_K);

    /* Stage 10: Advisory-only triage state classification */
    if (out.persistent_alert) {
        out.state = HW_STATE_INSPECT_SOON;
    } else if (out.raw_exceed || (out.composite_score >= HW_WATCH_RATIO * HW_Q_HAT)) {
        out.state = HW_STATE_WATCH;
    } else {
        out.state = HW_STATE_NORMAL;
    }
    return out;
}
