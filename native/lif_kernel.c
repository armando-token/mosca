#include "lif_kernel.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t read_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static int32_t read_i32_le(const uint8_t *p) {
    uint32_t u = read_u32_le(p);
    int32_t s;
    memcpy(&s, &u, sizeof(s));
    return s;
}

uint32_t lif_crc32(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    size_t i;
    for (i = 0; i < len; i++) {
        uint32_t b = (uint32_t)data[i];
        int k;
        crc ^= b;
        for (k = 0; k < 8; k++) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

static int read_entire_file(const char *path, uint8_t **out_buf, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    long sz;
    size_t nread;
    uint8_t *buf;
    if (!fp) {
        return -1;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return -1;
    }
    sz = ftell(fp);
    if (sz < 0) {
        fclose(fp);
        return -1;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }
    buf = (uint8_t *)malloc((size_t)(sz > 0 ? sz : 1));
    if (!buf) {
        fclose(fp);
        return -1;
    }
    nread = (sz > 0) ? fread(buf, 1, (size_t)sz, fp) : 0u;
    fclose(fp);
    if (nread != (size_t)sz) {
        free(buf);
        return -1;
    }
    *out_buf = buf;
    *out_len = (size_t)sz;
    return 0;
}

const char *lif_error_str(LifError err) {
    switch (err) {
        case LIF_OK: return "LIF_OK";
        case LIF_ERR_IO: return "LIF_ERR_IO";
        case LIF_ERR_MAGIC: return "LIF_ERR_MAGIC";
        case LIF_ERR_VERSION: return "LIF_ERR_VERSION";
        case LIF_ERR_ENDIAN: return "LIF_ERR_ENDIAN";
        case LIF_ERR_BOUNDS: return "LIF_ERR_BOUNDS";
        case LIF_ERR_SIZE: return "LIF_ERR_SIZE";
        case LIF_ERR_CRC: return "LIF_ERR_CRC";
        case LIF_ERR_CSR: return "LIF_ERR_CSR";
        case LIF_ERR_ALLOC: return "LIF_ERR_ALLOC";
        case LIF_ERR_INPUT_MISMATCH: return "LIF_ERR_INPUT_MISMATCH";
        default: return "LIF_ERR_UNKNOWN";
    }
}

void lif_free_graph(LifGraph *graph) {
    if (!graph) {
        return;
    }
    free(graph->row_ptr);
    free(graph->dst);
    free(graph->weights_q);
    free(graph->input_nodes);
    free(graph->output_nodes);
    free(graph->node_thresh_q);
    memset(graph, 0, sizeof(*graph));
}

LifError lif_load_graph(const char *path, LifGraph *out_graph) {
    uint8_t *buf = NULL;
    size_t file_len = 0;
    LifGraphHeader hdr;
    uint64_t expected_size;
    uint32_t expected_crc;
    uint32_t actual_crc;
    size_t off;
    uint32_t i;

    if (!path || !out_graph) {
        return LIF_ERR_IO;
    }
    memset(out_graph, 0, sizeof(*out_graph));

    if (read_entire_file(path, &buf, &file_len) != 0) {
        return LIF_ERR_IO;
    }

    if (file_len < (size_t)(LIF_HEADER_BYTES + 4u)) {
        free(buf);
        return LIF_ERR_SIZE;
    }

    memcpy(hdr.magic, buf, 8);
    if (memcmp(hdr.magic, LIF_GRAPH_MAGIC, 8) != 0) {
        free(buf);
        return LIF_ERR_MAGIC;
    }

    hdr.version = read_u32_le(buf + 8);
    if (hdr.version != LIF_GRAPH_VERSION) {
        free(buf);
        return LIF_ERR_VERSION;
    }

    hdr.endian_tag = read_u32_le(buf + 12);
    if (hdr.endian_tag != LIF_ENDIAN_TAG) {
        free(buf);
        return LIF_ERR_ENDIAN;
    }

    hdr.q_shift = read_u32_le(buf + 16);
    hdr.n_nodes = read_u32_le(buf + 20);
    hdr.n_edges = read_u32_le(buf + 24);
    hdr.n_inputs = read_u32_le(buf + 28);
    hdr.n_outputs = read_u32_le(buf + 32);
    hdr.dt_q = read_i32_le(buf + 36);
    hdr.tau_m_q = read_i32_le(buf + 40);
    hdr.tau_exc_q = read_i32_le(buf + 44);
    hdr.tau_inh_q = read_i32_le(buf + 48);
    hdr.alpha_m_q = read_i32_le(buf + 52);
    hdr.alpha_exc_q = read_i32_le(buf + 56);
    hdr.alpha_inh_q = read_i32_le(buf + 60);
    hdr.v_rest_q = read_i32_le(buf + 64);
    hdr.v_thresh_q = read_i32_le(buf + 68);
    hdr.v_reset_q = read_i32_le(buf + 72);
    hdr.input_scale_q = read_i32_le(buf + 76);
    hdr.refractory_steps = read_u32_le(buf + 80);
    hdr.delay_steps = read_u32_le(buf + 84);
    hdr.readout_window_steps = read_u32_le(buf + 88);
    hdr.k_readout = read_u32_le(buf + 92);

    if (hdr.q_shift < 1u || hdr.q_shift > 20u ||
        hdr.n_nodes < 1u || hdr.n_nodes > LIF_MAX_NODES ||
        hdr.n_edges > LIF_MAX_EDGES ||
        hdr.n_inputs > LIF_MAX_NODES ||
        hdr.n_outputs > LIF_MAX_NODES ||
        hdr.delay_steps > LIF_MAX_DELAY_STEPS) {
        free(buf);
        return LIF_ERR_BOUNDS;
    }

    expected_size = (uint64_t)LIF_HEADER_BYTES +
                    ((uint64_t)hdr.n_nodes + 1ULL) * 4ULL +
                    (uint64_t)hdr.n_edges * 8ULL +
                    ((uint64_t)hdr.n_inputs + (uint64_t)hdr.n_outputs) * 4ULL +
                    (uint64_t)hdr.n_nodes * 4ULL +
                    4ULL;

    if ((uint64_t)file_len != expected_size) {
        free(buf);
        return LIF_ERR_SIZE;
    }

    expected_crc = read_u32_le(buf + file_len - 4u);
    actual_crc = lif_crc32(buf, file_len - 4u);
    if (actual_crc != expected_crc) {
        free(buf);
        return LIF_ERR_CRC;
    }

    out_graph->hdr = hdr;
    out_graph->crc32 = expected_crc;

    out_graph->row_ptr = (uint32_t *)malloc((size_t)(hdr.n_nodes + 1u) * sizeof(uint32_t));
    out_graph->dst = (uint32_t *)malloc((size_t)(hdr.n_edges > 0u ? hdr.n_edges : 1u) * sizeof(uint32_t));
    out_graph->weights_q = (int32_t *)malloc((size_t)(hdr.n_edges > 0u ? hdr.n_edges : 1u) * sizeof(int32_t));
    out_graph->input_nodes = (uint32_t *)malloc((size_t)(hdr.n_inputs > 0u ? hdr.n_inputs : 1u) * sizeof(uint32_t));
    out_graph->output_nodes = (uint32_t *)malloc((size_t)(hdr.n_outputs > 0u ? hdr.n_outputs : 1u) * sizeof(uint32_t));
    out_graph->node_thresh_q = (int32_t *)malloc((size_t)hdr.n_nodes * sizeof(int32_t));

    if (!out_graph->row_ptr || !out_graph->dst || !out_graph->weights_q ||
        !out_graph->input_nodes || !out_graph->output_nodes || !out_graph->node_thresh_q) {
        free(buf);
        lif_free_graph(out_graph);
        return LIF_ERR_ALLOC;
    }

    off = LIF_HEADER_BYTES;
    for (i = 0; i <= hdr.n_nodes; i++) {
        out_graph->row_ptr[i] = read_u32_le(buf + off);
        off += 4u;
    }
    for (i = 0; i < hdr.n_edges; i++) {
        out_graph->dst[i] = read_u32_le(buf + off);
        off += 4u;
    }
    for (i = 0; i < hdr.n_edges; i++) {
        out_graph->weights_q[i] = read_i32_le(buf + off);
        off += 4u;
    }
    for (i = 0; i < hdr.n_inputs; i++) {
        out_graph->input_nodes[i] = read_u32_le(buf + off);
        off += 4u;
    }
    for (i = 0; i < hdr.n_outputs; i++) {
        out_graph->output_nodes[i] = read_u32_le(buf + off);
        off += 4u;
    }
    for (i = 0; i < hdr.n_nodes; i++) {
        out_graph->node_thresh_q[i] = read_i32_le(buf + off);
        off += 4u;
    }

    free(buf);

    /* Validate CSR structure and node index bounds */
    if (out_graph->row_ptr[0] != 0u || out_graph->row_ptr[hdr.n_nodes] != hdr.n_edges) {
        lif_free_graph(out_graph);
        return LIF_ERR_CSR;
    }
    for (i = 0; i < hdr.n_nodes; i++) {
        if (out_graph->row_ptr[i] > out_graph->row_ptr[i + 1u]) {
            lif_free_graph(out_graph);
            return LIF_ERR_CSR;
        }
    }
    for (i = 0; i < hdr.n_edges; i++) {
        if (out_graph->dst[i] >= hdr.n_nodes) {
            lif_free_graph(out_graph);
            return LIF_ERR_CSR;
        }
    }
    for (i = 0; i < hdr.n_inputs; i++) {
        if (out_graph->input_nodes[i] >= hdr.n_nodes) {
            lif_free_graph(out_graph);
            return LIF_ERR_BOUNDS;
        }
    }
    for (i = 0; i < hdr.n_outputs; i++) {
        if (out_graph->output_nodes[i] >= hdr.n_nodes) {
            lif_free_graph(out_graph);
            return LIF_ERR_BOUNDS;
        }
    }

    return LIF_OK;
}

void lif_free_inputs(LifInputBatch *batch) {
    if (!batch) {
        return;
    }
    free(batch->data);
    memset(batch, 0, sizeof(*batch));
}

LifError lif_load_inputs(const char *path, uint32_t expected_n_inputs, LifInputBatch *out_batch) {
    uint8_t *buf = NULL;
    size_t file_len = 0;
    uint32_t version;
    uint32_t endian_tag;
    uint32_t n_clips;
    uint32_t n_steps;
    uint32_t n_inputs;
    uint64_t total_elems;
    uint64_t expected_size;
    size_t off;
    uint64_t idx;

    if (!path || !out_batch) {
        return LIF_ERR_IO;
    }
    memset(out_batch, 0, sizeof(*out_batch));

    if (read_entire_file(path, &buf, &file_len) != 0) {
        return LIF_ERR_IO;
    }
    if (file_len < (size_t)LIF_INPUTS_HEADER_BYTES) {
        free(buf);
        return LIF_ERR_SIZE;
    }
    if (memcmp(buf, LIF_INPUTS_MAGIC, 8) != 0) {
        free(buf);
        return LIF_ERR_MAGIC;
    }
    version = read_u32_le(buf + 8);
    if (version != LIF_INPUTS_VERSION) {
        free(buf);
        return LIF_ERR_VERSION;
    }
    endian_tag = read_u32_le(buf + 12);
    if (endian_tag != LIF_ENDIAN_TAG) {
        free(buf);
        return LIF_ERR_ENDIAN;
    }
    n_clips = read_u32_le(buf + 16);
    n_steps = read_u32_le(buf + 20);
    n_inputs = read_u32_le(buf + 24);
    if (n_inputs != expected_n_inputs) {
        free(buf);
        return LIF_ERR_INPUT_MISMATCH;
    }
    if (n_clips > 1000000u || n_steps > 1000000u) {
        free(buf);
        return LIF_ERR_BOUNDS;
    }
    total_elems = (uint64_t)n_clips * (uint64_t)n_steps * (uint64_t)n_inputs;
    if (total_elems > (UINT64_MAX - (uint64_t)LIF_INPUTS_HEADER_BYTES) / 4ULL) {
        free(buf);
        return LIF_ERR_BOUNDS;
    }
    expected_size = (uint64_t)LIF_INPUTS_HEADER_BYTES + total_elems * 4ULL;
    if ((uint64_t)file_len != expected_size) {
        free(buf);
        return LIF_ERR_SIZE;
    }

    out_batch->n_clips = n_clips;
    out_batch->n_steps = n_steps;
    out_batch->n_inputs = n_inputs;
    out_batch->data = (int32_t *)malloc((size_t)(total_elems > 0 ? total_elems : 1ULL) * sizeof(int32_t));
    if (!out_batch->data) {
        free(buf);
        memset(out_batch, 0, sizeof(*out_batch));
        return LIF_ERR_ALLOC;
    }

    off = LIF_INPUTS_HEADER_BYTES;
    for (idx = 0; idx < total_elems; idx++) {
        out_batch->data[idx] = read_i32_le(buf + off);
        off += 4u;
    }
    free(buf);
    return LIF_OK;
}

void lif_workspace_free(LifWorkspace *ws) {
    if (!ws) {
        return;
    }
    free(ws->v);
    free(ws->g_exc);
    free(ws->g_inh);
    free(ws->refrac_rem);
    free(ws->spiked);
    free(ws->node_input_q);
    free(ws->delayed_exc);
    free(ws->delayed_inh);
    free(ws->ring_exc);
    free(ws->ring_inh);
    free(ws->out_hist);
    memset(ws, 0, sizeof(*ws));
}

LifError lif_workspace_alloc(LifWorkspace *ws, const LifGraph *graph) {
    uint32_t n;
    uint32_t rlen;
    uint32_t win;
    size_t ring_elems;
    if (!ws || !graph) {
        return LIF_ERR_IO;
    }
    memset(ws, 0, sizeof(*ws));
    n = graph->hdr.n_nodes;
    rlen = graph->hdr.delay_steps + 1u;
    win = graph->hdr.readout_window_steps;
    ring_elems = (size_t)rlen * (size_t)n;

    ws->n_nodes = n;
    ws->ring_len = rlen;
    ws->win_cap = win;

    ws->v = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    ws->g_exc = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    ws->g_inh = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    ws->refrac_rem = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    ws->spiked = (uint8_t *)malloc((size_t)n * sizeof(uint8_t));
    ws->node_input_q = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    ws->delayed_exc = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    ws->delayed_inh = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    ws->ring_exc = (int64_t *)malloc(ring_elems * sizeof(int64_t));
    ws->ring_inh = (int64_t *)malloc(ring_elems * sizeof(int64_t));
    ws->out_hist = (win > 0u) ? (uint64_t *)malloc((size_t)win * sizeof(uint64_t)) : NULL;

    if (!ws->v || !ws->g_exc || !ws->g_inh || !ws->refrac_rem || !ws->spiked ||
        !ws->node_input_q || !ws->delayed_exc || !ws->delayed_inh ||
        !ws->ring_exc || !ws->ring_inh || (win > 0u && !ws->out_hist)) {
        lif_workspace_free(ws);
        return LIF_ERR_ALLOC;
    }
    return LIF_OK;
}

static inline int64_t q_mul_trunc(int64_t a, int64_t b, uint32_t q_shift) {
    int neg = ((a < 0) != (b < 0));
    uint64_t ua = (a >= 0) ? (uint64_t)a : ((uint64_t)(-(a + 1)) + 1ULL);
    uint64_t ub = (b >= 0) ? (uint64_t)b : ((uint64_t)(-(b + 1)) + 1ULL);
    uint64_t mag = (ua * ub) >> q_shift;
    if (neg) {
        return (mag == 0ULL) ? 0 : -(int64_t)mag;
    }
    return (int64_t)mag;
}

static inline int32_t clamp32_counted(int64_t val, uint64_t *sat_count) {
    if (val < LIF_CLAMP_MIN) {
        (*sat_count)++;
        return (int32_t)LIF_CLAMP_MIN;
    }
    if (val > LIF_CLAMP_MAX) {
        (*sat_count)++;
        return (int32_t)LIF_CLAMP_MAX;
    }
    return (int32_t)val;
}

void lif_run_clip(
    const LifGraph *graph,
    LifWorkspace *ws,
    const int32_t *clip_inputs_q,
    uint32_t n_steps,
    LifClipResult *out_res
) {
    const LifGraphHeader *hdr = &graph->hdr;
    const uint32_t n = hdr->n_nodes;
    const uint32_t q_shift = hdr->q_shift;
    const uint32_t ring_len = ws->ring_len;
    const uint32_t win = hdr->readout_window_steps;
    const int64_t one_minus_alpha_m = ((int64_t)1 << q_shift) - (int64_t)hdr->alpha_m_q;

    uint32_t i;
    uint32_t t;
    uint64_t win_sum = 0u;
    uint64_t max_win_spikes = 0u;
    uint64_t total_spikes = 0u;
    uint64_t output_spikes = 0u;
    uint64_t saturation_count = 0u;
    int64_t first_alert_step = -1;
    int32_t decision = 0;

    for (i = 0u; i < n; i++) {
        ws->v[i] = hdr->v_rest_q;
    }
    memset(ws->g_exc, 0, (size_t)n * sizeof(int32_t));
    memset(ws->g_inh, 0, (size_t)n * sizeof(int32_t));
    memset(ws->refrac_rem, 0, (size_t)n * sizeof(uint32_t));
    memset(ws->ring_exc, 0, (size_t)ring_len * (size_t)n * sizeof(int64_t));
    memset(ws->ring_inh, 0, (size_t)ring_len * (size_t)n * sizeof(int64_t));
    if (win > 0u && ws->out_hist) {
        memset(ws->out_hist, 0, (size_t)win * sizeof(uint64_t));
    }

    for (t = 0u; t < n_steps; t++) {
        uint32_t cur_slot = t % ring_len;
        uint32_t tgt_slot = (t + hdr->delay_steps) % ring_len;
        int64_t *cur_ring_exc = ws->ring_exc + (size_t)cur_slot * (size_t)n;
        int64_t *cur_ring_inh = ws->ring_inh + (size_t)cur_slot * (size_t)n;
        int64_t *tgt_ring_exc = ws->ring_exc + (size_t)tgt_slot * (size_t)n;
        int64_t *tgt_ring_inh = ws->ring_inh + (size_t)tgt_slot * (size_t)n;
        const int32_t *step_inp = clip_inputs_q + (size_t)t * (size_t)hdr->n_inputs;
        uint32_t k;
        uint64_t step_out = 0u;

        memcpy(ws->delayed_exc, cur_ring_exc, (size_t)n * sizeof(int64_t));
        memcpy(ws->delayed_inh, cur_ring_inh, (size_t)n * sizeof(int64_t));
        memset(cur_ring_exc, 0, (size_t)n * sizeof(int64_t));
        memset(cur_ring_inh, 0, (size_t)n * sizeof(int64_t));

        memset(ws->node_input_q, 0, (size_t)n * sizeof(int64_t));
        for (k = 0u; k < hdr->n_inputs; k++) {
            ws->node_input_q[graph->input_nodes[k]] += (int64_t)step_inp[k];
        }

        for (i = 0u; i < n; i++) {
            int64_t i_syn;
            int32_t inp_clamped;
            ws->g_exc[i] = clamp32_counted(
                q_mul_trunc((int64_t)ws->g_exc[i], (int64_t)hdr->alpha_exc_q, q_shift) + ws->delayed_exc[i],
                &saturation_count
            );
            ws->g_inh[i] = clamp32_counted(
                q_mul_trunc((int64_t)ws->g_inh[i], (int64_t)hdr->alpha_inh_q, q_shift) + ws->delayed_inh[i],
                &saturation_count
            );
            inp_clamped = clamp32_counted(ws->node_input_q[i], &saturation_count);
            i_syn = (int64_t)ws->g_exc[i] - (int64_t)ws->g_inh[i] +
                    q_mul_trunc((int64_t)inp_clamped, (int64_t)hdr->input_scale_q, q_shift);

            if (ws->refrac_rem[i] > 0u) {
                ws->refrac_rem[i]--;
                ws->v[i] = hdr->v_reset_q;
            } else {
                int64_t dv_drive = (int64_t)hdr->v_rest_q + i_syn - (int64_t)ws->v[i];
                ws->v[i] = clamp32_counted(
                    (int64_t)ws->v[i] + q_mul_trunc(dv_drive, one_minus_alpha_m, q_shift),
                    &saturation_count
                );
            }

            if (ws->v[i] >= graph->node_thresh_q[i]) {
                uint32_t e;
                uint32_t e_end = graph->row_ptr[i + 1u];
                ws->spiked[i] = 1u;
                ws->v[i] = hdr->v_reset_q;
                ws->refrac_rem[i] = hdr->refractory_steps;
                total_spikes++;
                for (e = graph->row_ptr[i]; e < e_end; e++) {
                    uint32_t d = graph->dst[e];
                    int32_t w = graph->weights_q[e];
                    if (w > 0) {
                        tgt_ring_exc[d] += (int64_t)w;
                    } else if (w < 0) {
                        tgt_ring_inh[d] += -(int64_t)w;
                    }
                }
            } else {
                ws->spiked[i] = 0u;
            }
        }

        for (k = 0u; k < hdr->n_outputs; k++) {
            step_out += (uint64_t)ws->spiked[graph->output_nodes[k]];
        }
        output_spikes += step_out;

        if (win > 0u && ws->out_hist) {
            uint32_t h_idx = t % win;
            win_sum -= ws->out_hist[h_idx];
            ws->out_hist[h_idx] = step_out;
            win_sum += step_out;
        } else {
            win_sum += step_out;
        }

        if (win_sum > max_win_spikes) {
            max_win_spikes = win_sum;
        }
        if (win_sum >= (uint64_t)hdr->k_readout && first_alert_step < 0) {
            first_alert_step = (int64_t)t;
            decision = 1;
        }
    }

    out_res->decision = decision;
    out_res->output_spikes = output_spikes;
    out_res->max_window_spikes = max_win_spikes;
    out_res->total_spikes = total_spikes;
    out_res->saturation_count = saturation_count;
    out_res->first_alert_step = first_alert_step;
}

