#ifndef MOSCA_LIF_KERNEL_H
#define MOSCA_LIF_KERNEL_H

#include <stddef.h>
#include <stdint.h>

#define LIF_GRAPH_MAGIC "MOSCAGV1"
#define LIF_INPUTS_MAGIC "MOSCAIV1"
#define LIF_ENDIAN_TAG 0x01020304u
#define LIF_GRAPH_VERSION 1u
#define LIF_INPUTS_VERSION 1u
#define LIF_HEADER_BYTES 96u
#define LIF_INPUTS_HEADER_BYTES 28u

#define LIF_MAX_NODES 1000000u
#define LIF_MAX_EDGES 20000000u
#define LIF_MAX_DELAY_STEPS 32u

#define LIF_CLAMP_MIN (-((int64_t)1 << 30))
#define LIF_CLAMP_MAX (((int64_t)1 << 30) - 1)

typedef enum {
    LIF_OK = 0,
    LIF_ERR_IO = 1,
    LIF_ERR_MAGIC = 2,
    LIF_ERR_VERSION = 3,
    LIF_ERR_ENDIAN = 4,
    LIF_ERR_BOUNDS = 5,
    LIF_ERR_SIZE = 6,
    LIF_ERR_CRC = 7,
    LIF_ERR_CSR = 8,
    LIF_ERR_ALLOC = 9,
    LIF_ERR_INPUT_MISMATCH = 10
} LifError;

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t endian_tag;
    uint32_t q_shift;
    uint32_t n_nodes;
    uint32_t n_edges;
    uint32_t n_inputs;
    uint32_t n_outputs;
    int32_t dt_q;
    int32_t tau_m_q;
    int32_t tau_exc_q;
    int32_t tau_inh_q;
    int32_t alpha_m_q;
    int32_t alpha_exc_q;
    int32_t alpha_inh_q;
    int32_t v_rest_q;
    int32_t v_thresh_q;
    int32_t v_reset_q;
    int32_t input_scale_q;
    uint32_t refractory_steps;
    uint32_t delay_steps;
    uint32_t readout_window_steps;
    uint32_t k_readout;
} LifGraphHeader;

typedef struct {
    LifGraphHeader hdr;
    uint32_t *row_ptr;       /* [n_nodes + 1] */
    uint32_t *dst;           /* [n_edges] */
    int32_t *weights_q;      /* [n_edges] */
    uint32_t *input_nodes;   /* [n_inputs] */
    uint32_t *output_nodes;  /* [n_outputs] */
    int32_t *node_thresh_q;  /* [n_nodes] */
    uint32_t crc32;
} LifGraph;

typedef struct {
    uint32_t n_clips;
    uint32_t n_steps;
    uint32_t n_inputs;
    int32_t *data; /* [n_clips * n_steps * n_inputs] */
} LifInputBatch;

typedef struct {
    uint32_t n_nodes;
    uint32_t ring_len;
    uint32_t win_cap;
    int32_t *v;
    int32_t *g_exc;
    int32_t *g_inh;
    uint32_t *refrac_rem;
    uint8_t *spiked;
    int64_t *node_input_q;
    int64_t *delayed_exc;
    int64_t *delayed_inh;
    int64_t *ring_exc;
    int64_t *ring_inh;
    uint64_t *out_hist;
} LifWorkspace;

typedef struct {
    int32_t decision;
    uint64_t output_spikes;
    uint64_t max_window_spikes;
    uint64_t total_spikes;
    uint64_t saturation_count;
    int64_t first_alert_step;
} LifClipResult;

uint32_t lif_crc32(const uint8_t *data, size_t len);
LifError lif_load_graph(const char *path, LifGraph *out_graph);
void lif_free_graph(LifGraph *graph);

LifError lif_load_inputs(const char *path, uint32_t expected_n_inputs, LifInputBatch *out_batch);
void lif_free_inputs(LifInputBatch *batch);

LifError lif_workspace_alloc(LifWorkspace *ws, const LifGraph *graph);
void lif_workspace_free(LifWorkspace *ws);

void lif_run_clip(
    const LifGraph *graph,
    LifWorkspace *ws,
    const int32_t *clip_inputs_q,
    uint32_t n_steps,
    LifClipResult *out_res
);

const char *lif_error_str(LifError err);

#endif /* MOSCA_LIF_KERNEL_H */
