#define _POSIX_C_SOURCE 200809L

#include "lif_kernel.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void print_usage(const char *prog) {
    fprintf(stderr, "Usage: %s <graph_v1_path> <inputs_bin_path> [--bench-reps N]\n", prog);
}

int main(int argc, char **argv) {
    const char *graph_path = NULL;
    const char *inputs_path = NULL;
    uint32_t bench_reps = 1u;
    int argi;

    LifGraph graph;
    LifInputBatch batch;
    LifWorkspace ws;
    LifError err;
    uint64_t t_init_start;
    uint64_t t_init_end;
    uint64_t init_ns;
    uint64_t total_kernel_ns = 0ULL;

    LifClipResult *results = NULL;
    uint64_t *clip_ns = NULL;
    uint64_t *op_ns = NULL;
    uint64_t total_ops = 0ULL;
    size_t op_count = 0u;
    uint32_t rep;
    uint32_t c;

    if (argc < 3) {
        print_usage(argv[0]);
        return 1;
    }

    graph_path = argv[1];
    inputs_path = argv[2];
    for (argi = 3; argi < argc; argi++) {
        if (strcmp(argv[argi], "--bench-reps") == 0) {
            long val;
            char *endp = NULL;
            if (argi + 1 >= argc) {
                print_usage(argv[0]);
                return 1;
            }
            val = strtol(argv[++argi], &endp, 10);
            if (!endp || *endp != '\0' || val < 1L || val > 100000L) {
                fprintf(stderr, "Invalid --bench-reps value\n");
                return 1;
            }
            bench_reps = (uint32_t)val;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[argi]);
            print_usage(argv[0]);
            return 1;
        }
    }

    t_init_start = monotonic_ns();
    err = lif_load_graph(graph_path, &graph);
    if (err != LIF_OK) {
        fprintf(stderr, "Failed to load graph '%s': %s\n", graph_path, lif_error_str(err));
        return 2;
    }

    err = lif_load_inputs(inputs_path, graph.hdr.n_inputs, &batch);
    if (err != LIF_OK) {
        fprintf(stderr, "Failed to load inputs '%s': %s\n", inputs_path, lif_error_str(err));
        lif_free_graph(&graph);
        return 3;
    }

    err = lif_workspace_alloc(&ws, &graph);
    if (err != LIF_OK) {
        fprintf(stderr, "Failed to allocate workspace: %s\n", lif_error_str(err));
        lif_free_inputs(&batch);
        lif_free_graph(&graph);
        return 4;
    }

    total_ops = (uint64_t)bench_reps * (uint64_t)batch.n_clips;
    results = (LifClipResult *)calloc((size_t)(batch.n_clips > 0u ? batch.n_clips : 1u), sizeof(LifClipResult));
    clip_ns = (uint64_t *)calloc((size_t)(batch.n_clips > 0u ? batch.n_clips : 1u), sizeof(uint64_t));
    if (total_ops > 0ULL && total_ops <= 50000ULL) {
        op_count = (size_t)total_ops;
        op_ns = (uint64_t *)calloc(op_count, sizeof(uint64_t));
    }
    if (!results || !clip_ns || (op_count > 0u && !op_ns)) {
        fprintf(stderr, "Failed to allocate result buffers\n");
        free(results);
        free(clip_ns);
        free(op_ns);
        lif_workspace_free(&ws);
        lif_free_inputs(&batch);
        lif_free_graph(&graph);
        return 5;
    }

    t_init_end = monotonic_ns();
    init_ns = (t_init_end >= t_init_start) ? (t_init_end - t_init_start) : 0ULL;

    for (rep = 0u; rep < bench_reps; rep++) {
        for (c = 0u; c < batch.n_clips; c++) {
            size_t offset = (size_t)c * (size_t)batch.n_steps * (size_t)batch.n_inputs;
            const int32_t *clip_ptr = batch.data + offset;
            LifClipResult cur_res;
            uint64_t t0 = monotonic_ns();
            lif_run_clip(&graph, &ws, clip_ptr, batch.n_steps, &cur_res);
            uint64_t t1 = monotonic_ns();
            uint64_t dt_ns = (t1 >= t0) ? (t1 - t0) : 0ULL;
            total_kernel_ns += dt_ns;
            if (op_ns != NULL) {
                op_ns[(size_t)rep * (size_t)batch.n_clips + (size_t)c] = dt_ns;
            }
            if (rep == 0u) {
                results[c] = cur_res;
                clip_ns[c] = dt_ns;
            }
        }
    }

    printf("{\n");
    printf("  \"n_clips\": %" PRIu32 ",\n", batch.n_clips);
    printf("  \"n_steps\": %" PRIu32 ",\n", batch.n_steps);
    printf("  \"n_nodes\": %" PRIu32 ",\n", graph.hdr.n_nodes);
    printf("  \"n_edges\": %" PRIu32 ",\n", graph.hdr.n_edges);
    printf("  \"q_shift\": %" PRIu32 ",\n", graph.hdr.q_shift);
    printf("  \"crc32\": %" PRIu32 ",\n", graph.crc32);
    printf("  \"bench_reps\": %" PRIu32 ",\n", bench_reps);
    printf("  \"init_ns\": %" PRIu64 ",\n", init_ns);
    printf("  \"total_kernel_ns\": %" PRIu64 ",\n", total_kernel_ns);
    printf("  \"clip_ns\": [");
    for (c = 0u; c < batch.n_clips; c++) {
        printf("%" PRIu64 "%s", clip_ns[c], (c + 1u < batch.n_clips) ? ", " : "");
    }
    printf("],\n");
    printf("  \"op_ns\": [");
    if (op_ns != NULL) {
        size_t idx_op;
        for (idx_op = 0u; idx_op < op_count; idx_op++) {
            printf("%" PRIu64 "%s", op_ns[idx_op], (idx_op + 1u < op_count) ? ", " : "");
        }
    }
    printf("],\n");
    printf("  \"clips\": [\n");
    for (c = 0u; c < batch.n_clips; c++) {
        const LifClipResult *r = &results[c];
        printf(
            "    {\"clip_idx\": %" PRIu32
            ", \"decision\": %" PRId32
            ", \"output_spikes\": %" PRIu64
            ", \"max_window_spikes\": %" PRIu64
            ", \"total_spikes\": %" PRIu64
            ", \"saturation_count\": %" PRIu64
            ", \"first_alert_step\": %" PRId64
            ", \"kernel_ns\": %" PRIu64 "}%s\n",
            c,
            r->decision,
            r->output_spikes,
            r->max_window_spikes,
            r->total_spikes,
            r->saturation_count,
            r->first_alert_step,
            clip_ns[c],
            (c + 1u < batch.n_clips) ? "," : ""
        );
    }
    printf("  ]\n");
    printf("}\n");

    free(results);
    free(clip_ns);
    free(op_ns);
    lif_workspace_free(&ws);
    lif_free_inputs(&batch);
    lif_free_graph(&graph);
    return 0;
}
