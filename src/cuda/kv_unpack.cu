// The tables that find a quantized KV cache's rows once they are unpacked to F16 (LEG-1544). The CPU
// references are src/model/core/unpack.rs: integers only, so the same values.

#include <cuda_runtime.h>

#include <cstdint>

extern "C" {
// out[i] = i for i < n.
int legion_kv_count_up(int32_t * out, int64_t n, void * stream);
// For n selection rows of 1 + cap values (a count, then positions; sel_nb1 bytes apart) of tokens
// first, first + 1, .. of sequences of n_tok tokens, through the block table (table_nb1 bytes a
// sequence, blocks of `block` cells): the cells picked (cap a token, 0 past its count), a block table
// counting up, and the selection rows that find token t's j-th cell at t * cap + j.
int legion_kv_picked(const int32_t * table, int64_t table_nb1, const int32_t * sel, int64_t sel_nb1, int32_t cap,
                     int32_t n, int32_t first, int32_t n_tok, int32_t block, int32_t * out, void * stream);
}

namespace {
constexpr int THREADS = 256;

__global__ void count_up_kernel(int32_t * out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i < n) {
        out[i] = (int32_t) i;
    }
}

// A block of threads takes THREADS of a token's positions; grid (cap / THREADS rounded up, tokens).
__global__ void picked_kernel(const int32_t * table, int64_t table_nb1, const int32_t * sel, int64_t sel_nb1, int cap,
                              int first, int n_tok, int block, int t0, int32_t * ids, int32_t * out_sel) {
    const int t = t0 + blockIdx.y, j = blockIdx.x * THREADS + threadIdx.x;
    const int32_t * row = (const int32_t *) ((const char *) sel + t * sel_nb1);
    int32_t * new_row = out_sel + (int64_t) t * (1 + cap);
    const int count = row[0];
    if (j == 0) {
        new_row[0] = count;
    }
    if (j >= cap) {
        return;
    }
    const int at = t * cap + j;
    new_row[1 + j] = at;
    int cell = 0;
    if (j < count) {
        const int32_t * blocks = (const int32_t *) ((const char *) table + (first + t) / n_tok * table_nb1);
        const int pos = row[1 + j];
        cell = blocks[pos / block] * block + pos % block;
    }
    ids[at] = cell;
}
}  // namespace

int legion_kv_count_up(int32_t * out, int64_t n, void * stream) {
    if (n > 0) {
        count_up_kernel<<<(unsigned) ((n + THREADS - 1) / THREADS), THREADS, 0, (cudaStream_t) stream>>>(out, n);
    }
    return (int) cudaGetLastError();
}

int legion_kv_picked(const int32_t * table, int64_t table_nb1, const int32_t * sel, int64_t sel_nb1, int32_t cap,
                     int32_t n, int32_t first, int32_t n_tok, int32_t block, int32_t * out, void * stream) {
    const int64_t rows = (int64_t) cap * n, blocks = (rows + block - 1) / block;
    int32_t * out_sel = out + rows + blocks;
    // The grid's y dimension ends at 65,535.
    for (int t0 = 0; t0 < n; t0 += 32768) {
        const int m = n - t0 < 32768 ? n - t0 : 32768;
        picked_kernel<<<dim3((cap + THREADS - 1) / THREADS, m), THREADS, 0, (cudaStream_t) stream>>>(
            table, table_nb1, sel, sel_nb1, cap, first, n_tok, block, t0, out, out_sel);
    }
    return legion_kv_count_up(out + rows, blocks, stream);
}
