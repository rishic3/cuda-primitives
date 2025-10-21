#include <cuda_runtime.h>
#include <cmath>

template <typename T>
__global__ void reduce(T* input, T* output, unsigned int N) {
    extern __shared__ T smem[];

    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) {
        smem[tid] = 0;
    } else {
        smem[tid] = input[idx];
    }
        
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) output[blockIdx.x] = smem[0];
}

template <typename T>
T reduce(T* d_input, unsigned int N) {
    const int block_size = 256;
    const size_t smem_size = block_size * sizeof(T);
    
    // alternate between two buffers
    T* d_buf1;
    T* d_buf2;
    int num_blocks = (N + block_size - 1) / block_size;
    cudaMalloc(&d_buf1, num_blocks * sizeof(T));
    cudaMalloc(&d_buf2, num_blocks * sizeof(T));

    // first pass
    reduce<T><<<num_blocks, block_size, smem_size>>>(d_input, d_buf1, N);

    // recursive reduce until merge complete
    T* cur_in = d_buf1;
    T* cur_out = d_buf2;
    unsigned int curN = num_blocks;
    while (curN > 1) {
        int cur_num_blocks = (curN + block_size - 1) / block_size;
        reduce<T><<<cur_num_blocks, block_size, smem_size>>>(cur_in, cur_out, curN);
        curN = cur_num_blocks;
        T* tmp = cur_in;
        cur_in = cur_out;
        cur_out = tmp;
    }

    // copy result
    T h_output;
    cudaMemcpy(&h_output, cur_in, sizeof(T), cudaMemcpyDeviceToHost);
    cudaFree(d_buf1);
    cudaFree(d_buf2);

    return h_output;
}
