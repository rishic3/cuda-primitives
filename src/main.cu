#include <iostream>
#include <curand.h>
#include "cuda_primitives.cu"
#include <type_traits>
#include <chrono>

#define CURAND_CALL(x) do { if((x)!=CURAND_STATUS_SUCCESS) { \
    printf("Error at %s:%d\n", __FILE__, __LINE__);\
    exit(1);}} while(0)

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t error = call;                                                                  \
        if (error != cudaSuccess) {                                                                \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__,                      \
                    cudaGetErrorString(error));                                                    \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

template <typename T>
void init_random(T* arr, size_t N, int seed) {
    curandGenerator_t rng;
    curandCreateGenerator(&rng, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(rng, seed);

    if constexpr (std::is_same_v<T, float>) {
        CURAND_CALL(curandGenerateUniform(rng, arr, N));
    } else if constexpr (std::is_same_v<T, double>) {
        CURAND_CALL(curandGenerateUniformDouble(rng, arr, N));
    } else if constexpr (std::is_same_v<T, unsigned int>) {
        CURAND_CALL(curandGenerate(rng, arr, N));
    } else if constexpr (std::is_same_v<T, unsigned long long>) {
        CURAND_CALL(curandGenerateLongLong(rng, arr, N));
    } else {
        throw std::invalid_argument("Unsupported type");
    }
    curandDestroyGenerator(rng);
}

template <typename T>
void host_reduce(T* arr, T* output, unsigned int N) {
    T acc = 0;
    for (int i = 0; i < N; ++i) {
        acc += arr[i];
    }
    *output = acc;
}

int main() {
    std::cout << "hi i'm a cuda program" << std::endl;

    // init device array
    unsigned int* d_arr;
    unsigned int N = 1 << 30;
    CUDA_CHECK(cudaMalloc(&d_arr, N * sizeof(unsigned int)));
    init_random<unsigned int>(d_arr, N, 42);

    // cuda reduce
    auto start = std::chrono::high_resolution_clock::now();
    unsigned int h_output = reduce(d_arr, N);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> cuda_duration = end - start;
    std::cout << "CUDA reduce: " << cuda_duration.count() << " seconds" << std::endl;

    std::cout << "CUDA output: " << h_output << std::endl;

    // init host output
    unsigned int output;

    // init host array
    unsigned int* h_arr = new unsigned int[N];
    CUDA_CHECK(cudaMemcpy(h_arr, d_arr, N * sizeof(unsigned int), cudaMemcpyDeviceToHost));

    // host reduce
    start = std::chrono::high_resolution_clock::now();
    host_reduce<unsigned int>(h_arr, &output, N);
    end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> cpu_duration = end - start;
    std::cout << "CPU reduce: " << cpu_duration.count() << " seconds" << std::endl;

    std::cout << "CPU output: " << output << std::endl;

    CUDA_CHECK(cudaFree(d_arr));
    delete[] h_arr;
    return 0;
}
