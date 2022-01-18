#ifndef TENSORMULT_H
#define TENSORMULT_H

#include <torch/torch.h>
#include "cuda_helper.cuh"

class NotImplementedException : public std::logic_error
{
    public:
        NotImplementedException (char* msg)
        : std::logic_error{msg}
        {};
};

void init_cuda();
void end_cuda();

torch::Tensor tensormult_cuda(torch::Tensor x, torch::Tensor y, 
    int64_t (*addition)(int64_t, int64_t), int64_t (*multiplication)(int64_t, int64_t));

template<typename T>
__global__ void matmul_simple(T * const c,
                              T const * const a,
                              T const * const b,
                              const int width_a_x,
                              const int width_a_y,
                              const int width_b_y,
                              T (*addition) (T, T),
                              T (*multiplication) (T,T)
                          );

template<int Tilewidth, typename T>
__global__ void matmul_tiled(T * const c,
                             T const * const a,
                             T const * const b,
                             const int width,
                             T (*addition) (T, T),
                             T (*multiplication) (T,T)
                            );

#endif //TENSORMULT_H