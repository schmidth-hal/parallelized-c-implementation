#include "cuda_helper.cuh"

class NotImplementedException : public std::logic_error
{
public:
    virtual char const * what(char* msg) const { return msg; }
};

torch::Tensor tensormult_cuda(torch::Tensor x, torch::Tensor y, 
    int64_t (*addition)(int64_t, int64_t), int64_t (*multiplication)(int64_t, int64_t)) {
    // TODO: choose parameters
    int tilewidth = 32;
    int blocksize = 16;

    // number of SMs, needed for 2D grid-striding loop. For one dimension use ceil(sqrt(numSMs)).
    int numSMs;
    cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev);
    int sqrtNumSMs = std::ceil(std::sqrt(static_cast<double>(numSMs)));

    dim3 blocksize(blocksize, blocksize);
    dim3 blocks_i(sqrtNumSMs, sqrtNumSMs);
    // due to square 2D sqrt is needed: sqrt(blocksPerSM) * sqrt(blocksPerSM) = blocksPerSM
    blocks_i.x = std::floor(std::sqrt(static_cast<double>(blocksPerSM))*blocks_i.x+0.5);
    blocks_i.y = std::floor(std::sqrt(static_cast<double>(blocksPerSM))*blocks_i.y+0.5);
    if(blocks_i.x>blocks_n.x)
        blocks_i.x = blocks_n.x;
    if(blocks_i.y>blocks_n.y)
        blocks_i.y = blocks_n.y;


    // TODO memory handling
    torch::Tensor res = torch::empty({dimX, dimY}, torch::kLong);
    int64_t* h_matrix_a = 0;
    int64_t* h_matrix_b = 0;
    int64_t* h_matrix_c = 0;

    int64_t* d_matrix_a = 0;
    int64_t* d_matrix_b = 0;
    int64_t* d_matrix_c = 0;
    
    //first conversion of tensor to array
    h_matrix_a = x.data<int64_t>();
    h_matrix_b = y.data<int64_t>();

    //now we allocate some space
    std::size_t x_size = x.sizes()[0]*x.sizes()[1]*x.sizes()[2]*sizeof(int64_t);
    std::size_t y_size = y.sizes()[0]*y.sizes()[1]*y.sizes()[2]*sizeof(int64_t);
    std::size_t c_size = y_size;//only true by equal sized and quadratic
    check_cuda(cudaMalloc(&d_matrix_a, x_size));
    check_cuda(cudaMalloc(&d_matrix_b, y_size));
    check_cuda(cudaMalloc(&d_matrix_c, x.sizes()[0]*y.sizes()[1]*y.sizes()[2]*sizeof(int64_t)));//?!

    //now transfer from host to device
    check_cuda(cudaMemcpy(d_matrix_a, h_matrix_a, x_size, cudaMemcpyHostToDevice))
    check_cuda(cudaMemcpy(d_matrix_b, h_matrix_b, y_size, cudaMemcpyHostToDevice))

    int width = x.size(0);
    if (width != y.size(1))
        throw NotImplementedException("Only square matrixes are supported currently.");

    tensormult_tiled<tilewidth, int64_t><<<blocks_i, blocksize>>>
      (d_matrix_c, d_matrix_a, d_matrix_a, width, addition, multiplication);

    //TODO Synchronize and get c
    check_cuda(cudaDeviceSynchronize());
    check_cuda(cudaMemcpy(h_matrix_c, d_matrix_c, c_size, cudaMemcpyDeviceToHost));

    //TODO: convert d_matrix_c back to tensor res
    auto options = torch::TensorOptions().dtype(torch::kInt64);//.device(torch::kCUDA, 1);
    res = torch::from_blob(h_matrix_c, {dimX, dimY}, options);

    //Free Space
    CHECK_CUDA(cudaFree(d_matrix_a));
    CHECK_CUDA(cudaFree(d_matrix_b));
    CHECK_CUDA(cudaFree(d_matrix_c));
    delete[] h_matrix_a;
    delete[] h_matrix_b;
    delete[] h_matrix_c;

    return res;
}



template<int Tilewidth, typename T>
__global__ void matmul_tiled(T * const c,
                             T const * const a,
                             T const * const b,
                             const int width,
                             T (*addition) (T, T),
                             T (*multiplication) (T,T)
                            ) {

// GPU matmul code, using static shared memory
// (2D array, Tilewidth x Tilewidth)

  // Allocate 2D tiles in shared memory
  __shared__ T s_a[Tilewidth][Tilewidth];
  __shared__ T s_b[Tilewidth][Tilewidth];

  const int nr_tiles_x = width/Tilewidth;

  for (int row = threadIdx.y + blockIdx.y * blockDim.y;
       row < width;
       row += blockDim.y * gridDim.y) {
  
    for (int col = threadIdx.x + blockIdx.x * blockDim.x;
         col < width;
         col += blockDim.x * gridDim.x) {

      T result = 0, tmp = 0;

      // Loop over tiles of input in phases
      for (int p = 0; p < nr_tiles_x; p++) {
        // Collaboratively load tiles into shared memory
        s_a[threadIdx.y][threadIdx.x] = a[row*width + (p*Tilewidth + threadIdx.x)];
        s_b[threadIdx.y][threadIdx.x] = b[(p*Tilewidth + threadIdx.y)*width + col];

        // Wait until all data is loaded before allowing any threads in the block to continue
        __syncthreads();

        // Dot product between row of s_a and column of s_b
        for (int ti = 0; ti < Tilewidth; ti++) {
          tmp = multiplication(s_a[threadIdx.y][ti], s_b[ti][threadIdx.x]);
          result = addition(result, tmp);
        }

        // Wait until all calculations are finished before allowing any threads in the block to continue
        __syncthreads();
      }
      // Write result
      c[row * width + col] = result;
    } // col
  } // row
}