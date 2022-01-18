#include "tensormult.cuh"


torch::Tensor tensormult_cuda(torch::Tensor x, torch::Tensor y, 
    int64_t (*addition)(int64_t, int64_t), int64_t (*multiplication)(int64_t, int64_t)) {

    int width = x.size(0);
    //if (width != y.size(1))
        //throw NotImplementedException("Only square matrixes are supported currently.");

    // TODO: choose parameters
    const int Ttilewidth = 32;
    const int Tblocksize = 16;
    const int blocksPerSM = 1;
    const int device = 0;

    // number of SMs, needed for 2D grid-striding loop. For one dimension use ceil(sqrt(numSMs)).
    int numSMs;
    cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, device);
    int sqrtNumSMs = std::ceil(std::sqrt(static_cast<double>(numSMs)));

    dim3 blocksize(Tblocksize, Tblocksize);
    dim3 blocks_i(sqrtNumSMs, sqrtNumSMs);
    dim3 blocks_n((width-1)/Tblocksize+1, (width-1)/Tblocksize+1);
    // due to square 2D sqrt is needed: sqrt(blocksPerSM) * sqrt(blocksPerSM) = blocksPerSM
    blocks_i.x = std::floor(std::sqrt(static_cast<double>(blocksPerSM))*blocks_i.x+0.5);
    blocks_i.y = std::floor(std::sqrt(static_cast<double>(blocksPerSM))*blocks_i.y+0.5);
    if(blocks_i.x>blocks_n.x)
        blocks_i.x = blocks_n.x;
    if(blocks_i.y>blocks_n.y)
        blocks_i.y = blocks_n.y;


    // TODO memory handling
    torch::Tensor res = torch::empty({x.size(0), y.size(1)}, torch::kLong);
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
    CHECK_CUDA(cudaMalloc(&d_matrix_a, x_size));
    CHECK_CUDA(cudaMalloc(&d_matrix_b, y_size));
    CHECK_CUDA(cudaMalloc(&d_matrix_c, x.sizes()[0]*y.sizes()[1]*y.sizes()[2]*sizeof(int64_t)));//?!

    //now transfer from host to device
    CHECK_CUDA(cudaMemcpy(d_matrix_a, h_matrix_a, x_size, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_matrix_b, h_matrix_b, y_size, cudaMemcpyHostToDevice));

    //matmul_tiled<Ttilewidth, int64_t><<<blocks_i, blocksize>>>
    //  (d_matrix_c, d_matrix_a, d_matrix_a, width, addition, multiplication);
    matmul_simple<int64_t><<<blocks_i, blocksize>>>
      (d_matrix_c, d_matrix_a, d_matrix_a, width, addition, multiplication);

    //TODO Synchronize and get c
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_matrix_c, d_matrix_c, c_size, cudaMemcpyDeviceToHost));

    //TODO: convert d_matrix_c back to tensor res
    auto options = torch::TensorOptions().dtype(torch::kInt64);//.device(torch::kCUDA, 1);
    res = torch::from_blob(h_matrix_c, {x.size(0), y.size(1)}, options);

    //Free Space
    CHECK_CUDA(cudaFree(d_matrix_a));
    CHECK_CUDA(cudaFree(d_matrix_b));
    CHECK_CUDA(cudaFree(d_matrix_c));
    delete[] h_matrix_a;
    delete[] h_matrix_b;
    delete[] h_matrix_c;

    return res;
}


// NOTE:
// - take the loop structure from the CPU implementation,
// and apply grid-striding in 2D:
// e.g., in the row loop, row++ becomes row += blockDim.y * gridDim.y
// - to reduce global memory accesses (writes are not cached on GPU),
// use an ijk order and a register variable to sum up the dot product
// - afer loop k is finished, store the result to C_ij
template<typename T>
__global__
void matmul_simple(T * const c,
                   T const * const a,
                   T const * const b,
                   const int width,
                   T (*addition) (T, T),
                   T (*multiplication) (T,T)
                  ) {

  for (int row = threadIdx.y + blockIdx.y * blockDim.y;
       row < width;
       row += blockDim.y * gridDim.y) {
    for (int col = threadIdx.x + blockIdx.x * blockDim.x;
         col < width;
         col += blockDim.x * gridDim.x) {
      T result = 0;
      T tmp = 0;
      for (int k = 0; k < width; k++) {
        tmp = multiplication(a[row * width + k], b[k * width + col]);
        result = addition(result, tmp);
      }
      c[row * width + col] = result;
    }
  }
}


// NOTE:
// - only squared dim allowed (width*width)
// - only blockdim = Tilewidth*Tilewidth allowed
// - only dim = x * Tilewidth allowed (multiples of Tilewidth)
// Take the loop structure from the simple GPU kernel and
// split up the k-loop into two loops:
// - loop through the tiles 0,..,nr_tiles_x-1
//   - load block of A into s_a, and block of B into s_b
//   - __syncthreads()
//   - loop to compute the partial dot product
//     - temp += s_a[threadIdx.y][·] * s_b[·][threadIdx.x]
//   - __syncthreads()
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