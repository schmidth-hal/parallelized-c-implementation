# Parallelized C++ Implementation

# Installation

**PyTorch C++ API**
For successful build of this project, PyTorch version for C++ is required. You can download prebuilt binaries from the [PyTorch official website](<https://pytorch.org/get-started/locally/>).

You can find more information about the PyTorch library and it's usage on [PyTorch C++ API](<https://pytorch.org/cppdocs/installing.html>) page.

Project was tested using prebuilt binaries cpu-only version 1.10.1

**GPU support**
GPU support is implemented over PyTorch GPU version usage.

Useful links:
[using PyTorch C++ tensors with specified device(CPU/GPU)](<https://pytorch.org/cppdocs/notes/tensor_creation.html>) : see Configuring Properties of the Tensor
[NVidia installation guide](<https://medium.com/analytics-vidhya/installing-cuda-and-cudnn-on-windows-d44b8e9876b5>)
[Install CUDA & cuDNN on Windows](<https://medium.com/analytics-vidhya/installing-cuda-and-cudnn-on-windows-d44b8e9876b5>)

Tested working configuration:
PyTorch C++: windows prebuilt binaries version 1.10.2 for cuda v11.3 binaries from the [PyTorch official download page](<https://pytorch.org/get-started/locally/>).
CUDA: v11.3 [NVidia CUDA](<https://pytorch.org/get-started/locally/>).
cuDNN: v8.2.1 [NVidia cuDNN archive](<https://developer.nvidia.com/rdp/cudnn-archive>).
