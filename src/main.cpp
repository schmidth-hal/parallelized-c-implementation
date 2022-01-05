#include "Genetic.h"
#include <torch/torch.h>

using namespace genitor2;


int main() {

    torch::Tensor tensor = torch::rand({3, 1});
    torch::Tensor tensor2 = torch::rand({2, 3});
    std::cout << tensor << std::endl;
    Genetic g(10, 2, 0, 10, 0, 6);

    g.print(tensor);

    std::cout << tensor << std::endl;
}

