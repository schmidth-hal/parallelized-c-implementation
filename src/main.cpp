#include "Genetic.h"
#include <torch/torch.h>
#include "data.h"

using namespace genitor2;


int main() {
    std::cout << "Loading Data ..." << std::endl;

    Data data(loadData());

    std::cout << "Creating Genetic ..." << std::endl;

    Genetic g(20, 2, 0, 2, data, 1, 1);
    
    std::cout << "Training ..." << std::endl;

    g.train(1000, 2, false, false);
    
    std::cout << "Resolving ..." << std::endl;

    auto e = g.final();
}

