#include <torch/torch.h>
#include "Genetic.h"
#include "Config.h"

using namespace genitor2;

int main(int argc, char* argv[])
{
    if (argc < 2)
    {
        std::cout << "Config file is missed. Please, add path to config as an argument.";
        return 0;
    }

    std::cout << "Reading config file..." << std::endl;
    Config config(argv[1]);
    // ToDo: print configuration 

    std::cout << "Creating Genetic ..." << std::endl;
    Genetic g(config);

    std::cout << "Training ..." << std::endl;
    g.train(1000, 2, false, false);

    std::cout << "Resolving ..." << std::endl;
    auto e = g.final();

    std::cout << "Finished." << std::endl;
    return 0;
}

