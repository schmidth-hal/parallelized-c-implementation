#include "Genetic.h"
#include <torch/torch.h>
#include "data.h"

using namespace genitor2;


int main() {
    Data data(loadData());
    auto g = new Genetic(20, 2, 0, 2, data, 1, 1);
    g->train(1000, 2, false, false);
    auto e = g->final();
    e->printAutomaton();
}

