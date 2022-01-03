#ifndef GENETIC_H
#define GENETIC_H

#include <random>
#include <list>
#include <tuple>
#include <vector>
#include <string>
#include <torch/torch.h>

#include "equations.h"

namespace genitor2 {
    class Genetic {
    public:
        std::vector<std::string> *alphabet;
        std::vector<Equation *> population;
        int size;
        int binaryLength;
        int numOfWeights;
        std::vector<int> ranking;

        Genetic(int popSize, int nnSize, int min, int max, unsigned int trainingDataId, unsigned int testDataId);

        ~Genetic() noexcept;

        void convertToDecimal();

        std::list<float> *rank();

        std::list<float> *train(int epochs, int crossoverLength, bool chooseParentStatic, bool directedMutation);

        int crossoverLength(float best) const;

        std::tuple<int, int> chooseParents(std::vector<int> &alreadyUsed);

        int randomParentIndex();

        void print(torch::Tensor &colTensor);

        //tensor1D crossingOver(parent1, parent2, pos, length);

        //int hammingDistance(tensor1, tensor2);

        //tensor mutate(tensor, numMutations);

        Equation *mutateDirected(Equation *net, int replacement);

        Equation *final();

    private:
        int popSize;
        std::mt19937 *randomGen;
    };

    torch::Tensor copy1DTensor(const torch::Tensor &tensor);
}
#endif // !GENETIC_H