#ifndef GENETIC_H
#define GENETIC_H

#include <random>
#include <list>
#include <tuple>
#include <vector>
#include <string>
#include <unordered_map>

#include <torch/torch.h>

#include "equations.h"
#include "data.h"

namespace genitor2 {
    class Genetic {
    public:
        std::vector<char> alphabet;
        std::vector<Equations> population;
        int size;
        int binaryLength;
        int numOfWeights;
        std::vector<int> ranking;

        Genetic(int popSize, int nnSize, int min, int max, const Data &data, size_t trainingDataId, size_t testDataId);

        ~Genetic() noexcept;

        void convertToDecimal();

        std::vector<float> rank();

        std::vector<float> &&train(int epochs, int crossoverLength, bool chooseParentStatic, bool directedMutation);

        int crossoverLength(float best) const;

        std::tuple<int, int> chooseParents(std::vector<bool>& alreadyUsed);

        int randomParentIndex();

        void print(torch::Tensor &colTensor) const;

        torch::Tensor crossingOver(torch::Tensor &parent1, torch::Tensor &parent2, int pos, int length);

        int hammingDistance(torch::Tensor &tensor1, torch::Tensor &tensor2);

        torch::Tensor mutate(torch::Tensor &tensor, int numMutations);

        Equations &mutateDirected(Equations &net, int replacement);

        Equations &final();

    private:
        int popSize;
        std::mt19937 *randomGen;
    };

    torch::Tensor copy1DTensor(const torch::Tensor &tensor);
}
#endif // !GENETIC_H