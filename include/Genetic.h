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
#include "Config.h"

namespace genitor2 {
    

    class Genetic {
    public:
        struct Individual {
            Equations nn;
            float fitness;
            Individual(const Equations& _nn, float _fitness)
                : nn(_nn)
                , fitness(_fitness)
            {};

            void updateFitness(const std::vector<std::string>& convertedData, const std::vector<float>& testData)
            {
                nn.convertToDecimal();
                fitness = nn.squaredError(convertedData, testData);
            };
        };

        Config config;
        std::vector<char> alphabet;
        std::vector <Individual> population;
        int size;
        int binaryLength;
        int numOfWeights;
        std::vector<int> ranking;

        Genetic(const Config &config);

        ~Genetic() noexcept;

        void convertToDecimal();

        void rank(bool updateFitness = false);

        void train(int epochs, int crossoverLength, bool chooseParentStatic, bool directedMutation);

        int crossoverLength(float best) const;

        std::tuple<int, int> chooseParents(std::vector<bool> &alreadyUsed);

        int randomParentIndex();

        void print(torch::Tensor &colTensor) const;

        torch::Tensor crossingOver(torch::Tensor &parent1, torch::Tensor &parent2, int pos, int length);

        int hammingDistance(torch::Tensor &tensor1, torch::Tensor &tensor2);

        torch::Tensor mutate(torch::Tensor &tensor, int numMutations);

        void mutateDirected(const Individual &net, int replacement);

        Individual final();

    private:
        int popSize;
        int idNextIndividual;
        std::mt19937 *randomGen;
    };

    torch::Tensor copy1DTensor(const torch::Tensor &tensor);
}
#endif // !GENETIC_H