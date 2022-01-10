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

        Genetic(const Config &config);

        ~Genetic() noexcept;

        void train(int epochs, int crossoverLength, bool chooseParentStatic, bool directedMutation);

        Individual final() const;

        int crossoverLength(float best) const;

        std::tuple<int, int> chooseParents(std::vector<bool> &alreadyUsed) const;

        int randomParentIndex() const;

        static void print(const torch::Tensor &colTensor);

        torch::Tensor crossingOver(const torch::Tensor &parent1, const torch::Tensor &parent2, int pos, int length) const;

        static int hammingDistance(const torch::Tensor &tensor1, const torch::Tensor &tensor2);

        torch::Tensor mutate(const torch::Tensor &tensor, int numMutations) const;


    protected:
        void mutateDirected(const Individual &net, int replacement);

        void convertToDecimal();

        void rank();

    protected:
        Config config;
        std::vector<char> alphabet;
        std::vector <Individual> population;
        int size;
        int binaryLength;
        int numOfWeights;
        std::vector<int> ranking;
        int popSize;
        int idNextIndividual;
        std::mt19937 *randomGen;
    };
}
#endif // !GENETIC_H