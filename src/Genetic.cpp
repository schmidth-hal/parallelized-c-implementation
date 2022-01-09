/** Implementation of a variant of Genitor to train SNNs. */

#include "Genetic.h"

#include <cmath>
#include <iostream>
#include <chrono>

namespace genitor2 {

    int maxId = 0; // global Variable

/** Constructor
 * @param _config the configuration parameters as Config structure
 */
    Genetic::Genetic(const Config& _config)
        : popSize(_config.popSize)
        , size(_config.nnSize)
        , ranking(_config.popSize)
        , alphabet(_config.alphabet)
        , config(_config)
    {
        std::random_device rd; // obtain a random number from hardware
        std::mt19937::result_type seed = rd();
        randomGen = new std::mt19937(seed); // seed the generator

        std::cout << "Using seed " << seed << std::endl;

        population.reserve(popSize);
        for (int i = 0; i < popSize; i++) {
            population.push_back(Equations(i, config));
        }

        maxId = popSize;
        binaryLength = std::floor(std::log2(config.max) + 1);
        numOfWeights = (int) alphabet.size() * size * size;

        for (int i = 0; i < popSize; i++) {
            this->ranking[i] = i;
        }
    }


/**
 * Destructor
 */
    Genetic::~Genetic() noexcept {
        delete randomGen;
    }


/**
 * Convert all chromosomes from binary to decimal representation
 */
    void Genetic::convertToDecimal() {
        for (int i = 0; i < popSize; i++) {
            population[i].convertToDecimal();
        }
    }


    /** //TODO: move return
     * Rank the individuals by computing the error and corresponding permutation table.
     * The squared error is used to determine fitness, i.e. we rank by "smallest" error
     * set "ranking" to a permutation table t such that population[i] is at position t[j] if i has the j-th smallest error
     * @return fitness a list of the errors found so far
     */
    std::vector<float> Genetic::rank() {

        std::vector<int> ranking_tmp(this->popSize);
        std::iota(ranking_tmp.begin(), ranking_tmp.end(), 0); // fill ranking_tmp with numbers 1,2,3,....
        std::vector<float> fitness(this->popSize, 0.f);

        // calc fitness
        for (int i = 0; i < this->popSize; i++) {
            fitness[i] = this->population[i].squaredError(config.convertedData, config.testData);
        }

        // compute ordering
        // TODO: second sort does nothing atm
        // TODO: improve performance by only using one sort
        std::stable_sort(fitness.begin(), fitness.end());
        std::stable_sort(ranking_tmp.begin(), ranking_tmp.end(),
                         [&fitness](size_t i1, size_t i2) { return fitness[i1] < fitness[i2]; });

        std::swap(this->ranking, ranking_tmp);

        return fitness;
    }


    /**
     * Performs the genetic training algorithm
     * @param epochs the number of iterations to be executed
     * @param crossoverLength the static length of crossOver, 0 if dynamic crossover length is to be used
     * @param chooseParentStatic set to true for static and to false for dynamic parent selection
     * @param directedMutation true iff directed mutation is enabled
     * @return fit the (sorted/ranked) table of errors
     */
    std::vector<float> &&
    Genetic::train(int epochs, int crossoverLength, bool chooseParentStatic, bool directedMutation) {
        int recombs = this->popSize / 2;
        std::vector<float> fit(this->rank());
        auto time = std::chrono::steady_clock::now();
        auto startingTime = time;
        //float previousError = population[ranking[0]]->squaredError();
        //int countStagnation = 0; // if too many iterations without improvement, increase mutation rate
        float bestFitness = fit.front();
        std::cout << "Initial error: " << bestFitness << std::endl;

        int size = (int) this->alphabet.size() * this->size * this->size;
        int binDigits = this->numOfWeights * this->binaryLength;
        bool dynamicCrossover = (crossoverLength == 0);
        for (int i = 0; i < epochs; i++) {
            if (dynamicCrossover)
                crossoverLength = this->crossoverLength(fit.front());

            torch::Tensor offspring = torch::zeros({recombs, size * binaryLength}, torch::kByte);
            int q1 = -1, q2 = -1;
            std::vector<bool> alreadyUsed(popSize, false);
            for (int j = 0; j < recombs; j++) {

                if (chooseParentStatic) {
                    q1 = q1 + 2;
                    q2 = q1 + 1;
                } else {
                    std::tuple<int, int> q(chooseParents(alreadyUsed));
                    q1 = std::get<0>(q);
                    q2 = std::get<1>(q);
                }

                std::uniform_int_distribution<> dis(0, binDigits - crossoverLength); // define the range
                int rand = dis(*this->randomGen);
                offspring[j] = crossingOver(population[ranking[q1]].binary, population[ranking[q2]].binary, rand,
                                            crossoverLength);
            }
            int k = 1;
            for (int j = popSize - 1; j > popSize - recombs; j--) {
                population[ranking[j]].binary = offspring[k];
                maxId = maxId + 1;
                population.at(ranking.at(j)).id = maxId;
                k = k + 1;
            }

            convertToDecimal();
            fit = rank();
            if (fit.front() < bestFitness) {
                bestFitness = fit.front();
            }

            if (fit.front() == 0) {
                std::cout << "Early finish after " << i << " iterations!" << std::endl;
                break;
            } else if (fit.front() <= 5 && directedMutation) {
                mutateDirected(population[ranking[0]], 1);
            }

            auto diff = std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::steady_clock::now() - time).count();
            if (diff > 20) {
                std::cout << "Top 5 best equations: " << std::endl;
                for (int q = 0; q < 5; q++) {
                    print(population[ranking[q]].linear);
                }

                std::cout << "Training is " << ((float) (i + 1) / (float) epochs * 100) << "% complete." << std::endl;
                std::cout << "Current best: " << fit.front() << std::endl;
                std::cout << "Iteration: " << i << std::endl;
                std::cout << "Elapsed time: " << std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::steady_clock::now() - startingTime).count() << "s"
                          << std::endl;
                time = std::chrono::steady_clock::now();
            }
        }
        std::cout << "Total running time: ca. " << std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now() - startingTime).count() << "s." << std::endl;
        return std::move(fit);
    }


    /**
     * Dynamically decrease crossover length as the solution quality improves.
     * @param best the error of the best solution found so for
     * @return the crossover length
     */
    int Genetic::crossoverLength(float best) const {
        int crossoverLength = 12;
        if (best <= 2) {
            crossoverLength = 2;
        } else if (best <= 10) {
            crossoverLength = 3;
        } else if (best <= 20) {
            crossoverLength = 4;
        } else if (best <= 50) {
            crossoverLength = 6;
        } else if (best <= 100) {
            crossoverLength = 8;
        }

        return std::min(crossoverLength, binaryLength);
    }


/**
 * Randomly select parents for the crossOver with a bias towards fitter parents.
 * Within one iteration, no parent is selected twice
 * @param alreadyUsed a table keeping track of the parents already selected for crossing over
 * @return two indices corresponding to the parents chosen for crossing over
 */
    std::tuple<int, int> Genetic::chooseParents(std::vector<bool> &alreadyUsed) {
        int parent1, parent2;

        do {
            parent1 = randomParentIndex();
        } while (alreadyUsed[parent1]);

        do {
            parent2 = randomParentIndex();
        } while (parent1 == parent2 || alreadyUsed[parent2]);

        alreadyUsed[parent1] = true;
        alreadyUsed[parent2] = true;
        return std::tuple<int, int>(parent1, parent2);
    }


/** //TODO: this calc doesnt make sense at all for small popSize -> can return a value > popSize
 * Randomly choose an index with a bias towards fitter parents
 * @return the index chosen
 */
    int Genetic::randomParentIndex() {
        // seed the generator
        std::uniform_int_distribution<> dis(1, 100); // define the range
        int rand = dis(*randomGen);
        int pIndex;

        if (1 <= rand && rand <= 15) {
            pIndex = 1;
        } else if (15 < rand && rand <= 30) {
            pIndex = rand % 2 + 2;
        } else if (30 < rand && rand <= 45) {
            pIndex = rand % 4 + 4;
        } else if (45 < rand && rand <= 60) {
            pIndex = rand % 8 + 8;
        } else {
            std::uniform_int_distribution<> distr2(16, this->popSize);
            pIndex = dis(*randomGen);
        }

        return (pIndex - 1) % this->popSize; // bc of lua to c conversion // mod popoSize is just a temp fix
    }


    /**
     * Print a column tensor in readable format
     * @param colTenspr the column tensor to be printed
     */
    void Genetic::print(torch::Tensor &colTensor) const {
        std::cout << colTensor.view({1, -1}) << std::endl;
    }


    /**
     * Perform the crossing-over between two parents
     * Two parents are combined by crossing-over (i.e. swapping) their binary encodings
     * corresponding beginning at position pos.
     * This produces two offsprings one of which is randomly chosen and returned.
     * @param parent1 the first parent
     * @param parent2 the second parent
     * @param pos >= 1 the position, i.e. weight
     * @param length length of the crossover
     * @return offspring (copy of) one of the parents (chosen randomly)
     */
    torch::Tensor Genetic::crossingOver(torch::Tensor &parent1, torch::Tensor &parent2, int pos, int length) {
        std::uniform_int_distribution<> dis(1, 2); // define the range
        int rand = dis(*randomGen);
        torch::Tensor offspring;

        if (rand == 1) { // choose parent 1 as base and insert parts of parent 2
            offspring = copy1DTensor(parent1);
            for (int i = pos; i < pos + length; i++) {
                offspring[i] = parent2[i];
            }
        } else { // choose parent 2 as base and insert parts of parent 1
            offspring = copy1DTensor(parent2);
            for (int i = pos; i < pos + length; i++) {
                offspring[i] = parent1[i];
            }
        }

        int distance = hammingDistance(parent1, parent2);
        mutate(offspring, (int) (offspring.size(0) - distance) / 4);
        return offspring;
    }


    /**
     * Compute the Hamming distance between two chromosomes represented as 1D tensors
     * @param tensor1 the first tensor
     * @param2 tensor2 the 2nd tensor
     * @return the Hamming distance between the input tensors
     */
    int Genetic::hammingDistance(torch::Tensor &tensor1, torch::Tensor &tensor2) {
        int dist = 0;
        for (int i = 0; i < tensor1.size(0); i++) {
            if (tensor1[i].item<uint8_t>() != tensor2[i].item<uint8_t>())
                dist = dist + 1;
        }
        return dist;
    }


    /**
     * Perform the mutation operation on a chromosome
     * @param tensor the chromosome represented as 1D tensor to be mutated
     * @param numMutations the number of mutations, i.e. bits to be flipped
     * @return the tensor after mutation with some bits flipped
     */
    torch::Tensor Genetic::mutate(torch::Tensor &tensor, int numMutations) {
        for (int k = 0; k < numMutations; k++) {
            std::uniform_int_distribution<> dis(0, (int) (tensor.size(0) - 1)); // define the range
            int j = dis(*randomGen);
            tensor[j] = tensor[j].item<uint8_t>() == 0 ? 1 : 0;
        }
        return tensor;
    }


    /**
     * Perform a directed mutation operation on the net
     * @param net the net to apply directed mutation on (usually best-ranked pop member)
     * @param replacement the offset index of the pop member which shall be replaced by directed mutation (usualy a low-ranked member - use replacement = 1 for last member, higher values for better ranked members)
     * @return the chromosome represented as 1D tensor after directed mutation
     */
    Equations &Genetic::mutateDirected(Equations &net, int replacement) {

        float previousBest = net.squaredError(config.convertedData, config.testData);
        float currentBest;

        Equations &target = population[popSize - replacement];
        target.linear = copy1DTensor(net.linear);

        // adjust the target step by step by replacing its components with the mutated ones from net
        for (int j = 0; j < target.linear.size(1); j++) {
            target.linear[j] = net.linear[j] + 1;
            currentBest = target.squaredError(config.convertedData, config.testData);

            if (currentBest > previousBest) {
                // target performs WORSE than net (bigger error) -> adjust
                target.linear[j] = net.linear[j] - 2;
                currentBest = target.squaredError(config.convertedData, config.testData);
            }

            if (currentBest > previousBest) {
                // target still performs WORSE than net -> undo target changes
                target.linear[j] = target.linear[j] + 1;
            } else {
                // target performs better or equal to net
                break;
            }
        }

        std::vector<int> array((target.linear.size(0) * this->binaryLength), 0);
        auto target_linear_a = target.linear.accessor<int64_t, 1>();
        for (int i = 0; i < target.linear.size(0); i++) {
            Equations::convertIntToBinary(target_linear_a[i], this->binaryLength, (i * this->binaryLength), array);
        }
        target.binary = torch::tensor(array, torch::kByte);

        rank();

        return target;
    }


    /**
    * Returns the best-ranking individual
    * After training is successfully completed, this is the final NN
    * @return the population member with the least squared error
    */
    Equations &Genetic::final() {
        return population[ranking[0]];
    }


    /**
     * Make a carbon copy of a tensor
     * @param tensor the tensor to be replicated
     * @return a new object with same values as tensor
     */
    torch::Tensor copy1DTensor(const torch::Tensor &tensor) {
        torch::Tensor copy = tensor.detach().clone();
        return copy;
    }

}//namespace