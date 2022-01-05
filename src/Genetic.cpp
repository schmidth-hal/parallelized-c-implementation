/** Implementation of a variant of Genitor to train SNNs. */

#include <cmath>
#include <iostream>
#include <chrono>

#include "Genetic.h"


namespace genitor2 {

    int maxId = 0; // global Variable

/** Constructor
 * @param popSize the size of the population
 * @param nnSize the size of the semiring neural network
 * @param min initial values for the int weights are drawn randomly from [min, max]
 * @param max initial values for the int weights are drawn randomly from [min, max]
 * @param trainingDataId Id for the training data arguments, i.e. words to be used, as specified in Data.lua
 * @param testDataId Id for the training data output, i.e. f(w), as specified in  Data.lua
 */
    Genetic::Genetic(int _popSize, int _nnSize, int _min, int _max, unsigned int _trainingDataId,
                     unsigned int _testDataId)
            : popSize(_popSize), size(_nnSize), population(_popSize), ranking(_popSize) {

        std::random_device rd; // obtain a random number from hardware
        std::mt19937::result_type seed = rd();
        randomGen = new std::mt19937(seed); // seed the generator

        std::cout << "Using seed " << seed << std::endl;

        for (int i = 0; i < popSize; i++) {
            //Equation *eq = new Equation(i, _min, _max, _size, _trainingDataId, _testDataId);
            // population[i] = eq;
        }

        maxId = popSize;
        // alphabet = {1: {"X","o"}} in data
        //alphabet = Data.alphabet[_trainingDataId];
        binaryLength = std::floor(std::log2(_max) + 1);
        numOfWeights = (int) alphabet->size() * size * size;

        for (int i = 0; i < popSize; i++) {
            ranking[i] = i;
        }
    }


/**
 * Destructor
 */
    Genetic::~Genetic() noexcept {
        delete randomGen;
        for (int i = 0; i < popSize; i++) {
            delete (population[i]);
        }
    }


/**
 * Convert all chromosomes from binary to decimal representation
 */
    void Genetic::convertToDecimal() {
        for (int i = 0; i < popSize; i++) {
            population[i]->convertToDecimal();
        }
    }


    /**
     * Rank the individuals by computing the error and corresponding permutation table.
     * The squared error is used to determine fitness, i.e. we rank by "smallest" error
     * set "ranking" to a permutation table t such that population[i] is at position t[j] if i has the j-th smallest error
     * @return fitness a list of the errors found so far
     */
    std::list<float> *Genetic::rank() {

        std::list<int> ranking_tmp(1, ranking[0]);
        auto *fitness = new std::list<float>(1, population[ranking[0]]->squaredError());

        for (int i = 1; i < popSize; i++) { // for all the other genotypes in the population
            bool inserted = false;

            float err = population[ranking[i]]->squaredError(); // err of the currently picked genotype
            //auto fitness_it(fitness->begin());
            auto ranking_tmp_it(ranking_tmp.begin());

            // go through the already ranked genotypes in ranking_tmp and insert the current genotype where it fits (based on its error)
            for (auto fitness_it = fitness->begin(); fitness_it != fitness->end(); ++fitness_it) {
                if (err < *fitness_it) {
                    // insert err at pos fitness_it and push the element at fitness_it to pos fitness_it+1
                    fitness->insert(fitness_it, err);
                    ranking_tmp.insert(ranking_tmp_it, ranking[i]);
                    inserted = true;
                    break;
                }
            }
            // err is worse than any ranked genotype so rank it at the end
            if (!inserted) {
                fitness->push_back(err);
                ranking_tmp.push_back(ranking[i]);
            }

            ++ranking_tmp_it;
        }

        std::vector<int> ranking_tmp_vec{std::make_move_iterator(std::begin(ranking_tmp)),
                                         std::make_move_iterator(std::end(ranking_tmp))};
        ranking = std::move(ranking_tmp_vec);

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
    std::list<float> *Genetic::train(int epochs, int crossoverLength, bool chooseParentStatic, bool directedMutation) {
        int recombs = popSize / 2;
        std::list<float> *fit = rank();
        auto time = std::chrono::high_resolution_clock::now();
        auto startingTime = time;
        float previousError = population[ranking[0]]->squaredError();
        int countStagnation = 0; // if too many iterations without improvement, increase mutation rate
        float bestFitness = fit->front();
        std::cout << "Initial error: " << bestFitness << std::endl;
        int size = alphabet->size() * size * size;
        int binDigits = numOfWeights * binaryLength;
        bool dynamicCrossover = crossoverLength == 0;
        for (int i = 0; i < epochs; i++) {
            if (dynamicCrossover)
                crossoverLength = Genetic::crossoverLength(fit->front());

            torch::Tensor offspring = torch::zeros({recombs, size * binaryLength}).toType(torch::ScalarType::Byte);
            int q1 = -1, q2 = -1;
            std::vector<int> alreadyUsed;
            for (int j = 0; j < recombs; j++) {

                if (chooseParentStatic) {
                    q1 = q1 + 2;
                    q2 = q1 + 1;
                } else {
                    std::tuple<int, int> q(chooseParents(alreadyUsed));
                    q1 = std::get<0>(q);
                    q2 = std::get<1>(q);
                }

                std::uniform_int_distribution<> dis(1, binDigits - crossoverLength); // define the range
                int rand = dis(*randomGen);
                offspring[j] = crossingOver(population[ranking[q1]]->binary, population[ranking[q2]]->binary, rand,
                                            crossoverLength); //(size - 1) * binaryLength
            }
            int k = 1;
            for (int j = popSize - 1; j > popSize - recombs; j--) {
                population[ranking[j]]->binary = offspring[k];
                maxId = maxId + 1;
                population.at(ranking.at(j))->id = maxId;
                k = k + 1;
            }

            convertToDecimal();
            fit = rank();
            if (fit->front() < bestFitness) {
                bestFitness = fit->front();
            }

            if (fit->front() == 0) {
                std::cout << "Early finish after " << i << " iterations!" << std::endl;
                break;
            } else if (fit->front() <= 5 && directedMutation) {
                mutateDirected(population.at(ranking.at(0)), 1);
            }

            auto diff = (std::chrono::high_resolution_clock::now() - time).count();
            if (diff > 20) {
                for (int q = 0; q < 5; q++) {
                    std::cout << population.at(ranking.at(q))->linear << std::endl;
                }

                std::cout << "Training is " << (i / epochs * 100) << "% complete." << std::endl;
                std::cout << "Current best: " << fit->front() << std::endl;
                std::cout << "Iteration: " << std::endl;
                std::cout << "Elapsed time: f" << (std::chrono::high_resolution_clock::now() - startingTime).count()
                          << std::endl;
                time = std::chrono::high_resolution_clock::now();
            }
        }
        std::cout << "Total running time: ca. " << (std::chrono::high_resolution_clock::now() - startingTime).count()
                  << "s." << std::endl;
        return fit;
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
    std::tuple<int, int> Genetic::chooseParents(std::vector<int> &alreadyUsed) {
        int parent1, parent2;

        do {
            parent1 = randomParentIndex();
        } while (alreadyUsed[parent1] == true);

        do {
            parent2 = randomParentIndex();
        } while (parent1 == parent2 || alreadyUsed[parent2] == true);

        alreadyUsed[parent1] = true;
        alreadyUsed[parent2] = true;
        return std::tuple<int, int>(parent1, parent2);
    }


/**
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
            std::uniform_int_distribution<> distr2(16, popSize);
            pIndex = dis(*randomGen);
        }

        return pIndex - 1; // bc of lua to c conversion
    }


    /**
     * Print a column tensor in readable format
     * @param colTenspr the column tensor to be printed
     */
    void Genetic::print(torch::Tensor &colTensor) {
        // creating a new tensor with the same size as the colTensor
        torch::Tensor tensor = torch::tensor({1, colTensor.size(1)});
        tensor[1] = colTensor; // TODO: is this still correct?s
        std::cout << tensor << std::endl;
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
     * @return offspring (copy of) one of the parents (chosen randomly) *after* the recombination occurred
     */
    torch::Tensor Genetic::crossingOver(torch::Tensor &parent1, torch::Tensor &parent2, int pos, int length) {
        torch::Tensor p1 = copy1DTensor(parent1);
        torch::Tensor p2 = copy1DTensor(parent2);
        for (int i = pos; i < pos + length; i++) {
            auto tmp = p1[i];
            p1[i] = p2[i];
            p2[i] = tmp;
        }

        torch::Tensor offspring = p1;
        std::uniform_int_distribution<> dis(1, 2); // define the range
        int rand = dis(*randomGen);
        if (rand == 1) {
            offspring = p2;
        }
        int distance = hammingDistance(parent1, parent2);
        mutate(offspring, (offspring.size(1) - distance) / 4);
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
        for (int i = 0; i < tensor1.size(1); i++) {
            if (tensor1[i].item<uint8_t>() != tensor2[i].item<uint8_t>())
                dist = dist + 1;
        }
        return dist;
    }


    /** TODO Leah
     * Perform the mutation operation on a chromosome
     * @param tensor the chromosome represented as 1D tensor to be mutated
     * @param numMutations the number of mutations, i.e. bits to be flipped
     * @return the tensor after mutation with some bits flipped
     */
    torch::Tensor Genetic::mutate(torch::Tensor &tensor, int numMutations) {
        for (int k = 0; k < numMutations; k++) {
            std::uniform_int_distribution<> dis(1, tensor.size(1)); // define the range
            int j = dis(*randomGen);
            if (tensor[j].item<uint8_t>() == 0)
                tensor[j] = 1;
            else
                tensor[j] = 0;

        }
        return tensor;
    }


    /**
     * Perform a directed mutation operation on the net
     * @param net the net to apply directed mutation on (usually best-ranked pop member)
     * @param replacement the offset index of the pop member which shall be replaced by directed mutation (usualy a low-ranked member - use replacement = 1 for last member, higher values for better ranked members)
     * @return the chromosome represented as 1D tensor after directed mutation
     */
    Equation *Genetic::mutateDirected(Equation *net, int replacement) {

        float previousBest = net->squaredError();
        float currentBest;
        int j = 1;

        Equation *target = population[popSize - replacement];
        target->linear = copy1DTensor(net->linear);

        // adjust the target step by step by replacing its components with the mutated ones from net
        for (j = 0; j < target->linear.size(1); j++) {
            target->linear[j] = net->linear[j] + 1;
            currentBest = target->squaredError();

            if (currentBest > previousBest) {
                // target performs WORSE than net (bigger error) -> adjust
                target->linear[j] = net->linear[j] - 2;
                currentBest = target->squaredError();
            }

            if (currentBest > previousBest) {
                // target still performs WORSE than net -> undo target changes
                target->linear[j] = target->linear[j] + 1;
            } else {
                // target performs better or equal to net
                break;
            }
        }

        auto *array = new std::vector<int>;
        for (int i = 1; i < target->linear.size(1); i++) {
            //Equation::convertIntToBinary(target->linear[i], binaryLength, array);
        }
        target->binary = (torch::tensor(array)).toType(torch::ScalarType::Byte);

        rank();

        return target;
    }


/**
 * Returns the best-ranking individual
 * After training is successfully completed, this is the final NN
 * @return the population member with the least squared error
 */

    Equation *Genetic::final() {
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