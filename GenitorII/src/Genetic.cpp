/** Implementation of a variant of Genitor to train SNNs. */

#include <random>
#include <iostream>

#include "Genetic.h"

#if 0

namespace genitor2 {
//local Eq = require "Equations"
//require 'torch'
//local Data = require 'Data'
//local Data = require 'DataFromPyTo'
//local Genetic = {}
//Genetic.__index = Genetic
    int maxId = 0;

    //temporary TODO:remove
    class Equation{

    };

    class Genetic {
    public:
        // alphabet
        std::vector<Equation *> population;
        int size;
        int binaryLength;
        int numOfWeights;
        std::vector<int> ranking;

        Genetic(int popSize, int nnSize, int min, int max, unsigned int trainingDataId, unsigned int testDataId);

        ~Genetic() noexcept;

        void convertToDecimal();

        std::vector<float> rank(); // 2 returns
        void train(int epochs, int crossoverLength, bool chooseParentStatic, bool directedMutation);

        int crossoverLength(int best);

        int[]
        chooseParents(alreadyUsed);

        int randomParentIndex();

        void print(colTensor);

        tensor1D crossingOver(parent1, parent2, pos, length);

        int hammingDistance(tensor1, tensor2);

        tensor mutate(tensor, numMutations);

        tensor1d mutateDirected(net, replacement);

        Equation final();

    private:
        int popSize;
        std::mt19937 *randomGen;
    };

/** Constructor
 * @param popSize the size of the population
 * @param nnSize the size of the semiring neural network
 * @param min initial values for the int weights are drawn randomly from [min, max]
 * @param max initial values for the int weights are drawn randomly from [min, max]
 * @param trainingDataId Id for the training data arguments, i.e. words to be used, as specified in Data.lua
 * @param testDataId Id for the training data output, i.e. f(w), as specified in  Data.lua
 */
    Genetic::Genetic(int _popSize, int _nnSize, int min, int max, unsigned int trainingDataId, unsigned int testDataId)
            : popSize(_popSize), size(_nnSize), population(popSize, Equation * ), ranking(popSize, int) {

        std::random_device rd; // obtain a random number from hardware
        unsigned int seed = rd();
        randomGen = new std::mt19937(seed); // seed the generator

        std::cout << "Using seed " << seed << std::endl;

        for (int i = 0; i < popSize; i++) {
            Equation *eq = new Equation(i, min, max, nnSize, trainingDataId, testDataId);
            population[i] = eq;
        }

        maxId = popSize;
        // alphabet = {1: {"X","o"}} in data
        //alphabet = Data.alphabet[trainingDataId];
        binaryLength = std::floor(std::log2(max) + 1);
        //numOfWeights = #self.alphabet * self.size * self.size;

        for (int i = 0; i < popSize; i++) {
            ranking[i] = i;
        }

        //setmetatable(self, Genetic);
    }


/**
 * Destructor
 */
    Genetic::~Genetic() noexcept {

    }


/**
 * Convert all chromosomes from binary to decimal representation
 */
    void Genetic::convertToDecimal() {
        for (int i = 0; i < popSize; i++) {
            population[i].convertToDecimal();
        }
    }

/**
 * Rank the individuals by computing the error and corresponding permutation table.
 * The squared error is used to determine fitness, i.e. we rank by "smallest" error
 * //@return ranking a permutation table t such that population[i] is at position t[j] iff if i has the j-th smallest error
 * @return fitness a table of the errors found so far
 */
std::vector<float> Genetic::rank() {

        std::vector<int> ranking_tmp(popSize);
        std::vector<float> fitness(popSize);
        ranking_tmp[1] = ranking[1];
        fitness[1] = self.population[ranking[1]]:squaredError();

        for (int i = 1; i< popSize; i++){
            int j = 1;
            bool inserted = false;

            while(j<= #ranking && !inserted){
                float err = population[ranking[i]].squaredError();
                if(err < fitness[j]){
                    float tmp = fitness[j];
                    table.insert(fitness, j, err);
                    table.insert(ranking_tmp, j, ranking[i]);
                    inserted = true;
                }else if(j == #ranking ){
                    table.insert(fitness, err)
                    table.insert(ranking_tmp, ranking[i])
                    inserted = true
                }
                j++;
            }
        }
        ranking = ranking_tmp;

        return fitness;
    }

/**
 * Performs the genetic training algorithm
 * @param epochs the number of iterations to be executed
 * @param crossoverLength the static length of crossOver, 0 if dynamic crossover length is to be used
 * @param chooseParentStatic set to true for static and to false for dynamic parent selection
 * @param directedMutation true iff directed mutation is enabled
 * @return fit the (sorted/ranked) table of errors
 * @return bestFitness the best individual's fitness
 */
    void Genetic::train(int epochs, int crossoverLength, bool chooseParentStatic, bool directedMutation) {
        local
        recombs = #self.population / 2
        local
        rk, fit = self:rank()
        local time = os.clock()
        local startingTime = time
        local
        previousError = self.population[self.ranking[1]]:squaredError()
        local
                countStagnation = 0--
        if too
                    many
            iterations
                    without
            improvement, increase
        mutation rate
        local bestFitness = fit[1]
        print("Initial error: "..fit[1])
        local
        size = #self.alphabet * self.size * self.size
        local binDigits = self.numOfWeights * self.binaryLength
        local dynamicCrossover = crossoverLength == 0
        for
        i = 1, epochs
        do
            if dynamicCrossover then
                crossoverLength = self:crossoverLength(fit[1])
        end
                local
        offspring = torch.zeros(recombs, size * self.binaryLength):byte()
        local
        q1, q2, alreadyUsed = -1, -1, {}
        for
        j = 1, recombs
        do
            if chooseParentStatic then
                q1 = q1 + 2
        q2 = q1 + 1
        else
        q1, q2 = self:chooseParents(alreadyUsed)
        end
        offspring[j] = self:
        crossingOver(self.population[self.ranking[q1]].binary, self.population[self.ranking[q2]].binary,
                     math.random(1, binDigits - crossoverLength), crossoverLength)--(size - 1) * self.binaryLength
        end
        local k = 1
        for
        j =#self.population, #self.population - recombs + 1, -1
        do
            self.population[self.ranking[j]].binary = offspring[k]
        maxId = maxId + 1
        self.population[self.ranking[j]].id = maxId
        k = k + 1
        end
        self:
        convertToDecimal()
        rk, fit = self:rank()
        if fit[1] < bestFitness
        then
                bestFitness = fit[1]
        end
        if fit[1] == 0
        then
                print("Early finish after "..i..
        " iterations!")
        break
        elseif
        fit[1] <= 5 and directedMutation
        then
        self:
        mutateDirected(self.population[self.ranking[1]], 1)
        end
        if os.clock() - time > 20
        then
        for
        q = 1, 5
        do
            Genetic.print(self.population[self.ranking[q]].linear)
        end
                print("Training is "..(i / epochs * 100)..
        "% complete.")
        print("Current best: "..fit[1])
        print("Iteration: "..i)
        print(string.format("Elapsed time: %.2f\n", os.clock() - startingTime))
        time = os.clock()
        end
                end
        print("Total running time: ca. "..(os.clock() - startingTime)..
        "s.")
        return fit, bestFitness
    }

/**
 * Dynamically decrease crossover length as the solution quality improves.
 * @param best the error of the best solution found so for
 * @return the crossover length
 */
    int Genetic::crossoverLength(int best) {
        local crossoverLength = 12
        if best <= 2
        then
                crossoverLength = 2
        elseif
        best <= 10
        then
                crossoverLength = 3
        elseif
        best <= 20
        then
                crossoverLength = 4
        elseif
        best <= 50
        then
                crossoverLength = 6
        elseif
        best <= 100
        then
                crossoverLength = 8
        end
        return math.min(crossoverLength, self.binaryLength)
    }

/**
 * Randomly select parents for the crossOver with a bias towards fitter parents.
 * Within one iteration, no parent is selected twice
 * @param alreadyUsed a table keeping track of the parents already selected for crossing over
 * @return two indices corresponding to the parents chosen for crossing over
 */
    void Genetic::chooseParents(std::vector<int> &alreadyUsed, int* parentIndex1, int* parentIndex2){
        int parent1, parent2;

        do{
            parent1 = randomParentIndex();
        }while(alreadyUsed[parent1] == true);

        do{
            parent2 = randomParentIndex();
        }while(parent1 == parent2 || alreadyUsed[parent2] == true);

        alreadyUsed[parent1] = true;
        alreadyUsed[parent2] = true;
    }

/**
 * Randomly choose an index with a bias towards fitter parents
 * @return the index chosen
 */
    int Genetic::randomParentIndex() {
        std::uniform_int_distribution<> distr(1, 100); // define the range
        int rand = distr(randomGen);
        int pIndex;

        if (1 <= rand && rand <= 15){
            pIndex = 1;
        }else if(15 < rand && rand <= 30){
            pIndex = rand % 2 + 2;
        }else if(30 < rand && rand <= 45){
            pIndex = rand % 4 + 4;
        }else if(45 < rand && rand <= 60){
            pIndex = rand % 8 + 8;
        }else{
            std::uniform_int_distribution<> distr2(16, popSize);
            pIndex = distr(randomGen);
        }

        return pIndex-1; // bc of lua to c conversion
    }

/**
 * Print a column tensor in readable format
 * @param colTenspr the column tensor to be printed
 */
    void Genetic::print(colTensor) {
        local
        tensor = torch.Tensor(1, colTensor:size(1))
        tensor[1] = colTensor
        print(tensor)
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
    tensor1D Genetic::crossingOver(parent1, parent2, pos, length) {
        local p1 = copy1DTensor(parent1)
        local p2 = copy1DTensor(parent2)
        for
        i = pos, pos + length
        do
            local tmp = p1[i]
            p1[i] = p2[i]
        p2[i] = tmp
        end
        local offspring = p1
        if math.random(1, 2) == 1
        then
                offspring = p2
        end
        local distance = Genetic.hammingDistance(parent1, parent2)
        Genetic.mutate(offspring, (offspring:size(1) - distance) / 4)
        return offspring
    }


/**
 * Compute the Hamming distance between two chromosomes represented as 1D tensors
 * @param tensor1 the first tensor
 * @param2 tensor2 the 2nd tensor
 * @return the Hamming distance between the input tensors
 */
    int Genetic::hammingDistance(tensor1, tensor2) {
        local dist = 0
        for
        i = 1, tensor1:size(1)
        do
            if tensor1[i]
        ~ = tensor2[i]
        then
                dist = dist + 1
        end
                end
        return dist
    }


/**
 * Perform the mutation operation on a chromosome
 * @param tensor the chromosome represented as 1D tensor to be mutated
 * @param numMutations the number of mutations, i.e. bits to be flipped
 * @return the tensor after mutation with some bits flipped
 */
    tensor Genetic::mutate(tensor, numMutations) {
        for
        k = 1, numMutations
        do
            j = math.random(1, tensor:size(1))
        if tensor[j] == 0
        then
                tensor[j] = 1
        else
        tensor[j] = 0
        end
                end
        return tensor
    }

/**
 * Perform a directed mutation operation on the net
 * @param net the net to apply directed mutation on (usually best-ranked pop member)
 * @param replacement the offset index of the pop member which shall be replaced by directed mutation (usualy a low-ranked member - use replacement = 1 for last member, higher values for better ranked members)
 * @return the chromosome represented as 1D tensor after directed mutation
 */
    tensor1d Genetic::mutateDirected(net, replacement) {
        local
        previousBest = net:squaredError()
        local currentBest = previousBest
        local j = 1
        local
        target = self.population[#self.population - replacement + 1]
        target.linear = copy1DTensor(net.linear)
        repeat
        target.linear[j] = net.linear[j] + 1
        currentBest = target:squaredError()
        if previousBest < currentBest
        then
        target.linear[j] = net.linear[j] - 2
        currentBest = target:squaredError()
        end
        if currentBest > previousBest
        then
        target.linear[j] = target.linear[j] + 1
        else
        previousBest = currentBest
        break
        end
                j = j + 1
        until
        j == target.linear:size(1)
        local array = {}
        for
        i = 1, target.linear:size(1)
        do
            array = Eq.convertIntToBinary(target.linear[i], self.binaryLength, array)
        end
        target.binary = torch.Tensor(array):byte()
        self:
        rank()
        return target
    }

/**
 * Returns the best-ranking individual
 * After training is successfully completed, this is the final NN
 * @return the population member with the least squared error
 */
&Equation Genetic::final() {
    return population[ranking[0]]
}

/**
 * Make a carbon copy of a tensor
 * @param tensor the tensor to be replicated
 * @return a new object with same values as tensor
 */
tensor1D copy1DTensor(tensor){
            tensor1d copy = torch.Tensor(tensor:size(1));
            for(int i = 0; i< tensor.size(1); i++){
                copy[i] = tensor[i];
            } i=1, tensor:size(1) do
            return copy
    }

//return Genetic

}//namespace

#endif