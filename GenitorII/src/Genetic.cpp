/** Implementation of a variant of Genitor to train SNNs. */

#include "Genetic.h"

namespace genitor2
{
//local Eq = require "Equations"
//require 'torch'
//local Data = require 'Data'
//local Data = require 'DataFromPyTo'
//local Genetic = {}
//Genetic.__index = Genetic
int maxId = 0;

class Genetic{
    public:
        // alphabet
        Equation population[];
        int size;
        int binaryLength;
        int numOfWeights;
        int ranking[];

        Genetic(int popSize, int nnSize, int min, int max, unsigned int trainingDataId, unsigned int testDataId);
        ~Genetic() noexcept;

        void convertToDecimal();
        void rank(); // 2 returns
        void train(int epochs, int crossoverLength, bool chooseParentStatic, bool directedMutation);
        int crossoverLength(int best);
        int[] chooseParents(alreadyUsed);
        int randomParentIndex();
        void print(colTensor);
        tensor1D crossingOver(parent1, parent2, pos, length);
        int hammingDistance(tensor1, tensor2);
        tensor mutate(tensor, numMutations);
        tensor1d mutateDirected(net, replacement);
        Equation final();
};

/** Constructor
 * @param popSize the size of the population
 * @param nnSize the size of the semiring neural network
 * @param min initial values for the int weights are drawn randomly from [min, max]
 * @param max initial values for the int weights are drawn randomly from [min, max]
 * @param trainingDataId Id for the training data arguments, i.e. words to be used, as specified in Data.lua
 * @param testDataId Id for the training data output, i.e. f(w), as specified in  Data.lua
 */
Genetic::Genetic(int popSize, int nnSize, int min, int max, unsigned int trainingDataId, unsigned int testDataId){
    // local seed = os.clock()*100000000000
    // print("Using seed "..seed)
    // math.randomseed(seed)
    population = Equation[popSize];
    for (int i=0; i< popSize;i++){
        Equation eq = Eq.new(i, min, max, nnSize,trainingDataId,testDataId);
        population[i] = eq;
    }

    maxId = popSize;
    alphabet = Data.alphabet[trainingDataId];
    size = nnSize;
    binaryLength = math.floor(math.log(max,2) + 1);
    numOfWeights = #self.alphabet * self.size * self.size;

    ranking = int[popSize];
    for (int i = 0, i< popSize; i++){
        ranking[i] = i;
    }

    //setmetatable(self, Genetic)
}


/**
 * Destructor
 */
Genetic::~Genetic() noexcept{

}


/**
 * Convert all chromosomes from binary to decimal representation
 */
void Genetic::convertToDecimal(){
    for(int i =0; i<popSize; i++){
        population[i].convertToDecimal();
    }
}

/**
 * Rank the individuals by computing the error and corresponding permutation table.
 * The squared error is used to determine fitness, i.e. we rank by "smallest" error
 * @return ranking a permutation table t such that population[i] is at position t[j] iff if i has the j-th smallest error
 * @return fitness a table of the errors found so far
 */
void Genetic::rank(){
    local ranking = {}
    local fitness = {}
    ranking[1] = self.ranking[1]
    fitness[1] = self.population[self.ranking[1]]:squaredError()
    for i=2, #self.population do
        local j = 1
        local inserted = false
        while (j <= #ranking and not inserted) do
        local err = self.population[self.ranking[i]]:squaredError()
    if err < fitness[j] then
    local tmp = fitness[j]
    table.insert(fitness, j, err)
    table.insert(ranking, j, self.ranking[i])
    inserted = true
    elseif j == #ranking then
    table.insert(fitness, err)
    table.insert(ranking, self.ranking[i])
    inserted = true
    end
            j = j + 1
    end
            end
    self.ranking = ranking
    return ranking, fitness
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
void Genetic::train(int epochs, int crossoverLength, bool chooseParentStatic, bool directedMutation){
    local recombs = #self.population/2
    local rk, fit = self:rank()
    local time = os.clock()
    local startingTime = time
    local previousError = self.population[self.ranking[1]]:squaredError()
    local countStagnation = 0 -- if too many iterations without improvement, increase mutation rate
    local bestFitness = fit[1]
    print("Initial error: "..fit[1])
    local size = #self.alphabet * self.size * self.size
    local binDigits = self.numOfWeights * self.binaryLength
    local dynamicCrossover = crossoverLength == 0
    for i=1, epochs do
        if dynamicCrossover then
            crossoverLength = self:crossoverLength(fit[1])
    end
    local offspring = torch.zeros(recombs, size*self.binaryLength):byte()
    local q1, q2, alreadyUsed = -1, -1, {}
    for j=1, recombs do
        if chooseParentStatic then
            q1 = q1 + 2
    q2 = q1 + 1
    else
    q1, q2 = self:chooseParents(alreadyUsed)
    end
    offspring[j] = self:crossingOver(self.population[self.ranking[q1]].binary,self.population[self.ranking[q2]].binary,math.random(1,binDigits-crossoverLength), crossoverLength) --(size-1)*self.binaryLength
    end
    local k = 1
    for j=#self.population, #self.population-recombs+1, -1 do
        self.population[self.ranking[j]].binary = offspring[k]
    maxId = maxId + 1
    self.population[self.ranking[j]].id = maxId
    k = k + 1
    end
    self:convertToDecimal()
    rk, fit = self:rank()
    if fit[1] < bestFitness then
            bestFitness = fit[1]
    end
    if fit[1] == 0 then
    print("Early finish after "..i.." iterations!")
    break
    elseif fit[1] <= 5 and directedMutation then
    self:mutateDirected(self.population[self.ranking[1]],1)
    end
    if os.clock() - time > 20 then
    for q = 1, 5 do
        Genetic.print(self.population[self.ranking[q]].linear)
    end
    print("Training is "..(i/epochs * 100).."% complete.")
    print("Current best: "..fit[1])
    print("Iteration: "..i)
    print(string.format("Elapsed time: %.2f\n", os.clock() - startingTime))
    time = os.clock()
    end
            end
    print("Total running time: ca. "..(os.clock() - startingTime).."s.")
    return fit, bestFitness
}

/**
 * Dynamically decrease crossover length as the solution quality improves.
 * @param best the error of the best solution found so for
 * @return the crossover length
 */
int Genetic::crossoverLength(int best){
        local crossoverLength = 12
        if best <= 2 then
        crossoverLength = 2
        elseif best <= 10 then
        crossoverLength = 3
        elseif best <= 20 then
        crossoverLength = 4
        elseif best <= 50 then
        crossoverLength = 6
        elseif best <= 100 then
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
int[] Genetic::chooseParents(alreadyUsed){
        parentIndex = {}
        repeat
        parentIndex[1] = self:randomParentIndex()
        until alreadyUsed[parentIndex[1]] ~= true
        repeat
        parentIndex[2] = self:randomParentIndex()
        until parentIndex[1] ~= parentIndex[2] and alreadyUsed[parentIndex[2]] ~= true
        alreadyUsed[parentIndex[1]], alreadyUsed[parentIndex[2]] = true, true
        return parentIndex[1], parentIndex[2]
}

/**
 * Randomly choose an index with a bias towards fitter parents
 * @return the index chosen
 */
int Genetic::randomParentIndex(){
    local rand = math.random(1,100)
    local pIndex
    if 1 <= rand and rand <= 15 then
            pIndex = 1
    elseif 15 < rand and rand <= 30 then
            pIndex = rand % 2 + 2
    elseif 30 < rand and rand <= 45 then
            pIndex = rand % 4 + 4
    elseif 45 < rand and rand <= 60 then
            pIndex = rand % 8 + 8
    else
    pIndex = math.random(16,#self.population)
    end
    return pIndex
}

/**
 * Print a column tensor in readable format
 * @param colTenspr the column tensor to be printed
 */
void Genetic::print(colTensor){
        local tensor = torch.Tensor(1, colTensor:size(1))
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
tensor1D Genetic::crossingOver(parent1, parent2, pos, length){
local p1 = copy1DTensor(parent1)
local p2 = copy1DTensor(parent2)
for i=pos, pos + length  do
local tmp = p1[i]
p1[i] = p2[i]
p2[i] = tmp
        end
local offspring = p1
if math.random(1,2) == 1 then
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
int Genetic::hammingDistance(tensor1, tensor2){
local dist = 0
for i=1, tensor1:size(1) do
if tensor1[i] ~= tensor2[i] then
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
tensor Genetic::mutate(tensor, numMutations){
  for k=1, numMutations do
    j = math.random(1,tensor:size(1))
    if tensor[j] == 0 then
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
tensor1d Genetic::mutateDirected(net, replacement){
  local previousBest = net:squaredError()
  local currentBest = previousBest
  local j = 1
  local target = self.population[#self.population - replacement  + 1]
  target.linear = copy1DTensor(net.linear)
  repeat
    target.linear[j] = net.linear[j] + 1
    currentBest = target:squaredError()
    if previousBest < currentBest then
      target.linear[j] = net.linear[j] - 2
      currentBest = target:squaredError()
    end
    if currentBest > previousBest then
      target.linear[j] = target.linear[j]  + 1
    else
      previousBest = currentBest
      break
    end
    j = j + 1
  until j == target.linear:size(1)
  local array = {}
  for i = 1, target.linear:size(1) do
    array = Eq.convertIntToBinary(target.linear[i], self.binaryLength, array)
  end
  target.binary = torch.Tensor(array):byte()
  self:rank()
  return target
}

/**
 * Returns the best-ranking individual
 * After training is successfully completed, this is the final NN
 * @return the population member with the least squared error
 */
Equation Genetic::final() {
    return self.population[self.ranking[1]]
}

/**
 * Make a carbon copy of a tensor
 * @param tensor the tensor to be replicated
 * @return a new object with same values as tensor
 */
copy1DTensor(tensor){
        local copy = torch.Tensor(tensor:size(1))
        for i=1, tensor:size(1) do
        copy[i] = tensor[i]
        end
        return copy
}

//return Genetic

}//namespace