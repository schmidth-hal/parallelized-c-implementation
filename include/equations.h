#ifndef EQUATIONS_H
#define EQUATIONS_H

#include <vector>
#include <torch/torch.h>
#include <iostream>
#include "Semiring.h"
#include "Config.h"

namespace genitor2 {
    // ToDo: add here functions definition. Realization of functions should be in equations.cpp

    // Implements a population member (SNN) for the Genitor algorithm.
    class Equations {

    protected:
        const Semiring* semiring;

    public:
        int id;
        std::vector<char> alphabet;
        //std::vector<std::string> trainingData;
        //std::vector<std::string> convertedData;
        //std::vector<float> testData;
        torch::Tensor weights;
        torch::Tensor binary;
        torch::Tensor linear;
        int size;
        int binaryLength;
        int maxNum;

        Equations(int id, const Config &config);

        //doesnt return array but overwrittes data on pointer
        static void convertIntToBinary(unsigned int num, int bits, int pos, std::vector<int> &array);

        void convertToDecimal();
        void convertToBinary();

        void setSemiring(Semiring* s);

        torch::Tensor randomMatrix(int alphabet, int min, int max, int n);

        torch::Tensor zeroMatrix(int alpha, int n);

        torch::Tensor oneMatrix(int alpha, int n);

        void setWeights(torch::Tensor weightTensor);

        torch::Tensor getWeights();

        void setWeightsFromLinear();

        //void setSeries(const std::vector<float> &series);

        //std::vector<float> getSeries();

        void setNumberOfStates(int stateNum);

        int getNumberOfStates();

        void setAlphabet(const std::vector<char> &sigma);

        std::vector<char> getAlphabet();

        //void setTrainingsData(const std::vector<std::string> &set);

        double getStateValue(int i, const std::string &word);

        int lookUpSymbolIndex(char symbol);

        double forward(const std::string &word); //not sure

        float squaredError(const std::vector<std::string> &convertedData, const std::vector<float> &testData);

        void printWeights(int alpha);

        void printAutomaton();

        void exportAutomatonToFile(const std::string &name);

        void drawAutomaton(const std::string &name);

        void printStatesAfter(const std::string &word);

        ~Equations();
    };

}
#endif // !EQUATIONS_H
