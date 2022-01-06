#ifndef DATA_H
#define DATA_H

#include <vector>
#include <string>

namespace genitor2 {

    struct Data {

        std::vector<char> *alphabet;
        std::vector<std::string> *trainingData;
        std::vector<float> *testData;

        Data(std::vector<char> *_alphabet, std::vector<std::string> *_trainingData, std::vector<float> *_testData)
                : alphabet(_alphabet), trainingData(_trainingData), testData(_testData) {};

        Data(Data &&other) {
            std::swap(alphabet, other.alphabet);
            std::swap(trainingData, other.trainingData);
            std::swap(testData, other.testData);
        }


    };

    Data loadData();

}

#endif
