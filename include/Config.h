#ifndef CONFIG_H
#define CONFIG_H

#include <vector>
#include <string>
#include <fstream>

#include "nlohmann/json.hpp"

namespace genitor2 {

    struct Config {
        // ToDo: move train|test|alphabet data storage to Genetic.
        // ToDo: Run data conversion wrt alphabet on data reading stage. Store converted data
        std::vector<char> alphabet;
        std::vector<std::string> trainingData;
        std::vector<float> testData;
        size_t popSize;
        size_t nnSize;
        int min;
        int max;

        Config(int _min, int _max, size_t _popSize, size_t _nnSize)
            : min(_min)
            , max(_max)
            , popSize(_popSize)
            , nnSize(_nnSize)
        {
            alphabet.reserve(1);
            trainingData.reserve(1);
            testData.reserve(1);
        };

        Config(const char* configPath)
        {
            // Open config file
            std::ifstream file(configPath);
            if (!file) {
                throw std::runtime_error("Error! Can't open config file!");
            }

            // parse json data
            nlohmann::json json_data;
            file >> json_data;

            // initialize config using data from json
            min = json_data["min"];
            max = json_data["max"];
            popSize = json_data["popSize"];
            nnSize = json_data["nnSize"];
            for (const auto& data : json_data["alphabet"])
            {
                alphabet.push_back(std::string(data)[0]);
            }

            for (const auto& data : json_data["trainingData"])
            {
                trainingData.push_back(data);
            }
            for (const auto& data : json_data["testData"])
            {
                testData.push_back(data);
            }
        }

        Config(Config &&other) = default;
    };

}

#endif // !CONFIG_H
