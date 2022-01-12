#ifndef CONFIG_H
#define CONFIG_H

#include <vector>
#include <string>
#include <fstream>

#include "nlohmann/json.hpp"
#include "Semiring.h"

namespace genitor2 {

    struct Config {
        // ToDo: move train|test|alphabet data storage to Genetic.
        // ToDo: Run data conversion wrt alphabet on data reading stage. Store converted data
        std::vector<char> alphabet;
        std::vector<std::string> trainingData;
        std::vector<std::string> convertedData;
        std::vector<float> testData;
        SemiringSelector::SemiringType semiring;
        size_t popSize;
        size_t nnSize;
        int min;
        int max;

        Config(int _min, int _max, size_t _popSize, size_t _nnSize, SemiringSelector::SemiringType _semiring = SemiringSelector::SemiringType::classic)
            : min(_min)
            , max(_max)
            , popSize(_popSize)
            , nnSize(_nnSize)
            , semiring(_semiring)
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
            semiring = mSemiringSelector.typeFromStr(json_data["Semiring"]);

            if (SemiringSelector::SemiringType::unknown == semiring)
            {
                std::cout << "Error! Can't find semiring specified: " << semiring
                    << ". Used " << mSemiringSelector.getSemiringName(SemiringSelector::SemiringType::classic) << std::endl;
                semiring = SemiringSelector::SemiringType::classic;
            }

            alphabet.reserve(json_data["alphabet"].size());
            for (const auto& data : json_data["alphabet"])
            {
                alphabet.push_back(std::string(data)[0]);
            }
            trainingData.reserve(json_data["trainingData"].size());
            convertedData.reserve(json_data["trainingData"].size());
            for (const auto& data : json_data["trainingData"])
            {
                trainingData.push_back(data);
                std::string converted = data;
                for (size_t i = 0; i < alphabet.size(); i++)
                {
                    std::replace(converted.begin(), converted.end(), alphabet[i], (char)i);
                }
                convertedData.push_back(std::move(converted));
            }
            testData.reserve(json_data["testData"].size());
            for (const auto& data : json_data["testData"])
            {
                testData.push_back(data);
            }
        }

        Config(Config &&other) = default;

        Config(const Config& other) = default;

        operator std::string()
        {
            std::stringstream ss("");
            ss << "Config:" << std::endl;
            ss << "\tpopSize: " << popSize << std::endl;
            ss << "\tnnSize: " << nnSize << std::endl;
            ss << "\tmin: " << min << std::endl;
            ss << "\tmax: " << max << std::endl;
            ss << "\tSemiring: " << mSemiringSelector.getSemiringName(semiring) << std::endl;
            ss << "\talphabet:";
            for (const auto& ch : alphabet)
                ss << " " << ch;
            ss << std::endl;
            ss << "\ttrainingData: " << trainingData.size() << " words" << std::endl;

            return ss.str();
        }
    };

}

#endif // !CONFIG_H
