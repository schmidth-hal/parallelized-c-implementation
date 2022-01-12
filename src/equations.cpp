#include "equations.h"
#include <cmath>
#include <torch/torch.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <cstring>

namespace genitor2 {

    /**
    * Constructor for Equations objects
    * @param id an id only used for test purposes which should be setup by the calling instance to make sure it is unique
    * @param min, max weights may be drawn as ints from [min, max]
    * @param size the size of the corresponding SNN
    * @param trainingDataId Id for the training data arguments
    * @param testDataId Id for the training data output
    * */
    Equations::Equations(int id, const Config &_config)
        : id(id)
        , size(_config.nnSize)
        , alphabet(_config.alphabet)
        //, trainingData(_config.trainingData)
        //, convertedData(_config.convertedData)
        //, testData(_config.testData)
    {
        binaryLength = floor(log2(_config.max) + 1);
        maxNum = (int) pow(2, binaryLength) - 1;
        weights = randomMatrix((int) alphabet.size(), _config.min, _config.max, size);
        linear = torch::empty((int) alphabet.size() * size * size, torch::kLong);
        int m = 0;
        auto weights_a = weights.accessor<int64_t, 3>();
        std::vector<int> tempBinary((alphabet.size() * size * size * binaryLength), 0);
        for (int j = 0; j < alphabet.size(); j++) {
            for (int k = 0; k < size; k++) {
                for (int l = 0; l < size; l++) {
                    convertIntToBinary(weights_a[j][k][l], binaryLength, (m * binaryLength), tempBinary);
                    linear[m] = weights_a[j][k][l];
                    m++;
                }
            }
        }
        binary = torch::tensor(tempBinary, torch::kByte);
        
        semiring = mSemiringSelector.getSemiring(_config.semiring);
        if (nullptr == semiring)
        {
            std::cout << "Error! Semiring is not found: " << _config.semiring 
                << ". Will be used " << mSemiringSelector.getSemiringName(SemiringSelector::SemiringType::classic) << std::endl;
            semiring = mSemiringSelector.getSemiring(SemiringSelector::SemiringType::classic);
        }
    }

    /**
    * Converts an unsigned integer to binary representation (leftmost position is most significant bit).
    * @param int the (unsigned) integer to be converted.
    * @param bits the number of bits used to represent the integer in binary. Must be high enough to properly store the entire number
    * @param pos pos in the vector where the binary representation will be inserted
    * @param array the binary representation will be stored in this vector
    * @return the array containing the binary representation of the given unsigned integer
    * */
    void Equations::convertIntToBinary(unsigned int num, int bits, int pos, std::vector<int> &array) {
        for (int i = 0; (num != 0) && (i < bits); i++) {
            array[pos + i] = num % 2;
            num = num / 2;
        }
    }

    /**
    * Converts the binary chromosome (stored in binary) to decimal representation
    * */
    void Equations::convertToDecimal() {
        std::vector<int> temp(this->binary.size(0) / this->binaryLength);
        auto binaryAccessor = this->binary.accessor<uint8_t, 1>();

        int i = 0, j = 0, k = 0;
        int binaryPos = 0;

        for (int m = 0; m < temp.size(); m++) {
            int num = 0;
            int exp = this->binaryLength - 1;
            for (int n = 0; n < this->binaryLength; n++) { // go through one number in binary representation

                if (exp > 0) num += binaryAccessor[binaryPos] * (pow(2, exp)); // binaryLength > 1
                else num += binaryAccessor[binaryPos]; // binaryLength = 1

                --exp;
                ++binaryPos;
            }

            temp[m] = num;
            this->weights[i][j][k] = num;

            ++k;
            if (k >= this->size) {
                k = 0;
                ++j;
                if (j >= this->size) {
                    j = 0;
                    if (i < this->alphabet.size() - 1) {
                        ++i;
                    }
                }
            }
        }

        this->linear = torch::tensor(temp, torch::kInt);
    }

    void Equations::convertToBinary() {
        std::vector<int> temp((linear.size(0) * this->binaryLength), 0);
        auto target_linear_a = linear.accessor<int64_t, 1>();
        for (int i = 0; i < linear.size(0); i++) {
            Equations::convertIntToBinary(target_linear_a[i], this->binaryLength, (i * this->binaryLength), temp);
        }
        binary = torch::tensor(temp, torch::kByte);
    }


    /**
    * Set the semiring to s.
    * @param s the semiring to be used
    * */
    void Equations::setSemiring(Semiring* s) {
        semiring = s;
    }

    /**
    * Generate weight matrix with random integer values.
    * Initialise weights with random values in the range [min,max].
    * @param alpha the size of the alphabet
    * @param min the smallest possible random value chosen
    * @param max the highest possible random value chosen
    * @param n the size of the SNN
    * @return w the weight matrix with random entries
    * */
    torch::Tensor Equations::randomMatrix(int alpha, int min, int max, int n) {
        torch::Tensor w = torch::randint(min, max, {alpha, n, n}, torch::kLong);
        return w;
    }

    /**
    * Generate weight matrix with all weights equal to zero
    * @return w the weight matrix
    * */
    torch::Tensor Equations::zeroMatrix(int alpha, int n) {
        return torch::zeros({alpha, n, n}, torch::kLong);
    }

    /*
    * Generate weight matrix with all weights equal to one
    * @return w the weight matrix
    * */
    torch::Tensor Equations::oneMatrix(int alpha, int n) {
        return torch::ones({alpha, n, n}, torch::kLong);
    }

    /**
    * Set the weight matrix between the gate and the state layer of the neural net.
    * The weight matrix must have the format in the format { ["a"] = {{j1,j2,...,jn},{m1,m2,...mn}}},
    * to indicate that from gate neuron (a,1) to state neuron 1, the weight has value
    * j1, from (a,1) to 2, value j2, ..., from (a,2) to n, value mn etc.
    * @param weightTensor the weight tensor where entry [i][j][k] corresponds to weight of symbol at index i from node j to node k
    * @see weightsCountAs
    * */
    void Equations::setWeights(torch::Tensor weightTensor) {
        weights = weightTensor;
    }

    /**
    * @return the weight tensor where entry[i][j][k] corresponds to weight of symbol at index i from node j to node k
    * */
    torch::Tensor Equations::getWeights() {
        return weights;
    }

    /**
    * Adjust the weights so that they correspond to their linear representation
    * */
    void Equations::setWeightsFromLinear() {
        int m = 0;
        for (int i = 0; i < alphabet.size(); i++) {
            for (int j = 0; j < size; j++) {
                for (int k = 0; k < size; k++) {
                    weights[i][j][k] = linear[m];
                    m++;
                }
            }
        }
    }

    /**
    * Set the series to the given series.
    * @param series the function to be used as the series
    * */
    //void Equations::setSeries(const std::vector<float> &series) {
    //    testData = series;
    //}

    /**
    * @return the series
    * */
    //std::vector<float> Equations::getSeries() {
    //    return testData;
    //}

    /**
    * Set the core size of the corresponding SNN.
    * @param stateNum the desired size. Must be > 0, otherwise set size to 1.
    * */
    void Equations::setNumberOfStates(int stateNum) {
        size = (stateNum > 0) ? stateNum : 1;
    }

    int Equations::getNumberOfStates() {
        return size;
    }

    /**
    * Set alphabet.
    * @param sigma the alphabet as a table of characters
    * */
    void Equations::setAlphabet(const std::vector<char> &sigma) {
        alphabet = sigma;
    }

    std::vector<char> Equations::getAlphabet() {
        return alphabet;
    }

    // Set the training data.
    // @param set a table containing the words to be used as input for the series to generate the training data
    //void Equations::setTrainingsData(const std::vector<std::string> &set) {
    //    trainingData = set;
    //}

    // Compute the value of state neuron i after processing a word.
    // @param i the neuron corresponding to state i
    // @param word a string
    // @return the value of state i after processing word
    double Equations::getStateValue(int i, const std::string &word) {
        double stateVal = 0;
        if (word.empty()) {
            if (i == 1) { // if true then "and" returns second part aka semiring->one
                //if in addition semiring->one is true then "or" rewturns that
                //in addition lua just see "false" and "null" as false everything else is true
                if (semiring->one != NULL) { stateVal = semiring->one; }
                else { stateVal = semiring->zero; } //else "or" returns semiring->zero
            } else { stateVal = (i == 1); }//if i==1 is false then and would return it as proof why "and" fails
        } else if (word.length() == 1) {
            stateVal = this->weights[this->lookUpSymbolIndex(word[0])][1][i].item<double>();
        } else {
            std::string stem = word.substr(0, word.length() - 2);
            char suffix = word[word.length() - 1];
            if (0 < i && i <= this->size) {
                for (int j = 0; j < this->size; j++) {
                    stateVal = semiring->add(stateVal, semiring->mult(
                            this->weights[this->lookUpSymbolIndex(suffix)][j][i].item<double>(),
                            this->getStateValue(j, stem)));
                }
            }
        }
        return stateVal;
    }

    // TODO use better data structure for this
    //Look up the index number of a symbol of the alphabet
    //@param symbol a character to look the index up for
    int Equations::lookUpSymbolIndex(char symbol) {
        int index = 0;
        for (int i = 0; i < this->alphabet.size(); i++) {
            if (this->alphabet[i] == symbol) {
                return i;
            }
        }
        return index;
    }

    // Performs a forward pass and returns the output of the neural net, asssuming it is normalised.
    // @param word the word to perform the forward pass for
    // @return the value after performing a forward pass on input word
    double Equations::forward(const std::string &word) {
        long length = (long) word.length();
        torch::Tensor states = torch::zeros({length + 1, this->size}, torch::kLong);
        // Alternative: torch::empty(word.length()+1, this->size, torch::kLong);
        states[0] = torch::zeros(this->size, torch::kLong);
        states[0][0] = semiring->one;
        for (int t = 1; t < word.length() + 1; t++) {

            //std::cout << states[t - 1] << std::endl;
            //std::cout << states[t - 1].contiguous().view({this->size, 1}).transpose(0, 1) << std::endl;

            states[t] = (semiring->tensormult(states[t - 1].contiguous().view({this->size, 1}).transpose(0, 1),
                                              this->weights[word[t - 1]])).view(this->size);
        }
        return states[word.length()][this->size - 1].item<double>();
    }

    // Compute the mean squared error of the net for the entire training data.
    //@return the MSE for the current training data
    float Equations::squaredError(const std::vector<std::string> &convertedData, const std::vector<float> &testData) {
        double sum = 0;
        for (int i = 0; i < convertedData.size(); i++) {
            double err = (testData[i] - forward(convertedData[i]));
            sum += err * err;
        }
        return sum / convertedData.size();
    }

    //@alpha the size of the alphabet
    //Print weights in a readable format.
    void Equations::printWeights(int alpha) {
        for (int i = 0; i < alpha; i++) {
            for (int j = 0; j < this->size; j++) {
                for (int k = 0; k < this->size; k++) {
                    std::cout << "Weight (" << alphabet[i] << ", " << j << ") -> " << " : " << this->weights[i][j][k]
                              << std::endl;
                }
            }
        }
    }

    //Print automaton to console.
    void Equations::printAutomaton() {
        std::cout << "Automaton has " << this->size << " states " << std::endl;
        std::cout << "Transitions (state j) --symbol--> (state k): weight" << std::endl;
        for (int i = 0; i < this->alphabet.size(); i++) {
            for (int j = 0; j < this->size; j++) {
                for (int k = 0; k < this->size; k++) {
                    std::cout << "(" << j << ") --" << this->alphabet[i] << "--> (" << k << ") : "
                              << this->weights[i][j][k] << std::endl;
                }
            }
        }
    }

    // Export the automaton to a *.gv file to later draw it.
    //@name the file name as string (without extension).
    void Equations::exportAutomatonToFile(const std::string &name) {
        std::ofstream myFile;
        myFile.open(name + ".gv");
        myFile << "digraph " << name << " {\n\trankdir=LR\n\tl -> q1 [label=\"" << semiring->one << "\"];\n";
        std::string label = "";
        for (int j = 1; j < this->size; j++) {
            for (int k = 1; k < this->size; k++) {
                label = "";
                for (int i = 0; i < this->alphabet.size(); i++) {
                    if ((this->weights[i][j][k].item<double>() != semiring->zero) ||
                        (semiring->zero == INT32_MIN && this->weights[i][j][k].item<double>() < -1000000000)) {
                        label = label + this->alphabet[i] + "/" +
                                std::to_string(this->weights[i][j][k].item<double>()) + "\n";
                    }

                }
                if (label != "") {
                    myFile << "\tq" << j << " -> q" << k << " [label=\"" << label << "\"];\n";
                }
            }
        }
        myFile << "\tq" << this->size << " -> g [label=\"" << semiring->one
               << "\"];\n\tl [style = invis];\n\tg [style = invis];\n}";
        myFile.close();
    }


    std::string exec(const char *cmd) {
        //std::array<char, 128> buffer;
        //std::string result;
        //std::unique_ptr<FILE, decltype(&pclose)> pipe(popen(cmd, "r"),
        //                                              pclose);//Replace popen and pclose with _popen and _pclose for Windows.
        //if (!pipe) {
        //    throw std::runtime_error("popen() failed!");
        //}
        //while (fgets(buffer.data(), buffer.size(), pipe.get()) != nullptr) {
        //    result += buffer.data();
        //}
        //return result;
        std::ifstream file(cmd);
        if (!file) {
            throw std::runtime_error("exec: Error! Can't open file!");
        }
        std::stringstream file_data;
        file_data << file.rdbuf();
        return file_data.str();
    }

    const char *cmd;

    // Export automaton to a *.gv file and produce a png file with the drawn automaton
    //@name the file name as string (without extension)
    void Equations::drawAutomaton(const std::string &name) {
        this->exportAutomatonToFile(name);
        std::string cmd_str = "dot -Tpng " + name + ".gv -o " + name + ".png";
        cmd_str.length();
        cmd = new char[cmd_str.length() + 1];
        char *cmd_tmp = new char[cmd_str.length() + 1];
        std::strcpy(cmd_tmp, cmd_str.c_str());
        cmd = cmd_tmp;
        exec(cmd);
    }

    // Print values of the states (nodes) after processing a word
    //@param word the word to process
    void Equations::printStatesAfter(const std::string &word) {
        for (int i = 0; i < this->size; i++) {
            std::cout << "q(" << i << ", " << word << "): " << this->getStateValue(i, word) << std::endl;
        }
    }

    Equations::~Equations() {

    }
}
