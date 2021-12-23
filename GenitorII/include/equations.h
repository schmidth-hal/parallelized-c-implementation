#ifndef EQUATIONS_H
#define EQUATIONS_H

#include <torch/torch.h>

namespace genitor2
{
    class Equation{
    public:
        float squaredError();
        void convertToDecimal();
        int id;
        torch::Tensor linear;
        torch::Tensor binary;
    };
    // ToDo: add here functions definition. Realization of functions should be in equations.cpp

}
#endif // !EQUATIONS_H