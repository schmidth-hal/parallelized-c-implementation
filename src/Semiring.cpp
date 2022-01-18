#include "Semiring.h"

namespace genitor2 {
    /**
     * @brief Constructor to create a custom semiring class instance.
     * Function implementations for addition and multiplication need to be defined.
     * If it is a closed semiring, an additional closure function must be defined.
     *
     * @param zero the zero in the semiring (i.e. additive neutral element).
     * @param one the semiring's unit.
     * @param addition a function implementing addition.
     * @param multiplication a function implementing multiplication.
     * @param closure a unary function implementing the closure operation. Can be nullptr if the semiring is not complete.
     * @param extension a table containing additional semiring elements such as infinity used in the semiring.
     */
    Semiring::Semiring(int64_t _zero, int64_t _one, int64_t (*_addition)(int64_t, int64_t),
                       int64_t (*_multiplication)(int64_t, int64_t),
                       int64_t (*_closure)(int64_t, int64_t), int64_t *_extension)
            :
            zero(_zero),
            one(_one),
            add(_addition),
            mult(_multiplication),
            extension(_extension) {
        if (_closure != nullptr) {
            closure = _closure;
            completeSemiring = true;
        } else {
            completeSemiring = false;
        }
        init_cuda();
        // TODO setmetatable(self, Semiring) -- what is this???
    };

    /**
     * @brief Destroy the Semiring object
     *
     */
    Semiring::~Semiring() {
        /*free(add);
        free(mult);
        free(closure);
        free(extension);*/
        end_cuda();
    };

    /**
     * @brief Custom tensormult - a Matrix-Multiplication with custom addition and multiplication
     *
     * @param x torch tensor
     * @param y torch tensor
     * @return torch tensor
     */
    torch::Tensor Semiring::tensormult(torch::Tensor x, torch::Tensor y) const {
        if (x.size(0) * x.size(1) < 16 && y.size(0) * y.size(1) < 16)
            return this->tensormult_cpu(x, y);
        else
            return tensormult_cuda(x, y, this->add, this->mult);
    };

    /**
     * @brief Custom tensormult - a Matrix-Multiplication with custom addition and multiplication
     * is called for matrixes with less than 16 elements
     *
     * @param x torch tensor
     * @param y torch tensor
     * @return torch tensor
     */
    torch::Tensor Semiring::tensormult_cpu(torch::Tensor x, torch::Tensor y) const {
        int dimX = x.size(0);
        int dimY = y.size(1);
        torch::Tensor res = torch::empty({dimX, dimY}, torch::kLong);
        int64_t sum, temp;
        for (size_t i = 0; i < dimX; i++)
        {
            for (size_t j = 0; j < dimY; j++)
            {
                sum = this->zero;
                for (size_t k = 0; k < x.size(1); k++)
                {
                    temp = this->mult(x[i][k].item<int64_t>(), y[k][j].item<int64_t>());
                    sum = this->add(sum, temp);
                }
                res[i][j] = sum;
            }
        }

        return res;

    };

    /**
     * @brief Provide the signature of the instantiated semiring.
     *
     * @param addition a function implementing addition.
     * @param multiplication a function implementing multiplication.
     * @param zero the zero in the semiring (i.e. additive neutral element).
     * @param one the semiring's unit.
     */
    void Semiring::getSignature(int64_t (*_addition)(int64_t, int64_t), int64_t (*_multiplication)(int64_t, int64_t),
                                int64_t *_zero, int64_t *_one) {
        _addition = add;
        _multiplication = mult;
        *_zero = zero;
        *_one = one;
    };
}
