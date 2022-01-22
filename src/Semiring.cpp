#include "Semiring.h"
#include "SemiringType.h"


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
                       int64_t (*_closure)(int64_t, int64_t), int64_t *_extension, SemiringType _type)
            :
            zero(_zero),
            one(_one),
            add(_addition),
            mult(_multiplication),
            extension(_extension),
            type(_type){
        if (_closure != nullptr) {
            closure = _closure;
            completeSemiring = true;
        } else {
            completeSemiring = false;
        }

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
    };

    /**
     * @brief Custom tensormult - Looks like a Matrix-Multiplication with custom addition and multiplication
     *
     * @param x torch tensor
     * @param y torch tensor
     * @return torch tensor
     */
    torch::Tensor Semiring::tensormult(torch::Tensor x, torch::Tensor y) const {
        if(this->type == SemiringType::classic){ //classic Semiring Multiplication
            return torch::matmul(x, y);
        }else{ //tropical Semiring Multiplication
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
        }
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
