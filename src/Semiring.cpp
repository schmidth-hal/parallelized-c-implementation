#include "Semiring.h"
#include <cstdlib>
#include <torch/torch.h>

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
    Semiring::Semiring(double _zero, double _one, double (*_addition)(double, double),
                       double (*_multiplication)(double, double),
                       double (*_closure)(double, double), double *_extension)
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
     * @brief TODO: Custom tensormult ??
     *
     * @param x ?? probably 2D array
     * @param y ?? probably 2D array
     * @return double ?? probably 2D array
     */
    torch::Tensor Semiring::tensormult(torch::Tensor x, torch::Tensor y) {
        // TODO
        return torch::zeros({1, 1}, torch::kLong);
    };

    /**
     * @brief Provide the signature of the instantiated semiring.
     *
     * @param addition a function implementing addition.
     * @param multiplication a function implementing multiplication.
     * @param zero the zero in the semiring (i.e. additive neutral element).
     * @param one the semiring's unit.
     */
    void Semiring::getSignature(double (*_addition)(double, double), double (*_multiplication)(double, double),
                                double *_zero, double *_one) {
        _addition = add;
        _multiplication = mult;
        *_zero = zero;
        *_one = one;
    };
}
