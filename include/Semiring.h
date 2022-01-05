#ifndef SEMIRING_H
#define SEMIRING_H

#include <cstdlib>
#include <torch/torch.h>

namespace genitor2 {
    /**
     * Defines a semiring class to instantiate different semirings
     * @class Semiring
     * Each class instance represents a specific semiring, implementing
     * its addition and multiplication maps and, if it is a complete semiring,
     * a closure operation. Currently, all semirings in this implementation use
     * the real numbers as base. Additional elements for infinity can be passed as
     * the extension table.
     */
    class Semiring {
    private:


    public:
        int64_t (*closure)(int64_t, int64_t);

        int64_t *extension;

        int64_t (*add)(int64_t, int64_t);

        int64_t (*mult)(int64_t, int64_t);

        torch::Tensor tensormult(torch::Tensor x, torch::Tensor y);

        bool completeSemiring;
        int64_t zero;
        int64_t one;

        Semiring(int64_t _zero, int64_t _one, int64_t (*_addition)(int64_t, int64_t),
                 int64_t (*_multiplication)(int64_t, int64_t),
                 int64_t (*_closure)(int64_t, int64_t), int64_t *_extension);

        Semiring() {   // Semiring for natural numbers
            Semiring(
                    0,
                    1,
                    [](int64_t x, int64_t y) -> int64_t { return x + y; },
                    [](int64_t x, int64_t y) -> int64_t { return x * y; },
                    nullptr,
                    nullptr
            );
        };

        ~Semiring();

        void getSignature(int64_t (*_addition)(int64_t, int64_t), int64_t (*_multiplication)(int64_t, int64_t), int64_t *_zero,
                          int64_t *_one);
    };

}
#endif // !SEMIRING_H
