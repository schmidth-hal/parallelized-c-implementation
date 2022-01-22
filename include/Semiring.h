#ifndef SEMIRING_H
#define SEMIRING_H

#include <string>
#include <map>
#include "SemiringType.h"


#include <torch/torch.h>

namespace genitor2 {
    enum SemiringType { unknown = -1, classic, tropical };

    /**
     * Defines a semiring class to instantiate different semirings
     * @class Semiring
     * Each class instance represents a specific semiring, implementing
     * its addition and multiplication maps and, if it is a complete semiring,
     * a closure operation. Currently, all semirings in this implementation use
     * the real numbers as base. Additional elements for infinity can be passed as
     * the extension table.
     */

    inline int64_t addition(int64_t x, int64_t y) { return x + y; }

    inline int64_t max(int64_t x, int64_t y) { return (x > y) ? x : y; }

    class Semiring {
    private:
        bool completeSemiring;

    public:
        int64_t (*closure)(int64_t, int64_t);

        int64_t *extension;

        int64_t (*add)(int64_t, int64_t);

        int64_t (*mult)(int64_t, int64_t);

        int64_t zero;
        int64_t one;

        SemiringType type;

        Semiring(int64_t _zero, int64_t _one, int64_t (*_addition)(int64_t, int64_t),
                 int64_t (*_multiplication)(int64_t, int64_t),
                 int64_t (*_closure)(int64_t, int64_t), int64_t *_extension, SemiringType _type);

        // Semiring for natural numbers
        Semiring()
            :Semiring(
                    0,
                    1,
                    [](int64_t x, int64_t y) -> int64_t { return x + y; },
                    [](int64_t x, int64_t y) -> int64_t { return x * y; },
                    nullptr,
                    nullptr,
                    SemiringType::classic
            )
        {};

        ~Semiring();
        
        torch::Tensor tensormult(torch::Tensor x, torch::Tensor y) const;
        
        void getSignature(int64_t (*_addition)(int64_t, int64_t), int64_t (*_multiplication)(int64_t, int64_t), int64_t *_zero,
                          int64_t *_one);
    };


    class SemiringSelector
    {
    public:

    private:
        const std::map<SemiringType, Semiring> semirings = {
                std::pair<SemiringType, Semiring>(SemiringType::classic,  Semiring()),
                std::pair<SemiringType, Semiring>(SemiringType::tropical,  Semiring(INT32_MIN, 0, max,
                                                                        addition, NULL, NULL, SemiringType::tropical)) };

        const  std::map<SemiringType, std::string> semiringNames = { std::pair<SemiringType, std::string>(SemiringType::classic,  "classic"),
                                                                     std::pair<SemiringType, std::string>(SemiringType::tropical,  "tropical") };
    public:

        const char* getSemiringName(SemiringType st)
        {
            switch (st)
            {
            case SemiringType::classic:   return "classic";
            case SemiringType::tropical:   return "tropical";
            }
            return "Unknown";
        }

        SemiringType typeFromStr(const std::string& typestr)
        {
            for (const auto st : semiringNames)
            {
                if (st.second.compare(typestr) == 0)
                    return st.first;
            }
            return SemiringType::unknown;
        }

        const Semiring* getSemiring(SemiringType st)
        {
            return semirings.find(st) != semirings.end() ? &semirings.at(st) : nullptr;
        }

    };

    static SemiringSelector mSemiringSelector;
}
#endif // !SEMIRING_H
