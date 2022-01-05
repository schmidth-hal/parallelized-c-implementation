#ifndef SEMIRING_H
#define SEMIRING_H
namespace genitor2
{
    /**
     * Defines a semiring class to instantiate different semirings
     * @class Semiring
     * Each class instance represents a specific semiring, implementing
     * its addition and multiplication maps and, if it is a complete semiring,
     * a closure operation. Currently, all semirings in this implementation use
     * the real numbers as base. Additional elements for infinity can be passed as
     * the extension table.
     */
    class Semiring
    {
        private:
            double zero;
            double one;
            double (*add)(double, double);
            double (*mult)(double, double);
            double (*closure)(double, double);
            double* extension;

            double* tensormult(double* x, double* y);
            bool completeSemiring;

        public:
            Semiring(double _zero, double _one, double (*_addition)(double, double), double (*_multiplication)(double, double), 
                     double (*_closure)(double, double), double* _extension);
            Semiring() 
            {   // Semiring for natural numbers
                Semiring(
                    0, 
                    1,
                    [] (double x, double y) -> double {return x + y;},
                    [] (double x, double y) -> double {return x * y;},
                    nullptr,
                    nullptr
                );
            };
            ~Semiring();
            void getSignature(double (*_addition)(double, double), double (*_multiplication)(double, double), double* _zero, double* _one);
    };

}
#endif // !SEMIRING_H