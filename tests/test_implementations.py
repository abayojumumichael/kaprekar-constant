import unittest

from kaprekar.arithmetic import kaprekar_step_arithmetic
from kaprekar.reference import kaprekar_step


class ArithmeticEquivalenceTests(unittest.TestCase):
    def test_arithmetic_step_equivalence(self):
        for value in range(10000):
            with self.subTest(value=value):
                self.assertEqual(
                    kaprekar_step_arithmetic(value),
                    kaprekar_step(value)
                )