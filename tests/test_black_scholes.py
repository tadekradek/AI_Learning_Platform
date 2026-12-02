from math import isfinite
import unittest

from finance_notebook.black_scholes import (
    american_option_prices,
    european_option_prices,
)


class BlackScholesTests(unittest.TestCase):
    def test_european_prices_match_standard_reference_case(self) -> None:
        call, put = european_option_prices(
            spot=100,
            strike=100,
            time_to_maturity=1,
            risk_free_rate=0.05,
            volatility=0.2,
        )

        self.assertAlmostEqual(call, 10.4506, places=4)
        self.assertAlmostEqual(put, 5.5735, places=4)

    def test_american_no_dividend_call_matches_european_and_put_has_early_value(self) -> None:
        european_call, european_put = european_option_prices(
            100, 100, 1, 0.05, 0.2
        )
        american_call, american_put = american_option_prices(
            100, 100, 1, 0.05, 0.2
        )

        self.assertAlmostEqual(american_call, european_call, places=10)
        self.assertGreaterEqual(american_put, european_put)

    def test_dividend_yield_is_reflected_in_european_prices(self) -> None:
        no_dividend_call, _ = european_option_prices(100, 100, 1, 0.05, 0.2)
        dividend_call, _ = european_option_prices(
            100, 100, 1, 0.05, 0.2, dividend_yield=0.03
        )

        self.assertLess(dividend_call, no_dividend_call)

    def test_american_options_are_not_less_valuable_than_european_options(self) -> None:
        european_call, european_put = european_option_prices(
            100, 100, 1, 0.05, 0.2, dividend_yield=0.03
        )
        american_call, american_put = american_option_prices(
            100, 100, 1, 0.05, 0.2, dividend_yield=0.03
        )

        self.assertGreaterEqual(american_call, european_call)
        self.assertGreaterEqual(american_put, european_put)

    def test_nonpositive_volatility_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            european_option_prices(100, 100, 1, 0.05, 0)

    def test_dashboard_parameter_bounds_produce_finite_american_prices(self) -> None:
        for risk_free_rate, dividend_yield in ((0.25, 0.0), (-0.05, 0.2)):
            call, put = american_option_prices(
                100,
                100,
                10,
                risk_free_rate,
                0.05,
                dividend_yield,
            )
            self.assertTrue(isfinite(call))
            self.assertTrue(isfinite(put))


if __name__ == "__main__":
    unittest.main()
