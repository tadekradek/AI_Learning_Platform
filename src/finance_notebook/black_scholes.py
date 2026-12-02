from math import exp, isfinite, log, sqrt
from statistics import NormalDist


_NORMAL = NormalDist()
_AMERICAN_TREE_STEPS = 500


def _validate_inputs(
    spot: float,
    strike: float,
    time_to_maturity: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float,
) -> None:
    inputs = (
        spot,
        strike,
        time_to_maturity,
        risk_free_rate,
        volatility,
        dividend_yield,
    )
    if not all(isfinite(value) for value in inputs):
        raise ValueError("Pricing inputs must be finite numbers.")
    if spot <= 0 or strike <= 0:
        raise ValueError("Spot price and strike price must be greater than zero.")
    if time_to_maturity <= 0:
        raise ValueError("Time to maturity must be greater than zero.")
    if volatility <= 0:
        raise ValueError("Volatility must be greater than zero.")


def european_option_prices(
    spot: float,
    strike: float,
    time_to_maturity: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> tuple[float, float]:
    _validate_inputs(
        spot,
        strike,
        time_to_maturity,
        risk_free_rate,
        volatility,
        dividend_yield,
    )
    volatility_time = volatility * sqrt(time_to_maturity)
    d1 = (
        log(spot / strike)
        + (
            risk_free_rate
            - dividend_yield
            + 0.5 * volatility**2
        )
        * time_to_maturity
    ) / volatility_time
    d2 = d1 - volatility_time

    call = (
        spot * exp(-dividend_yield * time_to_maturity) * _NORMAL.cdf(d1)
        - strike * exp(-risk_free_rate * time_to_maturity) * _NORMAL.cdf(d2)
    )
    put = (
        strike * exp(-risk_free_rate * time_to_maturity) * _NORMAL.cdf(-d2)
        - spot * exp(-dividend_yield * time_to_maturity) * _NORMAL.cdf(-d1)
    )
    return max(call, 0.0), max(put, 0.0)


def american_option_prices(
    spot: float,
    strike: float,
    time_to_maturity: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> tuple[float, float]:
    _validate_inputs(
        spot,
        strike,
        time_to_maturity,
        risk_free_rate,
        volatility,
        dividend_yield,
    )
    european_call, european_put = european_option_prices(
        spot,
        strike,
        time_to_maturity,
        risk_free_rate,
        volatility,
        dividend_yield,
    )
    if dividend_yield == 0 and risk_free_rate >= 0:
        call = european_call
    else:
        call = max(
            european_call,
            _american_binomial_price(
                spot,
                strike,
                time_to_maturity,
                risk_free_rate,
                volatility,
                dividend_yield,
                is_call=True,
            ),
        )
    put = max(
        european_put,
        _american_binomial_price(
            spot,
            strike,
            time_to_maturity,
            risk_free_rate,
            volatility,
            dividend_yield,
            is_call=False,
        ),
    )
    return call, put


def _american_binomial_price(
    spot: float,
    strike: float,
    time_to_maturity: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float,
    is_call: bool,
) -> float:
    steps = _AMERICAN_TREE_STEPS
    time_step = time_to_maturity / steps
    up_factor = exp(volatility * sqrt(time_step))
    down_factor = 1 / up_factor
    growth_factor = exp((risk_free_rate - dividend_yield) * time_step)
    probability_up = (growth_factor - down_factor) / (up_factor - down_factor)
    if not 0 <= probability_up <= 1:
        raise ValueError(
            "These inputs do not produce a valid risk-neutral probability "
            "for the American-option tree."
        )

    discount_factor = exp(-risk_free_rate * time_step)
    log_price_step = volatility * sqrt(time_step)

    def intrinsic_value(price: float) -> float:
        if is_call:
            return max(price - strike, 0.0)
        return max(strike - price, 0.0)

    values = [
        intrinsic_value(
            spot * exp((2 * up_moves - steps) * log_price_step)
        )
        for up_moves in range(steps + 1)
    ]

    for level in range(steps - 1, -1, -1):
        for up_moves in range(level + 1):
            continuation_value = discount_factor * (
                probability_up * values[up_moves + 1]
                + (1 - probability_up) * values[up_moves]
            )
            stock_price = spot * exp((2 * up_moves - level) * log_price_step)
            values[up_moves] = max(
                intrinsic_value(stock_price),
                continuation_value,
            )
        del values[level + 1 :]

    return values[0]
