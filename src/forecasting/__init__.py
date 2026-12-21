# Price forecasting models. Every model has:
#   name                  short label used in the results
#   predict(past_prices)  -> (mean, std) for the next 24 hours
# past_prices is a pandas Series of hourly prices (timestamp index), all of
# them before the day being forecast. std may be None.
