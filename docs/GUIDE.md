# Learning guide

This guide follows the order in which the ideas build on each other. Each step gives the idea, the file to read,
then an exercise. Start with [the interactive report](index.html) to see where it all leads.

## 1. A Sharpe ratio is an estimate, not a fact

A Sharpe ratio measured over a few years has a wide margin of error, about 1 / √(number of years).
Over 4 years, a Sharpe of 0.5 therefore has a standard error of 0.5: its true value could well be zero.

- **Read:** `validation/sharpe_stats.py`, functions `sharpe_standard_error` and `probabilistic_sharpe_ratio`.
- **Exercise:** how many years does it take to prove that a Sharpe of 0.5 is positive, with 95% confidence?
  Work it out by hand with z = 1.645, then check with `minimum_track_record_length`.

## 2. Try enough things and one will win by luck

If you test 100 worthless strategies, the best one will sit about 2.5 standard errors above zero. The
**Deflated Sharpe** therefore compares your strategy with that champion of luck. The **PBO** asks another question:
does the strategy chosen on one half of the data end up in the bottom half of the ranking on the other?

The correction has a price: it also hides good strategies. With 292 attempts and 18 years, only a true Sharpe of
about 1 has an 80% chance of being found. "Nothing survived" is therefore not "nothing works".

- **Read:** `expected_max_sharpe` and `smallest_detectable_sharpe`, then `validation/pbo.py`.
- **Exercise:** generate 200 series of random returns and pass them to `deflate_best_trial`. Compare `psr` and `dsr`.

## 3. A backtest that is fast, but checked

The event-driven engine moves forward day by day: it is slow but hard to fool. The vectorised engine is 45 to
80 times faster. We trust it because a test requires both to produce the same curve.

- **Read:** `fast/engine.py` and `tests/test_fast_engine.py`.
- **Exercise:** double the costs in `studies/run_lab.py`. Which families suffer most, and why?

## 4. Where does the performance come from?

A factor regression separates **beta** (you carry market risk, which can be bought for almost nothing) from
**alpha** (what is left). Many attractive curves contain nothing but beta.

- **Read:** `factors/analysis.py`, function `factor_regression`.
- **Exercise:** compute the alpha of the strategy `trend_252|signed|ls|raw`.

## 5. Allocating capital

Markowitz is optimal if you know future returns. Since you do not, it amplifies estimation errors.
**Risk parity** and **HRP** give up on forecasting returns and spread the risk instead.

- **Read:** `portfolio/optimizers.py`, then `portfolio/hrp.py`.
- **Exercise:** with two assets of volatility 10% and 20%, what weights does risk parity give? Answer: 2/3 and 1/3.

## 6. Measuring risk

The **99% VaR** is the loss exceeded one day in a hundred. A good model has the right number of breaches *and* does
not cluster them during crises. **GARCH** helps, because it knows that turbulent days follow each other.

- **Read:** `risk/var.py` and `risk/garch.py`.
- **Exercise:** repeat the study at 95%. Is the normal distribution still as bad?

## 7. Options

**Black-Scholes** gives a price for a constant volatility. Inverting it on market prices gives a different
volatility for each strike: this is the *smile*. **Heston** explains it with a volatility that is itself random
and rises when the market falls (negative correlation ρ).

- **Read:** `options/black_scholes.py`, then `options/heston.py`.
- **Exercise:** plot the smile with ρ = 0, then ρ = -0.7. What happens to the slope?

## 8. Inside the market

An **order book** fills the best price first, then the earliest order. A market maker earns the spread there, but
risks piling up inventory. **Avellaneda-Stoikov** shifts its quotes to get rid of it.

- **Read:** `microstructure/order_book.py`, then `microstructure/market_making.py`.
- **Exercise:** vary `gamma` (risk aversion). Plot the mean profit against the standard deviation.

## 9. Machine learning without cheating

To predict next month's return, each example looks 21 days into the future. Two neighbouring days therefore have
almost the same answer. If one is used for training and the other for testing, the model has already seen the
solution. This is **data leakage**. On random prices, it lifts the score from 0.01 to 0.37.

- **Read:** `ml/evaluation.py`, then `ml/walk_forward.py` (look at how `known` is computed).
- **Exercise:** build `make_panel` with `horizon=1`, then `horizon=63`, and pass it to `leakage_report`. Why does the illusion grow?

## 10. When others know more than you

A market maker earns money from people who trade without information and loses to those who have some. It cannot
tell them apart, so it widens its quotes for everyone. This is **adverse selection**. In the **Glosten-Milgrom**
model, each order changes its opinion, and the price ends up revealing the information.

- **Read:** `microstructure/adverse_selection.py`.
- **Exercise:** with 25% informed traders and a value of 90 or 110, what is the opening spread? Answer: 5.

## Explaining it in an interview

> "I tested 292 strategies on 18 years of data. One by one, 97 looked significant. After correcting for the number
> of trials, none were left, and the best one from before 2018 went from a Sharpe of 1.0 to 0.2."

> "Of those 97, 96 were long-only, so I also compared them with simply holding the 30 ETFs. Then 17 look good, when
> luck alone gives about 15. And I know the limit: my test needs a Sharpe of 0.84 to pass, so it can miss a good one."

> "I also showed that a badly evaluated model finds skill in random prices, with a score of 0.37. Tested on periods
> it has not seen, it falls back to 0.01."

Be ready to defend three choices: why the Deflated Sharpe rather than a simple t-test, why trades are executed the
day after the signal, and why the list of 30 ETFs is itself a source of bias.
