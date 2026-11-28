# Related Research

A reading list of academic, journal, and practitioner work related to using commodity-producer equity alpha to trade commodity futures. No source found does exactly what this repo does (extracting alpha from producer ETFs and mapping it to the matching futures). The closest work studies lead-lag effects between producer equities and commodities in one direction or the other.

*Compiled November 2026.*

---

## 1. Closest Work: Do Producer Stocks and Futures Predict Each Other?

| Paper | Source | Why it matters |
|---|---|---|
| [Forecasting Crude Oil Price Movements with Oil-Sensitive Stocks](https://mpra.ub.uni-muenchen.de/49240/1/MPRA_paper_49240.pdf) — Shiu-Sheng Chen | MPRA working paper (2013) | The closest precedent for this repo's hypothesis. Energy-sector stock indexes predict crude oil prices at short horizons (monthly, 1984–2012). Supports the OIH / CRAK legs. |
| [Predicting the Oil Market](https://www.nber.org/system/files/working_papers/w29379/w29379.pdf) — Calomiris, Çakır Melek & Mamaysky ([KC Fed version](https://www.kansascityfed.org/documents/9269/rwp20-20calomiriscakirmelekmamaysky-v2.pdf)) | NBER w29379 / Kansas City Fed | Forecasts oil futures and oil-company equity returns. Notes that energy-company returns are rarely used in oil forecasting, which supports this repo's novelty. |
| [Is There Smart Money? How Information in the Commodity Futures Market Is Priced into the Cross Section of Stock Returns with Delay](https://cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/is-there-smart-money-how-information-in-the-commodity-futures-market-is-priced-into-the-cross-section-of-stock-returns-with-delay/1BE53A3150FC165F3A509BCBBC23A692) — Ho & Lauwers ([working paper](https://aeaweb.org/conference/2019/preliminary/paper/KkfN9BAN)) | *Journal of Financial and Quantitative Analysis* (2023) | The reverse direction: futures-market positioning predicts producer stock returns. The writeup must address it. |
| [Limits to Arbitrage and Hedging: Evidence from Commodity Markets](https://www.nber.org/papers/w16875) — Acharya, Lochstoer & Ramadorai ([JFE listing](https://econpapers.repec.org/RePEc:eee:jfinec:v:109:y:2013:i:2:p:441-465)) | *Journal of Financial Economics* (2013) | The strongest economic mechanism: producer hedging demand (proxied with equity-based default risk) forecasts futures returns and spot prices in oil and gas. Good for the introduction / motivation. |
| [Determinants and Predictability of Commodity Producer Returns](https://macsphere.mcmaster.ca/bitstream/11375/27252/1/sbv_wp_2021-03.pdf) — Wang & Balvers | McMaster working paper (2021) | Investment-based asset pricing for producers, with commodity reserves as an input. |
| [Do Futures Premiums Predict Commodity Producer Returns?](https://experts.mcmaster.ca/scholarly-works/3237377) — Wang & Balvers | McMaster preprint (2020) | Links futures-curve information to producer equity returns. |
| [Are Gold Bugs Coherent?](https://informahealthcare.com/doi/abs/10.1080/13504851.2016.1164813) — Lucey & O'Connor ([summary](https://www.cxoadvisory.com/gold/gold-futures-vs-gold-miner-stocks/)) | *Applied Economics Letters* (2016) | A counterpoint for the GDX leg: wavelet analysis finds gold futures mostly *lead* gold-miner stocks. Should be cited and addressed. |

---

## 2. Practitioner and Company Whitepapers

| Paper | Firm / Journal | Why it matters |
|---|---|---|
| [Commodity Investing: A New Take on Equities Versus Futures](https://www.advisorperspectives.com/commentaries/2016/07/06/commodity-investing-a-new-take-on-equities-versus-futures) | PIMCO (2016) | Replicates natural-resource equities with S&P 500 + commodity futures weights. This is the "beta" part that Model 1 removes to get alpha. |
| [Systematically Speaking: Commodities — Equities or Futures?](https://www.nb.com/en/sg/insights/systematically-speaking-commodities-equities-or-futures) | Neuberger Berman | Regresses commodity equities on the market and spot commodities. A large share of variation is left unexplained (R² of about 0.42–0.67 for metals equities), which is roughly the residual this repo trades. |
| [Accept No Substitutes: Why Natural Resource Stocks Are a Bad Way to Get Commodity Exposure](https://jwm.iijournals.com/highwire/citation/1503/refworks-tagged) | *Journal of Wealth Management* (2012) | Producer stocks behave very differently from their commodities, which supports the "inefficiency" argument. |
| [Economic Trend](https://www.aqr.com/Insights/Research/White-Papers/Economic-Trend?aqrPDF=1) | AQR (2023) | Trades the slow absorption of fundamental news across asset classes, including commodities. The closest institutional analogue to this repo's information-diffusion story. |
| [Academic Alpha: A Re-Introduction to Style Premia Investing](https://www.aqr.com/-/media/AQR/Documents/White-Papers/Academic-Alpha-A-Re-Introduction-to-Style-Premia-Investing.pdf?sc_lang=en) | AQR | Describes "cross-momentum" (signals from economically linked assets), which is useful wording for framing this signal. |
| [Building a Better Commodities Portfolio](https://www.aqr.com/-/media/AQR/Documents/Whitepapers/Building-a-Better-Commodities-Portfolio-2022_sec.pdf?sc_lang=en) | AQR (2022) | A practitioner template for writing up commodity enhancements. |
| [Commodities for the Long Run](https://www.aqr.com/insights/research/journal-article/commodities-for-the-long-run) | AQR | Decomposes commodity returns into carry and spot; a benchmark framing. |
| [Understanding Managed Futures](https://www.aqr.com/-/media/AQR/Documents/Insights/White-Papers/Understanding-Managed-Futures.pdf) | AQR (2010) | Background for the trend-following comparison in Section 6. |
| [Time-Series and Cross-Sectional Momentum Profitability](https://www.cmegroup.com/education/files/time-series-and-cross-sectional-momentum-profitability.pdf) | Man Group / Man AHL with Campbell Harvey (2015) | A practitioner-style template comparing carry, momentum and value. |
| [A Century of Evidence on Trend-Following Investing](https://fairmodel.econ.yale.edu/ec439/hurst.pdf) — Hurst, Ooi & Pedersen | AQR, *Journal of Portfolio Management* (2017) | The standard citation for the "not just trend" claim in Section 6. |
| [Spicing Up a Portfolio with Commodity Futures: Still a Good Recipe?](https://doi.org/10.3905/jai.2017.2017.1.053) — Dupoyet, You & Daigler | *Journal of Alternative Investments* (2017) | In-sample optimization followed by out-of-sample evaluation; the method resembles Section 5. |

---

## 3. Factors to Control For (Robustness / "Link to Carry")

| Paper | Source | Why it matters |
|---|---|---|
| [Carry](https://doi.org/10.1016/j.jfineco.2017.11.002) — Koijen, Moskowitz, Pedersen & Vrugt ([NBER version](https://www.nber.org/papers/w19325)) | *Journal of Financial Economics* (2018) | Carry predicts returns across assets, commodities included. Test whether the signal survives a carry control. |
| [Basis-Momentum](https://doi.org/10.1111/jofi.12738) — Boons & Porras Prado ([working paper](https://conference.nber.org/conf_papers/f89296/f89296.pdf)) | *Journal of Finance* (2019) | A term-structure predictor (slope and curvature) tied to speculator and intermediary capacity. |
| [A Better Specified Asset Pricing Model to Explain the Cross-section and Time-Series of Commodity Returns](https://conference.nber.org/conf_papers/f69874/f69874.pdf) — Bakshi, Gao & Rossi | Working paper / NBER conference | A three-factor commodity model (average, carry, momentum), ready to use for return attribution. |
| [The Fundamentals of Commodity Futures Returns](https://www.nber.org/papers/w13249.pdf) — Gorton, Hayashi & Rouwenhorst | NBER w13249 | Inventories, basis, and past returns as drivers of commodity risk premiums. |
| [Facts and Fantasies about Commodity Futures](https://www.nber.org/papers/w10595.pdf) — Gorton & Rouwenhorst | NBER w10595 | Foundational commodity-futures reference. |
| Do Industries Lead Stock Markets? — Hong, Torous & Valkanov ([summary](https://www.cxoadvisory.com/?p=764)) | *Journal of Financial Economics* (2007) | The classic paper on slow information flow between industries. |
| [Do Industries Lead Stock Markets? A Reexamination](https://ideas.repec.org/a/eee/empfin/v34y2015icp195-203.html) — Tse | *Journal of Empirical Finance* (2015) | Re-test finds much weaker results; a caution that lead-lag effects can fade out of sample. |

---

## How These Map to the Writeup

- **Introduction / motivation:** Acharya et al. (hedging demand), Ho & Lauwers (slow information flow between markets), Chen (oil-sensitive stocks).
- **Section 2 (alpha extraction):** PIMCO and Neuberger Berman on how much of producer-equity returns the market and the commodity explain.
- **Sections 5–6 (out-of-sample and attribution):** Hurst et al. (trend), Dupoyet et al. (out-of-sample method).
- **New robustness section:** Carry, Basis-Momentum, Bakshi-Gao-Rossi three-factor model.
- **Counterpoints to address:** Lucey & O'Connor (gold leads miners), Tse (lead-lag fragility).
