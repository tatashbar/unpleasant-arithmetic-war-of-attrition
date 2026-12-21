# Unpleasant Arithmetic as a War of Attrition: When Does a Tighter Mandate Raise Expected Inflation?

Tohid Atashbar. Version v1.0, 9 December 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.25007061 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.25007062 .

## What this is

A paper (`paper/cb_treasury_standoff.pdf`, with its LaTeX source) and the programs behind its computer-assisted
steps and its numbers, with their saved outputs and logs side by side (`code/`).

## The question

A central bank holds the real rate above neutral while a treasury runs deficits, and debt grows toward a fiscal
limit at which the central bank must monetize. This is the unpleasant arithmetic of Sargent and Wallace (1981):
whether tightening lowers inflation depends on who gives in first. The paper studies the standoff as a war of
attrition with private types, in the tradition of Abreu and Gul (2000). Each side may be a committed type, a
hawk that never yields before the fiscal limit or a dove that never consolidates, and the rational types choose
when to give in. The stakes move with the debt, and the fiscal limit is a deadline. When does a tighter mandate
raise expected inflation and the probability that the central bank yields, and when does it lower them?

## What is in the paper

`r` is the real rate the central bank holds, `b_0` the initial debt, `delta` the discount rate, `c_F` the
treasury's flow cost of the standoff and `mu` the slope of the central bank's flow cost in the rate. The
benchmark is `c_F = delta = 0`. "Backfire" means that a tighter mandate raises both expected cumulative
inflation and the probability that the central bank yields. The regimes are named after the side that is tough:
in TM the treasury concedes with an atom at the start, in TFa and TF the central bank does, and in TF the
treasury's option to wait for the fiscal limit binds. The theorem numbers are those printed in the PDF. For each
result the list says whether it is proved by hand, rests on a computer, or is computed only, as the last section
of the paper does.

- Equilibrium and the mandate (Section 4). The game has a unique equilibrium outcome, except at a knife-edge
  tie, with four regimes (Theorem 1). Under a standard support restriction on beliefs the rate cannot serve as a
  signal, so the rate is a mandate fixed before the standoff and comparative statics in the rate are statics in
  that mandate (Proposition 1). In debt space, in the benchmark, a hike does exactly one thing: it raises the
  central bank's own cost of waiting per unit of debt (Theorem 2). All three are proved by hand.
- The benchmark (Section 5). When the binding constraint is reputational, a tighter mandate raises both expected
  inflation and the probability that the central bank yields: in regime TM, and in regime TFa under a condition
  on the debt range (Theorem 3). When the treasury's waiting option binds, tightening lowers both (Theorem 4).
  So, when that option binds at low rates, expected inflation is U-shaped in the mandate, and the
  inflation-minimizing mandate is the root of one explicit equation (Theorem 5). The equation does not involve
  the central bank's reputation; longer maturity lowers the minimizer and more foreign holding of the debt
  raises it (Corollary 1). Every strict benchmark sign survives small flow costs and discounting
  (Proposition 2). All of these are proved by hand. The statement that the condition on the debt range in TFa is
  not necessary is computed only: the sign held in all 3,000 random draws without it.
- Flow costs and discounting (Section 6). The sign turns on whether each side's flow cost of fighting covers its
  own gain from delay. When both do, the backfire result holds on explicit debt ranges (Theorem 6). Theorem 6 is
  proved by hand except its TM case with `delta > 0`. That case is Theorem 7, which needs no condition on the
  central bank, and it rests on a computer: Lemma 4, one inequality in three bounded variables, is checked by
  branch and bound in floating point with monotone box bounds and a margin of `10^-3`, not in interval
  arithmetic. Computed examples show that the treasury's condition cannot be dropped (Propositions 3 and 4) and
  that the central bank's condition is needed in regime TFa, where dropping it can reverse the sign for expected
  inflation (Proposition 5). Propositions 3, 4 and 5 are computed and not proved (a floating-point solver and
  central differences).
- Where the backfire stops (Section 7). Without discounting and without the benchmark channel (`mu = 0`), if the
  treasury pays any flow cost and its prior reputation is small, both signs fail in standoffs that last long
  enough (Proposition 6, by hand). In the limit family the two sign functionals each have exactly one zero, and
  the thresholds are sharp (Theorem 8 with Proposition 7, by hand). For the yield probability there is an exact
  threshold for general parameters, never below that of the limit family (Lemma 3 and Theorem 9, by hand).
- The constant 4 (Theorem 10). At `delta = mu = 0`, for every `c_F > 0`, a tighter mandate raises the
  probability that the central bank yields at every TM endpoint up to `4 b_0`, and the constant 4 cannot be
  improved. The proof rests on a computer: exact rational arithmetic for thirteen coefficients, a tail bound by
  hand and a closed form obtained symbolically.
- The constant for expected inflation (Theorem 11). At `delta = mu = 0`, for every `c_F > 0`, a tighter mandate
  raises expected inflation at every TM endpoint below `Theta_E b_0`, with `Theta_E` in `(9.66, 9.6631575]`,
  and the constant cannot be improved. The proof is computer-assisted. It rests on the interval-arithmetic
  certificates of Appendix G: the bracket for `Theta_E` at 40 digits, and the boxes of Table 4 of the paper in
  double precision with outward widening, under the assumption on the library logarithm and exponential stated
  there. The lemmas behind it (Lemmas 5 to 9) are proved by hand, and Theorem 12, for surpluses close to the
  debt, is a hand argument with two numbers evaluated in interval arithmetic. The numbers of leaf boxes and the
  smallest bounds are in Table 4 of the paper.
- With the benchmark channel (Conjecture 1). For `mu > 0` the thresholds are a conjecture. The evidence is
  computed: 6,000 random draws at `delta = 0`, and 235 draws with `delta > 0` under every hypothesis of
  Theorem 6.
- Numerical evidence (Section 8). Table 2 reports the signs of the two derivatives in 1,498 random draws; the
  backfire sign had no exception in the 673 TM and TFa draws. Table 3 compares the minimizer of expected
  inflation with the regime switch and with the equation of Theorem 5. Section 8 and both tables are computed
  and not proved.

## What is known and is used as such

- The question is that of Sargent and Wallace (1981), and Sargent (1986) describes the standoff in words, as a
  game of chicken that he attributes to Neil Wallace.
- Reputational models of monetary policy go back to Backus and Driffill (1985) and Barro (1986). Games between
  the two authorities are in Tabellini (1986, 1987), Loewy (1988), Barnett (2001), Alesina and Tabellini (1987)
  and Dixit and Lambertini (2003), and delayed stabilization as a war of attrition between fiscal groups is in
  Alesina and Drazen (1991). The Related literature section of the paper lists further work on monetary and
  fiscal interaction as a game of chicken.
- The equilibrium analysis builds on Hendricks, Weiss and Wilson (1988) and on the reputational bargaining of
  Abreu and Gul (2000) and Kambe (1999), from which the support restriction on beliefs is taken. Outside
  options are in Compte and Jehiel (2002) and deadlines in Fanning (2016); in these the stakes are stationary.
- The fiscal-limit deadline and the price path after the central bank yields come from the fiscal theory and the
  literature on regimes; the fiscal limit at which monetary policy accommodates is that of Davig, Leeper and
  Walker (2011), and geometric maturity follows Cochrane (2023).
- The computer-assisted steps use interval arithmetic (Moore 1979; Tucker 2011) with rounding bounds for
  floating sums from Higham (2002).
- We did not find an earlier statement, in the papers on monetary and fiscal games cited in the paper, of a war
  of attrition with committed types on both sides, a fiscal-limit deadline, a maturity structure or a
  distinction between holders of the debt, or of a result on the sign of the effect of the policy rate.

## Limits

- The model is stylized: two players, a rational and a committed type on each side, one fiscal limit, a
  deterministic path of debt during the standoff, linear flow costs, a quadratic inflation loss, and inflation
  that is zero during the standoff.
- The equilibrium is characterized under the support restriction of Assumption 1 and under Condition 1. The
  result that the rate does not signal is exactly as strong as that support restriction.
- In the benchmark, the backfire result in regime TFa is proved under a condition on the debt range.
- The backfire result with flow costs and discounting is proved on the explicit ranges of Theorem 6, not
  everywhere, and its conditions are sufficient conditions.
- The constants 4 and `Theta_E` are proved without discounting and without the benchmark channel, when the
  treasury pays a flow cost. With the benchmark channel the thresholds are a conjecture.
- The certificates behind Theorem 11 are finite computations, which a reader checks by running the programs, not
  by reading.
- The double-precision certificates assume the accuracy of two library functions, NumPy's `log` and `exp`. That
  accuracy was tested and not proved.
- Lemma 4, behind Theorem 7, is checked without interval arithmetic.
- Propositions 3, 4 and 5, the statement that the condition on the debt range in TFa is not necessary, the
  values of Table 1 and the location of the minimum in Theorem 11, the evidence for Conjecture 1, and Section 8
  with Tables 2 and 3 are computed, not proved.
- Three questions stay open: the thresholds with the benchmark channel active; the conditions under which
  tightening still helps in regime TF with general flow costs and discounting; and global quasi-convexity of
  expected inflation away from small flow costs and discounting.
- The paper contains no empirical work.

## How to check

Python 3.11 with NumPy 2.0 or later, SciPy, SymPy and mpmath. Run the programs from inside `code/`.
`code/README.md` gives the command, the output file and the run time of each program, and the statement of the
paper that each one supports. The certificate logs (`*_log.txt`) and the saved outputs (`*.out`, `*.json`) lie
next to the programs. To rebuild the paper: `pdflatex cb_treasury_standoff.tex`, three times, in `paper/`; the
reference list is written out in the source, so no bibliography program is needed.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Claude Fable 5.2
(Anthropic) and Astra 6.2 (OpenAI), inside his own AI modeling tool, Economic Modeling Studio ("The Studio"),
https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance;
see the section of that name in the paper. The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line verification was delegated to separate AI-assisted checks of the arguments, with corrections where needed. The author is responsible for the content and for any errors.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Paper, saved outputs, logs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *Unpleasant Arithmetic as a War of Attrition: When Does a Tighter Mandate Raise Expected Inflation?* Version 1.0, 9 December 2026. https://doi.org/10.5281/zenodo.25007061 (all versions); https://github.com/tatashbar/unpleasant-arithmetic-war-of-attrition.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
