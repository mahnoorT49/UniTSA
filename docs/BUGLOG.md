# Bug log

One entry per bug. Fill every field before the fix is merged.

| Field | What to write |
|---|---|
| ID | B1, B2, ... |
| Owner | who fixed it |
| Reproduction | the exact steps or input that shows the bug |
| Observed | what happens now |
| Expected | what should happen |
| Assertion | the check that catches it |
| Fix commit | commit hash |
| Regression test | file::test_name (must start with test_bN_) |

## B1: lexer hyphen (Person 1)
- Reproduction: `rule a: when ns_occupancy-ew_occupancy > 0.05 then keep;`
- Observed: `ns_occupancy-ew_occupancy` is read as one `NAME` token, failing with `unknown metric 'ns_occupancy-ew_occupancy'`
- Expected: hyphens only inside connection labels (`WE-EW`); `a-b` lexes as `a`, `-`, `b` (subtraction)
- Assertion: `compile_source` returns a rule named `a` with both parsers (`parser='hand'` and `parser='antlr'`)
- Fix commit: `c622352`
- Regression test: `tests/test_tsl_partitions.py::test_b1_*`

## B2: noise shape (Person 2)
- Reproduction: `data_augmentation_wrapper._noise` on a `(5, 12, 7)` array
- Observed: multiplies 12 movements by 8 random numbers (`ValueError: operands could not be broadcast together`)
- Expected: one factor per movement (`self._phase_num`), shape unchanged, within 10 percent
- Assertion: `out.shape == (5, 12, 7)` and factors in `[0.9, 1.1]`
- Fix commit: `<paste new hash for "noise uses one value per movement (bug fix)" from git log>`
- Regression test: `tests/test_env_wrappers.py::test_b2_*`

## B3: observation view (Person 2)
- Reproduction: call `observation(obs)` with flow scaling, noise, mask, or lane change on, then inspect `obs`
- Observed: `observation[:]` returns a slice view, so the caller's array mutates in place
- Expected: `observation.copy()` leaves the caller's array untouched
- Assertion: `np.array_equal(obs, before)` after calling `wrapper.observation(obs)`
- Fix commit: `<paste new hash for "augmentation: work on a copy of the observation" from git log>`
- Regression test: `tests/test_env_wrappers.py::test_b3_*`

## B4: dead reward lines (Person 2)
- Reproduction: inspect and step `base_wrapper.step`
- Observed: `reward_normalizer.normalize(total_reward)` is computed and immediately overwritten by `final_reward = total_reward`
- Expected: no dead normalization call; `update()` stays updated and `step()` returns the raw mean reward
- Assertion: `reward == pytest.approx(0.1)` and `spy.normalizes == 0`
- Fix commit: `<paste new hash for "base_wrapper: remove unused reward normalisation" from git log>`
- Regression test: `tests/test_env_wrappers.py::test_b4_*`

## B5: deep nesting crash (Person 1)
- Reproduction: `rule a: when ` + `'(' * 5000 + 'ns_green' + ')' * 5000` + ` then keep;`
- Observed: Python `RecursionError`
- Expected: `TSLError` naming the 100-level nesting limit
- Assertion: `Parser.enter` checks `self.nesting > MAX_DEPTH`, `_check_nesting` checks tokens in `tsl/ast_builder.py`, `check_rules` checks `ast_depth(rule.condition) > MAX_DEPTH`, and `compile_source` catches `RecursionError`
- Fix commit: `c622352`
- Regression test: `tests/test_tsl_partitions.py::test_depth_over_limit*`

## B6: evaluate on a deep tree (Person 1)
- Reproduction: build `Not(Not(...Metric('ns_green', 1)...))` 5000 levels deep in Python and call `evaluate`, `decide`, or `type_of`
- Observed: Python `RecursionError` (parsers and `check_rules` guarded depth, but `evaluate` and `type_of` did not)
- Expected: `TSLError` naming the 100-level nesting limit
- Assertion: `if ast_depth(node) > MAX_DEPTH: raise TSLError(...)` at the entry of `evaluate` and `type_of`
- Fix commit: `a232a68`
- Regression test: `tests/test_tsl_depth_and_freeze.py::test_b6_*`
