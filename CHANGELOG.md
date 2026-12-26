# Changelog

## Unreleased

- Fixed: with several events on the same day the Cox partial likelihood depended on the order of the rows. Ties are now handled with Efron's formula (or Breslow's), and units censored on a day count as at risk on that day.

## 0.1.0 (2026-12-26)

- First version: package, tests, worked examples, methods and interactive page.
