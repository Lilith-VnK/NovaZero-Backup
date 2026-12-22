# NovaZero vs Maia — Development Progress Report

Generated: 2026-12-19 19:43 UTC. Maia models (official CSSLab weights, lc0 pure-policy inference, `go nodes 1`) are used strictly as external opponents — never as a training source.

Score = (wins + 0.5·draws) / games. Elo = −400·log10(1/p − 1) with 95% CI from the binomial standard error of p. Maia's nominal rating is not treated as a FIDE rating; results are performance *against the model*.

| NovaZero version | Maia 1100 | Maia 1200 | Maia 1300 | Maia 1400 | Maia 1500 |
|---|---|---|---|---|---|
| phase13_candidate (NovaZero-Phase13-exp_hyb_h128) | 98/2/0 (99.0%, +798 ±342) | not run | 96/4/0 (98.0%, +676 ±243) | not run | 89/10/1 (94.0%, +478 ±143) |

Format per cell: W/D/L (score%, Elo ± 95% CI half-width).

## Colour split and integrity

| Series | Level | White score % | Black score % | Nova forfeits | Maia forfeits | Nova illegal | Maia illegal |
|---|---|---|---|---|---|---|---|
| phase13_candidate | 1100 | 99.0 (50g) | 99.0 (50g) | 0 | 0 | 0 | 0 |
| phase13_candidate | 1300 | 98.0 (50g) | 98.0 (50g) | 0 | 0 | 0 | 0 |
| phase13_candidate | 1500 | 96.0 (50g) | 92.0 (50g) | 0 | 0 | 0 | 0 |

## Conclusions

