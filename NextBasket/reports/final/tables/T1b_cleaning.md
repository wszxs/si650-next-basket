# T1b · Transaction cleaning

Apply exclusions in order. The 36,594 retained invoices formed 36,415 baskets after combining same-time orders by shopper.

| Rule | Before | Removed | Remaining |
| --- | --- | --- | --- |
| missing customer id | 1,067,371 | 243,007 | 824,364 |
| missing invoice product or time | 824,364 | 0 | 824,364 |
| cancelled invoice | 824,364 | 18,744 | 805,620 |
| nonpositive or missing quantity | 805,620 | 0 | 805,620 |
| nonpositive or missing price | 805,620 | 71 | 805,549 |
| non merchandise code | 805,549 | 2,898 | 802,651 |
| exact duplicate raw row | 802,651 | 26,055 | 776,596 |
| outside study dates | 776,596 | 0 | 776,596 |

[Full CSV](T1b_cleaning.csv) · [Review guide](../README.md)
