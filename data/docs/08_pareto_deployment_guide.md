# Using Pareto Frontiers for Model Selection
## Multi-Objective Selection
A model run dominates another if it is at least as good on all objectives (higher Dice, lower latency) and strictly better on at least one.
Engineers should never deploy a dominated run; instead, select an operating point on the Pareto frontier that satisfies the target latency SLA (for example, under 5 ms per image).
