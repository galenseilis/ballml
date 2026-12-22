# Overview

This project is about a form of instance-based learning.

Suppose I have a data set of points. They don't have to real numbers or points in R^n, although they could be. They could also be strings, graphs, or whatever else. The key require is that we have a metric-like function with sufficient properties including that d(x,x) = 0 and the following weakened triangle inequality:

**Weak (Relaxed) Triangle Inequality:** A distance function $d : X \times X \to [0, \infty)$ satisfies the weak triangle inequality if there exists a constant $K \ge 1$ such that for all $x, y, z \in X$,

$$d(x, z) \le K \big(d(x, y) + d(y, z)\big).$$

*(Note: When $K = 1$, this reduces to the standard triangle inequality. Any $K \ge 1$ is sufficient to ensure that forward open balls $B_d(x, \varepsilon) = \{y \in X : d(x, y) < \varepsilon\}$ generate a valid topology on $X$.)*

My online reading suggests that such a function would be called a "quasi-b-pseudometric".

These two properties are sufficient to generate topological spaces. 

# Local Approximation of Random Fields

For the local approximation: For each point we can find the largest region induced by the quasi-b-pseudometric such that no other points are in the interior of the induced region.

Now suppose that for every point in our original domain X we have a set of random variables.

Use the quasi-b-pseudometric itself as mixture weights. By default the weights are a kind of normalized "proximity" like this:

w_i = 1 - d(u, x_i) / sum(d(u, x_i) for i in point_index) for a given point u.

Allow for other weighting functions in the API.

# Global Approximation of Random Fields

In the global approximation we use all the datapoints

# Learning quasi-b-pseudometrics

It may be the case that we don't really know what quasi-b-pseudometric to use. It would be useful to be able to infer 

# Study of Relations

# Constraints

- Constraints on the topological space.
- Constraints on the random variables.

# Missing Data

- I need some ideas on how to deal with missing data.
- One approach is to assume "missing" symbol that is part of the domain and then estimate appropriate distances.
  - "Appropriate is still undefined here and needs definition.
  - Then with the distances from the missing value token we can induce a probability distribution as a normalized proximity.

# Erroneous Data

- I.e. observational error.
- I need some ideas on how to deal with erroneous data.
- Perhaps with erroneous values we can conceive of a stochastic process that starts with the true value and ends in the erroneous value.
  - Could consider consider paths that include observed values as well as paths that include unobserved values.

# Implementation

- Underlying implementation should be in Rust.
- Foreign function interface (FFI) can give Python and R access to the implementation.
- I would like support for parallelism.
- I would like support for both CPU and GPU (NVIDIA and AMD).
- I would like out-of-core model fitting.
- I want "smart" indexing based on the quasi-b-pseudometric for fast searching.

# References

https://arxiv.org/pdf/1903.06582
