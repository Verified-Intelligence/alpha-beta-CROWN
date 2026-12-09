# Using BICCOS

BICCOS generates cuts from verified branches during activation branch-and-bound
(BaB). These cuts exclude combinations of ReLU phases from the search for a
counterexample. GCP-CROWN propagates the cuts when computing bounds. BICCOS can
generate its own cuts without an external MIP solver; CPLEX cut generation is an
optional additional source.

The method is described in [Scalable Neural Network Verification with
Branch-and-bound Inferred Cutting Planes](https://arxiv.org/html/2501.00200v1)
(NeurIPS 2024). Proposition 3.1 explains cuts from verified branches. Section 3.2
and Algorithm 1 describe constraint strengthening and its reverification step.

## Enable BICCOS

Add the following settings to an existing model/data/specification configuration.
This example enables constraint strengthening and explicitly selects ordinary
BaB without multi-tree search:

```yaml
bab:
  tree_traversal: breadth_first
  cut:
    enabled: true
    bab_cut: true
    number_cuts: 200
    cplex_cuts: false
    biccos:
      enabled: true
      auto_param: false
      constraint_strengthening: true
      multi_tree_branching:
        enabled: false
```

`cut.enabled` enables the cut machinery, `cut.bab_cut` enables cut optimization
during BaB, and `biccos.enabled` enables inference from verified branches.
Setting `auto_param: false` makes the explicit multi-tree setting take effect;
automatic selection can override that setting.

For a complete benchmark configuration, see
[`cifar_cnn_a_mix/biccos_all.yaml`](../exp_configs/BICCOS/cifar_cnn_a_mix/biccos_all.yaml).
It also enables multi-tree search. With the repository environment installed,
run it from `complete_verifier/`:

```bash
../.venv/bin/python abcrown.py --config exp_configs/BICCOS/cifar_cnn_a_mix/biccos_all.yaml
```

The example requires the model checkpoint and dataset named in its configuration
and uses the verifier's GPU settings. See the [general usage guide](abcrown_usage.md)
for supplying a different model, dataset, or VNNLIB specification.

## Choose the inference and search settings

The following keys are under `bab.cut.biccos`:

| Setting | Effect |
| --- | --- |
| `constraint_strengthening` | Propose cuts with fewer phase conditions and reverify the enlarged domains. With `false`, infer cuts from complete verified histories. |
| `auto_param` | Select whether to run multi-tree search from the initial candidate count. Use `false` to control multi-tree search explicitly. |
| `heuristic` | Select additional phases to retain during strengthening: `neuron_influence_score`, `random_drop`, or the string `"None"`. Positive-beta phases are retained in every case. |
| `drop_ratio` | Quantile used by the influence-score heuristic to select phases for removal. Positive-beta phases remain retained, so this is not an exact fraction of removed phases. |
| `max_infer_iter`, `max_domain` | Limit ordinary cut inference by iteration and visited-domain count. Calls that explicitly enforce inference can bypass these limits. |
| `multi_tree_branching.enabled` | Explore multiple shallow trees to find verified phase combinations before ordinary BaB. |
| `multi_tree_branching.restore_best_tree` | Restore the selected best tree after multi-tree search. |
| `multi_tree_branching.keep_n_best_domains`, `multi_tree_branching.target_batch_size`, `multi_tree_branching.iterations` | Control the breadth and duration of multi-tree search. |

`heuristic: "None"` still permits removing zero-beta phases and reverifying the
candidate. Use `constraint_strengthening: false` to disable shortening.

The [BICCOS configuration directory](../exp_configs/BICCOS) contains configurations
for several networks. Within each benchmark directory, inspect the YAML settings
when selecting a variant:

- `biccos_all.yaml` enables strengthening and explicitly enables multi-tree search.
- `biccos_all_selective_mts.yaml` lets automatic selection control multi-tree search.
- `biccos_only_mts.yaml` enables multi-tree search with strengthening disabled.
- `biccos_only_cs.yaml` enables BICCOS and inherits unspecified defaults, including
  automatic parameter selection. For an experiment that excludes multi-tree
  search, explicitly set both `auto_param: false` and
  `multi_tree_branching.enabled: false`.
- `biccos_all_plus_gcp.yaml` also enables `bab.cut.cplex_cuts`. This requires the
  external solver setup described in the [installation instructions](vnn_comp.md#installation).

Parameter definitions and defaults live in [`arguments.py`](../arguments.py).
The [parameter reference](abcrown_all_params.yaml) is generated from those
definitions. Update the definitions and regenerate that reference when changing
parameter help.

## Supported queries and splits

BICCOS phase cuts apply to activation BaB with ReLU splits at zero. Each history
entry must identify a ReLU input and select its active or inactive phase.
A split such as `z >= 2` contains more information than the binary ReLU phase
`z >= 0`; its proof cannot be encoded by that phase alone. Histories used for
inference with nonzero split points or without a corresponding ReLU cut variable
raise `NotImplementedError`. Use `biccos.enabled: false` for those cases.
Input-space branching is a separate verifier workflow from the phase-cut path
described here.

An output query can contain several disjuncts (OR alternatives), each containing
a conjunction (AND) of linear output constraints. BICCOS processes one disjunct
at a time. Within that disjunct, all active specification rows must have the same
right-hand side (RHS), which can be positive, zero, or negative. Nonuniform active
RHS values raise `NotImplementedError`; disable BICCOS for such a query.

For example, consider a counterexample condition

```text
g1(x) <= r AND g2(x) <= r
```

For a domain D, let L1 and L2 be valid lower bounds on g1 and g2. Either
`L1 > r` or `L2 > r` refutes this conjunction on D. BICCOS therefore uses
`max(L1, L2) > r` to identify a verified domain. A bound equal to the threshold
does not satisfy this cut-inference criterion.

Supporting multiple rows within one conjunction does not mean pooling proofs
across different disjuncts. Each disjunct has its own cut store. The model can be
reused, but installed cuts and their multipliers are cleared before computing
the next disjunct's root bounds.

Internally, final bounds have shape `[domains, specification_rows]`. Batched
specifications can contain trailing padding; only active rows participate in
the shared-RHS check and domain certification. Cut multipliers have shape
`[2, specification_rows, domains, cuts]`, where the leading dimension represents
lower/upper objectives. They cover the actual specification matrix, including
padding, so bound propagation preserves every row's position.

## What makes an inferred cut valid

Let a ReLU phase variable a be 1 for the active branch and 0 for the inactive
branch. At a zero pre-activation, either phase gives the same ReLU value.
Suppose a domain with active phases P and inactive phases N has been certified
to contain no counterexample for the current query. Its phase assignment can
then be excluded with

```text
sum(a[i] for i in P) - sum(a[j] for j in N) <= |P| - 1.
```

For example, certifying the branch `a1 = 1 AND a2 = 0` gives `a1 - a2 <= 0`.
The cut preserves all counterexamples to the current query. Its validity is tied
to that query and its input region.

The original cut includes every phase in the certified history. A zero split
beta is a candidate-selection signal: the certificate can still depend on that
split through intermediate bounds and phase-specific relaxations. Section 3.2
of the paper explicitly discusses this limitation of zero multipliers.

Constraint strengthening removes selected phases to propose a shorter cut.
Removing a phase enlarges the domain, so acceptance requires a certificate for
that enlarged domain. The implementation follows these steps:

1. Retain phases selected by positive beta values or the configured heuristic.
2. If any phase is removed, rebuild intermediate bounds from the saved root
   bounds and impose the retained phase constraints. The saved root bounds
   enclose the initial rows and belong to the current query.
3. For an enlarged domain, invalidate the packet's previous final certificate
   by setting its final lower/upper bounds to negative/positive infinity.
   Reinitialize split betas for the retained history.
4. Recompute bounds with the retained constraints and installed valid cuts.
5. Accept the shorter cut only if an active output row's lower bound exceeds
   the shared RHS.
   Otherwise, keep the original complete-history cut.

Restoring only the removed neuron's bound is insufficient: downstream bounds
can depend on the removed phase. For an analytic example, let x,t be in [-1,1]:

```text
h = ReLU(x) - 1/2
f(x,t) = 1/4 - ReLU(h) + t + ReLU(t)
```

On `x <= 0 AND t >= 0`, h is -1/2 and f is at least 1/4. Removing `x <= 0`
admits `f(1,0) = -1/4`. A reverification for the counterexample query `f <= 0`
must admit h = 1/2 and discard the previous positive final bound. This example
explains the bound-validity requirement independently of which split an
optimizer chooses to remove.

## Implementation

The main owners of these rules are:

- [`cuts/infered_cuts.py`](../cuts/infered_cuts.py): phase admission, original
  cuts, shortening, bound reconstruction, and query-aware certification.
- [`cuts/cut_verification.py`](../cuts/cut_verification.py): cut reset and
  multiplier allocation. Saved multipliers are reused when their complete
  shape and cut timestamp match.
- [`activation_split/bab_bootstrap.py`](../activation_split/bab_bootstrap.py):
  reset before root computation and initialization of the current cut store.
- [`branching_domains.py`](../branching_domains.py): phase encoding during
  multi-tree search. Cut layer indices use the cutter's ReLU order.
- [`complete_verifier_func.py`](../complete_verifier_func.py): sequential
  disjunct processing and propagation of the active specification width.

Rebuilding intermediate bounds and reverifying shorter candidates adds bound
computations. Cut size and shortening also affect the search tree. Assess
runtime, visited domains, and final results together on the same models, inputs,
and configuration.
