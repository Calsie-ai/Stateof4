# Four-state temporal computation

## State space

Define a spatially indexed temporal state S(x,t) = (b(x,t), τ(x,t)), where b is a target bit, x is a coordinate, t is observation time and τ is nonnegative remaining settling duration. Settled states are 0 and 1 (τ = 0). Pending states 0− and 1− have τ > 0. The symbol − denotes a temporal condition, not a negative number, a negative voltage or quantum superposition.

Under an uninterrupted transition the reference countdown is τ(t+Δt) = max(0, τ(t) − Δt). A new event can reset the target and duration. The four symbols are a categorical projection of a richer state with a timer; four symbols alone can be encoded in two bits, but a timer and reference data need extra storage.

## Gate semantics (reference proposal)

A settled bit has a singleton possible-value set; a pending bit has possible values {0,1} and a known target. For a binary Boolean function, evaluate the target bits to determine the eventual output. If every combination of possible values yields the same result, the output may settle immediately; otherwise assign a conservative remaining duration equal to the maximum input duration. NOT inverts the target and preserves duration. This reference algebra assumes no gate propagation delay and no changes to inputs during countdown. It is not a hardware timing guarantee or an exact reconstruction of the historic gate simulations.

## Spatiotemporal material hypothesis

We propose investigating whether a physical element can encode a stable bit and a transition direction with a measurable settling duration. Candidate experiments would require a defined voltage or observable, thresholds specifying stable levels, a measurement clock, repeatable transition initiation, and measured time to enter and remain inside the target tolerance. A material realization, zero-voltage transitional state, zero-energy computation, or energy advantage is not established by the software.

Actual energy would require integrating measured voltage and current over time, and comparison at equivalent workloads. A classical timed transition is not quantum superposition.

## Relation to the vision implementation

The vision prototype uses a binary state and elapsed hold time (not the reference countdown object). RGB difference thresholds 18 and 9, a 100 ms recent-transition window, 250 ms active-state persistence and 150 ms reference adaptation provide a spatially indexed temporal activity mechanism. A 6% activity-density threshold maps the pixel gate to 14×14 patches in a 518×518 image. All patches are embedded; active queries and updated keys/values are used in sparse transformer layers against full cached context. Dense and cache-init modes recompute all tokens. The two implementations instantiate different temporal rules and should not be treated as identical.
