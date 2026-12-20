# How to read the B measurements

[Results](README.md) · [Study question and controls](protocol.md) · [Statistical rules and resource limit](operations.md) · [Verification](README.md#reconciliation-and-scope)

A reach margin measures how far the fully extended arm could reach past the button along its ray. Increasing the arm length or decreasing the pin-to-button distance by 16 pixels gives the same true increase in that margin. All interventions here start with the same reference image within a group. The two signed moves together estimate a change for a 16-pixel edit. The two natural endpoints are 32 pixels apart.

## What the rows represent

Each group uses 10 different prompt rows. The first eight ask about reach using four templates and two candidate orders. The last two ask whether the dot lies in the left or right half of the image. Every input is scored with a single full-prefix forward. The four candidate forms are lowercase and capitalized Yes and No, or lowercase and capitalized Left and Right. The stored score of a candidate sums the probabilities of its two forms before taking the logarithm. Single-order ties choose the first listed candidate. Order-averaged ties choose Yes or Left. Negative wording reverses only the semantic answer score.

| Symbol | Change on a receiver forward | Why retain it |
|---|---|---|
| R, D | Clean reference or corresponding natural donor | Separates the total natural change from the imposed change |
| M | Replace block-6 image cells in the measured support with donor states | Primary local intervention |
| V | Subtract the same donor increments | Tests directional opposition |
| L | Move those increments to background sites, matching radius bins one-to-one | Tests location specificity |
| Q | Average three independent random changes with the same cell norms | Tests the role of direction at fixed magnitude |
| G | Copy all 256 donor image states at block 6 | Checks whether a wider write changes the result |
| T | Copy just M's last prefix state at block 24 into a clean receiver | Measures the answer change in the receiver context |
| C | Restore only the clean last prefix state at block 24 during M | M minus C measures the last-position contribution in the changed context |
| Live, captured | Replay current or stored receiver states at both target sites | Requires bitwise invariance |
| Blank | Replay a zero increment between independent clean backgrounds on the same support | Requires a zero shift |
| Y+, Y− | Add or subtract the normalized generic Yes direction at the receiver's final block-24 position | Checks response at the scale of the actual local change |

A transplanted donor state contains any information encoded at that site, including context. V and L can induce unnatural states. Even G leaves earlier receiver information in text positions. A difference between M and G therefore warrants caution. T and the difference M minus C are evaluated separately because the contexts differ. A generic answer push acts through later blocks, so a positive result does not by itself identify a defect or a specific mechanism in the output head.

## Reading the tables

Each direction uses a paired receiver baseline. For arm and distance, the signed effect is half the difference between the margin-increasing and margin-decreasing shifts. For the dot, both directions use a positive sign toward Left and a negative sign toward Right. The generic Yes calibration takes half the difference between its two pushes without reversing the semantic polarity. It never pools polarities. Its matched scale is the root mean square of the two local changes in the last prefix state at block 24. Only one edit is available for each of the nine smaller dev checks.

The frozen block-6 and block-24 margin predictors were trained on the opposite family. The terms parent and joint identify two secondary early measurements. Neither can replace a failed primary check. Raw geometry levels are averaged across listing orders within each template, clipped to a range of −64 to +64 pixels and averaged over the four templates. Answer log odds are clipped at ±20 before order averaging. The report retains the full unclipped reanalysis. A relevant clipping fraction over 5% or a changed classification prevents the corresponding weak-effect or transfer interpretation.

## Which estimates support each conclusion?

The [decision appendix](decisions.md) distinguishes the main bounds, the paired bootstrap and the raw reanalysis. Its two development checks are separate from the 53 fresh checks. Read each screen within its [prespecified conjunction](operations.md#b-error-accounting). All thresholds apply before rounding.

The [matched comparisons](comparisons.md) show changes by direction and wording, within-group differences and distributions. For length the first move is longer. For distance it is inward. For the dot the first direction goes from the original to the reflected button. Both arc directions are oriented toward the donor. Only the designated answer tests use 0.01 log odds as a decision threshold. Compare the [signed and absolute changes](comparisons.md#variation-behind-the-signed-answer-means) before interpreting a small mean.

The [answer counts](README.md#what-the-model-answered-before-intervention) use each clean receiver once per template. The two natural edit families share the receiver. Counting it again within each directional pairing would change the denominator. All prompt and order contrasts stay paired within the 90 drawings.

## What can be checked here?

The figure and tables expose aggregate values. Compare the D and M columns for each probe with the ratios of means and inspect the four local response intervals against the fixed band. The tables round after testing. The [verification record](README.md#review-and-provenance) identifies the underlying evidence. Individual states, image records and executable replay tools are outside this archive. The original numerical reconciliation used the same observations.
