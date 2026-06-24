# Section 4.5 RMSNorm-Cycle Consistency Check

This checks only the rows used in Section 4.5 / Table `rmsnorm_cycle`.

Encoded claim:

- Raw input share along the raw-input top PC is high.
- RMSNorm input share along the same direction is near zero.
- Attention output does not reintroduce the dominant spike.
- Block output restores high share along the same direction.
- MLP output is recorded but not required to be high for every row.

Consistent rows: 6/6

Verdict: Section 4.5 is consistent with the current selected-layer RMSNorm-cycle data.

## Row-Level Results

- qwen2_5_14b L5: raw=0.996701, RMSNorm=0.000113575, attention=0.00161382, MLP=0.808316, block=0.995955, status=consistent
- qwen2_5_14b L10: raw=0.991669, RMSNorm=0.000146986, attention=0.00743556, MLP=0.0186983, block=0.989677, status=consistent
- qwen2_5_7b L4: raw=0.994699, RMSNorm=5.20092e-05, attention=0.020037, MLP=0.898716, block=0.992291, status=consistent
- qwen2_5_7b L10: raw=0.988411, RMSNorm=0.000167154, attention=0.04322, MLP=0.0393028, block=0.987556, status=consistent
- mixtral_8x7b L2: raw=0.999699, RMSNorm=7.64239e-05, attention=0.143957, MLP=0.0631478, block=0.999347, status=consistent
- mixtral_8x7b L10: raw=0.981332, RMSNorm=0.000437666, attention=0.0683906, MLP=0.0975045, block=0.975548, status=consistent

## Nuance

The MLP output is not high in every selected layer. It is high for the Qwen onset examples, but later plateau layers and Mixtral rows are restored mainly by the final block output. Therefore the strongest supported wording is that the block output restores the raw dominant direction, while MLP output can restore it in some onset cases.
