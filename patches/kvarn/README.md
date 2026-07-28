# KVarN Backend Patch

`kvarn_h_varn_backend_changes.patch` captures the local KVarN/vLLM changes used
by the uploaded KVarN MATH-500 and AIME artifacts.

The patch is generated from `/data/zypan/kvarn-repro/repos/KVarN` and includes
the KVarN cache dtype presets, Hadamard/VarN ablation toggles, backend routing,
debug metadata, and decode/storage path changes needed by the experiment
runners.
